"""ShadowForkEvaluator: parallel-universe counterfactual pre-execution in isolated shadow sandboxes."""

from __future__ import annotations

import ast
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .encoder import IGNORED_DIRS, normalize_repo_path

_TEST_LINE_RE = re.compile(r"^([A-Za-z0-9_.]+)\s+\([^)]+\)\s+\.\.\.\s+(ok|FAIL|ERROR)\s*$", re.MULTILINE)


@dataclass
class ShadowCandidate:
    candidate_id: str
    summary: str
    file_edits: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShadowCandidate:
        edits_raw = data.get("file_edits") or data.get("edits") or {}
        edits = {str(k): str(v) for k, v in edits_raw.items()} if isinstance(edits_raw, dict) else {}
        return cls(
            candidate_id=str(data.get("candidate_id") or data.get("action_id") or "cand-1"),
            summary=str(data.get("summary") or ""),
            file_edits=edits,
        )


@dataclass
class ShadowOutcome:
    candidate_id: str
    summary: str
    syntax_ok: bool
    all_passed: bool
    passed_tests: list[str]
    failed_tests: list[str]
    regressed_tests: list[str]
    energy: float
    elapsed_ms: float
    error_summary: str
    file_edits_count: int
    cf_all_passed: bool = True
    cf_passed_tests: list[str] = field(default_factory=list)
    cf_failed_tests: list[str] = field(default_factory=list)
    cf_regressed_tests: list[str] = field(default_factory=list)
    cf_error_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ShadowForkResult:
    winner_id: str | None
    applied: bool
    outcomes: list[ShadowOutcome]
    total_elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner_id": self.winner_id,
            "applied": self.applied,
            "outcomes": [o.to_dict() for o in self.outcomes],
            "total_elapsed_ms": self.total_elapsed_ms,
        }


def _resolve_jailed(root: Path, rel_path: str) -> Path:
    cleaned = rel_path.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("Empty path is not allowed")
    root_resolved = root.resolve()
    candidate = (root_resolved / cleaned).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal outside root blocked: {rel_path}") from exc
    return candidate


def _parse_unittest_output(output: str) -> dict[str, str]:
    results: dict[str, str] = {}
    for match in _TEST_LINE_RE.finditer(output):
        results[match.group(1)] = "pass" if match.group(2) == "ok" else "fail"
    return results


def run_shadow_tests(
    repo_root: Path,
    verify_cmd: list[str] | None = None,
    timeout_sec: float = 15.0,
    max_output_chars: int = 1500,
) -> tuple[bool, int, dict[str, str], str]:
    """Run verification command (default: `python -B -m unittest discover -s . -v`) inside repo_root."""
    cmd = verify_cmd or [sys.executable, "-B", "-m", "unittest", "discover", "-s", ".", "-v"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        parsed = _parse_unittest_output(combined)
        trimmed = combined.strip()[-max_output_chars:] if max_output_chars > 0 else combined.strip()
        return proc.returncode == 0, proc.returncode, parsed, trimmed
    except subprocess.TimeoutExpired:
        return False, -1, {}, "verification timed out"
    except Exception as exc:
        return False, -1, {}, f"verification execution failed: {exc}"


def _copy_repo_to_shadow(src_root: Path, dst_root: Path) -> None:
    """Copy workspace into shadow directory ignoring heavy/metadata trees."""
    for dirpath, dirnames, filenames in os.walk(src_root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".")]
        rel_dir = Path(dirpath).relative_to(src_root)
        target_dir = dst_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            shutil.copy2(Path(dirpath) / fname, target_dir / fname)


class ShadowForkEvaluator:
    """Evaluates candidate patches in parallel isolated shadow copies before mutating the real repo."""

    def __init__(self, timeout_sec: float = 15.0) -> None:
        self.timeout_sec = timeout_sec

    def evaluate_candidates(
        self,
        repo_root: str | Path,
        candidates: list[ShadowCandidate],
        baseline_tests: dict[str, str] | None = None,
        verify_cmd: list[str] | None = None,
        auto_apply: bool = False,
        counterfactual_files: dict[str, str] | None = None,
        baseline_cf_tests: dict[str, str] | None = None,
        cf_start_dir: str = "_jepa_cf_probes",
    ) -> ShadowForkResult:
        if not candidates:
            raise ValueError("evaluate_candidates requires at least one ShadowCandidate")

        t0 = time.perf_counter()
        root = Path(repo_root).resolve()

        if baseline_tests is None:
            _, _, baseline_map, _ = run_shadow_tests(root, verify_cmd=verify_cmd, timeout_sec=self.timeout_sec)
        else:
            baseline_map = dict(baseline_tests)

        baseline_cf_map = dict(baseline_cf_tests or {})
        baseline_fail_count = sum(1 for st in baseline_map.values() if st == "fail")

        if len(candidates) == 1:
            outcomes = [
                self._eval_one(
                    root,
                    candidates[0],
                    baseline_map,
                    verify_cmd,
                    counterfactual_files=counterfactual_files,
                    baseline_cf_map=baseline_cf_map,
                    cf_start_dir=cf_start_dir,
                )
            ]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(candidates))) as pool:
                outcomes = list(
                    pool.map(
                        lambda c: self._eval_one(
                            root,
                            c,
                            baseline_map,
                            verify_cmd,
                            counterfactual_files=counterfactual_files,
                            baseline_cf_map=baseline_cf_map,
                            cf_start_dir=cf_start_dir,
                        ),
                        candidates,
                    )
                )

        # Rank: syntax_ok > zero public regressed > public all_passed > cf all_passed > lowest energy
        outcomes.sort(
            key=lambda o: (
                not o.syntax_ok,
                len(o.regressed_tests),
                not o.all_passed,
                not o.cf_all_passed,
                o.energy,
            )
        )

        top = outcomes[0]
        can_win = (
            top.syntax_ok
            and len(top.regressed_tests) == 0
            and (top.all_passed or len(top.failed_tests) <= baseline_fail_count)
        )
        winner_id = top.candidate_id if can_win else None
        applied = False

        if auto_apply and winner_id is not None:
            cand_map = {c.candidate_id: c for c in candidates}
            winner_cand = cand_map[winner_id]
            resolved_writes: list[tuple[Path, str]] = []
            for raw_path, content in winner_cand.file_edits.items():
                target = _resolve_jailed(root, raw_path)
                resolved_writes.append((target, content))
            for target, content in resolved_writes:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            applied = True

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ShadowForkResult(
            winner_id=winner_id,
            applied=applied,
            outcomes=outcomes,
            total_elapsed_ms=total_ms,
        )

    def _eval_one(
        self,
        root: Path,
        candidate: ShadowCandidate,
        baseline_map: dict[str, str],
        verify_cmd: list[str] | None,
        counterfactual_files: dict[str, str] | None = None,
        baseline_cf_map: dict[str, str] | None = None,
        cf_start_dir: str = "_jepa_cf_probes",
    ) -> ShadowOutcome:
        t0 = time.perf_counter()
        if not candidate.file_edits:
            return ShadowOutcome(
                candidate_id=candidate.candidate_id,
                summary=candidate.summary,
                syntax_ok=False,
                all_passed=False,
                passed_tests=[],
                failed_tests=[],
                regressed_tests=[],
                energy=1.0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_summary="Candidate contains no file_edits",
                file_edits_count=0,
            )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            shadow_root = Path(tmp_dir)
            _copy_repo_to_shadow(root, shadow_root)

            # 1. Apply edits strictly inside shadow_root and validate Python syntax
            for raw_path, content in candidate.file_edits.items():
                try:
                    target = _resolve_jailed(shadow_root, raw_path)
                except ValueError as exc:
                    return ShadowOutcome(
                        candidate_id=candidate.candidate_id,
                        summary=candidate.summary,
                        syntax_ok=False,
                        all_passed=False,
                        passed_tests=[],
                        failed_tests=[],
                        regressed_tests=[],
                        energy=1.0,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        error_summary=str(exc),
                        file_edits_count=len(candidate.file_edits),
                    )
                rel = normalize_repo_path(str(target), shadow_root)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                if rel.endswith(".py"):
                    try:
                        ast.parse(content, filename=rel)
                    except SyntaxError as exc:
                        return ShadowOutcome(
                            candidate_id=candidate.candidate_id,
                            summary=candidate.summary,
                            syntax_ok=False,
                            all_passed=False,
                            passed_tests=[],
                            failed_tests=[],
                            regressed_tests=[],
                            energy=1.0,
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            error_summary=f"SyntaxError in {rel}: {exc.msg} (line {exc.lineno})",
                            file_edits_count=len(candidate.file_edits),
                        )

            # 2. Execute real verification tests in shadow sandbox
            all_passed, rc, cur_tests, output = run_shadow_tests(
                shadow_root,
                verify_cmd=verify_cmd,
                timeout_sec=self.timeout_sec,
            )
            passed_tests = sorted(t for t, st in cur_tests.items() if st == "pass")
            failed_tests = sorted(t for t, st in cur_tests.items() if st == "fail")
            regressed_tests = sorted(
                t for t, prev in baseline_map.items() if prev == "pass" and cur_tests.get(t) == "fail"
            )

            # If baseline tests existed and suddenly unittest failed to import/discover them (0 parsed & rc != 0)
            if not all_passed and rc != 0 and not cur_tests and baseline_map:
                regressed_tests = sorted(t for t, prev in baseline_map.items() if prev == "pass")

            # 3. Optional V3 Counterfactual World Probes (strictly inside ephemeral shadow_root)
            cf_all_passed = True
            cf_passed_tests: list[str] = []
            cf_failed_tests: list[str] = []
            cf_regressed_tests: list[str] = []
            cf_error_summary = ""
            has_cf = bool(counterfactual_files)

            if has_cf and counterfactual_files is not None:
                for raw_cf_path, cf_content in counterfactual_files.items():
                    cf_target = _resolve_jailed(shadow_root, raw_cf_path)
                    cf_target.parent.mkdir(parents=True, exist_ok=True)
                    cf_target.write_text(cf_content, encoding="utf-8")
                cf_cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", cf_start_dir, "-v"]
                cf_ok, _, cf_parsed, cf_out = run_shadow_tests(
                    shadow_root,
                    verify_cmd=cf_cmd,
                    timeout_sec=self.timeout_sec,
                )
                cf_all_passed = cf_ok
                cf_passed_tests = sorted(t for t, st in cf_parsed.items() if st == "pass")
                cf_failed_tests = sorted(t for t, st in cf_parsed.items() if st == "fail")
                base_cf = baseline_cf_map or {}
                cf_regressed_tests = sorted(
                    t for t, prev in base_cf.items() if prev == "pass" and cf_parsed.get(t) == "fail"
                )
                if not cf_ok:
                    cf_error_summary = cf_out[-1200:]

            total_tests = len(passed_tests) + len(failed_tests)
            if has_cf:
                reg_penalty = 0.55 if regressed_tests else 0.0
                if total_tests > 0:
                    pub_fail_penalty = 0.25 * (len(failed_tests) / total_tests)
                elif not all_passed:
                    pub_fail_penalty = 0.25
                else:
                    pub_fail_penalty = 0.0

                total_cf = len(cf_passed_tests) + len(cf_failed_tests)
                if total_cf > 0:
                    cf_fail_penalty = 0.16 * (len(cf_failed_tests) / total_cf)
                elif not cf_all_passed:
                    cf_fail_penalty = 0.16
                else:
                    cf_fail_penalty = 0.0
                cf_reg_penalty = 0.02 if cf_regressed_tests else 0.0
                size_tiebreak = 0.02 * min(1.0, len(candidate.file_edits) / 5.0)
                energy = min(
                    1.0,
                    round(reg_penalty + pub_fail_penalty + cf_fail_penalty + cf_reg_penalty + size_tiebreak, 4),
                )
            else:
                reg_penalty = 0.60 if regressed_tests else 0.0
                if total_tests > 0:
                    fail_penalty = 0.35 * (len(failed_tests) / total_tests)
                elif not all_passed:
                    fail_penalty = 0.35
                else:
                    fail_penalty = 0.0
                size_tiebreak = 0.05 * min(1.0, len(candidate.file_edits) / 5.0)
                energy = min(1.0, round(reg_penalty + fail_penalty + size_tiebreak, 4))

            return ShadowOutcome(
                candidate_id=candidate.candidate_id,
                summary=candidate.summary,
                syntax_ok=True,
                all_passed=all_passed,
                passed_tests=passed_tests,
                failed_tests=failed_tests,
                regressed_tests=regressed_tests,
                energy=energy,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_summary="" if all_passed else output[-500:],
                file_edits_count=len(candidate.file_edits),
                cf_all_passed=cf_all_passed,
                cf_passed_tests=cf_passed_tests,
                cf_failed_tests=cf_failed_tests,
                cf_regressed_tests=cf_regressed_tests,
                cf_error_summary=cf_error_summary,
            )
