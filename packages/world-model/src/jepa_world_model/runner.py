"""End-to-end multi-step CodingAgentRunner supporting baseline ReAct and JEPA Harness modes."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import WorldModelConfig
from .encoder import normalize_repo_path
from .engine import JEPAWorldModelEngine
from .llm.base import LLMProvider
from .models import AbstractAction, ActualOutcome
from .shadow import ShadowCandidate

_TEST_LINE_RE = re.compile(r"^([A-Za-z0-9_.]+)\s+\([^)]+\)\s+\.\.\.\s+(ok|FAIL|ERROR)\s*$", re.MULTILINE)


@dataclass
class RunMetrics:
    mode: str
    task_name: str
    passed: bool
    steps: int
    coder_llm_calls: int
    predictor_llm_calls: int
    static_short_circuits: int
    mutations: int
    test_runs: int
    test_failures: int
    gate_interceptions: int
    fork_calls: int
    auto_rollbacks: int
    elapsed_sec: float
    trajectories_logged: int
    final_summary: str
    shadow_rejections: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_jailed_path(repo_root: Path, raw_path: str) -> Path:
    """Resolve raw_path strictly inside repo_root; raise ValueError on traversal."""
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("Empty path is not allowed")
    root_resolved = repo_root.resolve()
    candidate = (root_resolved / cleaned).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal outside repo_root blocked: {raw_path}") from exc
    return candidate


def _parse_unittest_results(output: str) -> dict[str, str]:
    results: dict[str, str] = {}
    for match in _TEST_LINE_RE.finditer(output):
        test_name = match.group(1)
        status = match.group(2)
        results[test_name] = "pass" if status == "ok" else "fail"
    return results


def run_repo_tests(repo_root: Path, timeout_sec: float = 15.0) -> tuple[bool, int, dict[str, str], str]:
    """Execute `python -B -m unittest discover -s . -v` inside repo_root (no stale .pyc)."""
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", ".", "-v"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        parsed = _parse_unittest_results(combined)
        passed = proc.returncode == 0
        return passed, proc.returncode, parsed, combined.strip()[-1500:]
    except subprocess.TimeoutExpired:
        return False, -1, {}, "unittest timed out"
    except Exception as exc:
        return False, -1, {}, f"unittest execution failed: {exc}"


def _normalize_coder_decision(raw: Any) -> tuple[str, dict[str, Any]] | None:
    """Extract (tool_name, args_dict) from canonical or slightly aliased coder JSON."""
    if not isinstance(raw, dict):
        return None
    tool_val = raw.get("tool") or raw.get("tool_name") or raw.get("name") or raw.get("action")
    if not isinstance(tool_val, str) or not tool_val.strip():
        return None
    tool = tool_val.strip()

    args_val = raw.get("args")
    if args_val is None:
        args_val = raw.get("arguments")
    if args_val is None:
        args_val = raw.get("parameters")

    if isinstance(args_val, dict):
        return tool, dict(args_val)

    # Fall back to top-level parameters if args wrapper was omitted
    ignored = {"tool", "tool_name", "name", "action", "args", "arguments", "parameters"}
    flattened = {k: v for k, v in raw.items() if k not in ignored}
    return tool, flattened


class CodingAgentRunner:
    """Runs a real multi-step coding task in either `react` or `jepa` harness mode."""

    def __init__(
        self,
        coder_provider: LLMProvider,
        world_model_config: WorldModelConfig | None = None,
        max_steps: int = 12,
        state_dir: str | Path | None = None,
        fork_fan_in_threshold: int = 3,
        enable_focused_brief: bool = True,
        enable_shadow_guard: bool = True,
        v3_max_rounds: int = 4,
        v3_fork_width: int = 2,
        v4_weights_path: str | Path | None = None,
        v5_weights_path: str | Path | None = None,
        v6_weights_path: str | Path | None = None,
        v4_latent_prune_top_k: int | None = None,
    ) -> None:
        self.coder_provider = coder_provider
        self.world_model_config = world_model_config or WorldModelConfig.from_env()
        self.max_steps = max_steps
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.fork_fan_in_threshold = fork_fan_in_threshold
        self.enable_focused_brief = enable_focused_brief
        self.enable_shadow_guard = enable_shadow_guard
        self.v3_max_rounds = v3_max_rounds
        self.v3_fork_width = v3_fork_width
        self.v4_weights_path = (
            Path(v4_weights_path)
            if v4_weights_path is not None
            else Path("e:/Desktop/software/jepa-agent/data/code_jepa_v4_weights.npz")
        )
        self.v5_weights_path = (
            Path(v5_weights_path)
            if v5_weights_path is not None
            else Path("e:/Desktop/software/jepa-agent/data/code_jepa_v5_weights.npz")
        )
        self.v6_weights_path = (
            Path(v6_weights_path)
            if v6_weights_path is not None
            else Path("e:/Desktop/software/jepa-agent/data/code_jepa_v6_weights.npz")
        )
        self.v4_latent_prune_top_k = v4_latent_prune_top_k

    def run(
        self,
        repo_root: str | Path,
        task_name: str,
        goal: str,
        mode: str = "jepa",
        invariants: list[str] | None = None,
        session_id: str | None = None,
    ) -> RunMetrics:
        if mode not in ("react", "jepa", "jepa_v3", "jepa_v4", "jepa_v5", "jepa_v6"):
            raise ValueError(
                f"Unsupported mode {mode!r}; expected 'react', 'jepa', 'jepa_v3', 'jepa_v4', 'jepa_v5', or 'jepa_v6'"
            )

        if mode in ("jepa_v3", "jepa_v4", "jepa_v5", "jepa_v6"):
            from .search import ShadowTreeSearcher

            weights_path = (
                self.v6_weights_path
                if mode == "jepa_v6"
                else (
                    self.v5_weights_path
                    if mode == "jepa_v5"
                    else (self.v4_weights_path if mode == "jepa_v4" else None)
                )
            )
            searcher = ShadowTreeSearcher(
                coder_provider=self.coder_provider,
                world_model_config=self.world_model_config,
                state_dir=self.state_dir,
                max_rounds=self.v3_max_rounds,
                fork_width=self.v3_fork_width,
                neural_jepa_weights=weights_path,
                latent_prune_top_k=self.v4_latent_prune_top_k if mode in ("jepa_v4", "jepa_v5", "jepa_v6") else None,
                enable_adversarial_stress_gate=(mode == "jepa_v6"),
                mode_name=mode,
            )
            return searcher.run(
                repo_root=repo_root,
                task_name=task_name,
                goal=goal,
                invariants=invariants,
                session_id=session_id,
            )

        root = Path(repo_root).resolve()
        sid = session_id or f"{mode}-{task_name}"
        t0 = time.perf_counter()

        steps = 0
        coder_calls = 0
        predictor_calls = 0
        short_circuits = 0
        mutations = 0
        test_runs = 0
        test_failures = 0
        gate_interceptions = 0
        fork_calls = 0
        auto_rollbacks = 0
        shadow_rejections = 0
        final_summary = ""
        error_msg: str | None = None

        _, _, baseline_tests, baseline_out = run_repo_tests(root)
        last_known_tests: dict[str, str] = dict(baseline_tests)

        engine: JEPAWorldModelEngine | None = None
        latest_ws = None
        world_summary = ""
        focused_brief = ""
        forked_files: set[str] = set()
        if mode == "jepa":
            engine = JEPAWorldModelEngine(
                config=self.world_model_config,
                state_dir=self.state_dir,
            )
            latest_ws = engine.encode(
                session_id=sid,
                repo_root=root,
                goal=goal,
                invariants=invariants or [],
                verification_matrix=baseline_tests,
            )
            world_summary = latest_ws.to_compact_summary()
            if self.enable_focused_brief:
                focused_brief, _ = engine.build_focused_brief(
                    session_id=sid,
                    repo_root=root,
                    goal=goal,
                    test_output=baseline_out,
                )
                latest_ws = engine._ensure_session(sid, root).world_state

        history: list[dict[str, Any]] = []
        system_prompt = self._build_system_prompt(mode)
        consecutive_format_errors = 0

        for step_idx in range(1, self.max_steps + 1):
            steps = step_idx
            user_payload: dict[str, Any] = {
                "task_name": task_name,
                "goal": goal,
                "invariants": invariants or [],
                "step": step_idx,
                "max_steps": self.max_steps,
                "initial_test_status": baseline_tests or {"suite": "failing" if "FAIL" in baseline_out or "ERROR" in baseline_out else "unknown"},
                "history": history[-10:],
                "instruction": "Choose the single next JSON tool action to progress toward the goal.",
            }
            if mode == "jepa":
                if step_idx == 1 and focused_brief:
                    user_payload["jepa_focused_brief"] = focused_brief
                else:
                    user_payload["jepa_world_state"] = world_summary

            coder_calls += 1
            raw_decision = self.coder_provider.complete_json(
                system_prompt,
                json.dumps(user_payload, ensure_ascii=False),
            )
            normalized = _normalize_coder_decision(raw_decision)
            if normalized is None:
                consecutive_format_errors += 1
                diag = getattr(self.coder_provider, "last_error", None)
                if not diag and isinstance(raw_decision, dict):
                    diag = f"unexpected JSON keys={list(raw_decision.keys())}"
                diag_text = diag or "empty or non-JSON response"
                history.append({
                    "step": step_idx,
                    "format_error": diag_text,
                    "reminder": 'Return strictly one JSON object: {"tool": "...", "args": {...}}',
                })
                if consecutive_format_errors > 2:
                    error_msg = f"Coder LLM failed repeatedly ({diag_text})"
                    break
                continue

            consecutive_format_errors = 0
            tool, args = normalized

            if tool == "finish":
                final_summary = str(args.get("summary") or "Completed")
                history.append({"step": step_idx, "tool": "finish", "summary": final_summary})
                break

            if tool == "list_files":
                files = sorted(
                    p.relative_to(root).as_posix()
                    for p in root.rglob("*")
                    if p.is_file() and ".jepa" not in p.parts and "__pycache__" not in p.parts
                )
                history.append({"step": step_idx, "tool": "list_files", "files": files})
                continue

            if tool == "read_file":
                raw_path = str(args.get("path") or "")
                try:
                    target = _resolve_jailed_path(root, raw_path)
                    rel = normalize_repo_path(str(target), root)
                    content = target.read_text(encoding="utf-8", errors="replace")
                    if engine is not None:
                        latest_ws = engine.mark_inspected(sid, [rel], root)
                    history.append({
                        "step": step_idx,
                        "tool": "read_file",
                        "path": rel,
                        "content": content[:4000],
                    })
                except Exception as exc:
                    history.append({"step": step_idx, "tool": "read_file", "path": raw_path, "error": str(exc)})
                continue

            if tool == "read_files":
                raw_paths = args.get("paths")
                if not isinstance(raw_paths, list) or not raw_paths:
                    history.append({"step": step_idx, "tool": "read_files", "error": "paths must be a non-empty list"})
                    continue
                files_out: dict[str, str] = {}
                read_errors: dict[str, str] = {}
                inspected_batch: list[str] = []
                for rp in raw_paths[:5]:
                    rp_str = str(rp)
                    try:
                        target = _resolve_jailed_path(root, rp_str)
                        rel = normalize_repo_path(str(target), root)
                        files_out[rel] = target.read_text(encoding="utf-8", errors="replace")[:2500]
                        inspected_batch.append(rel)
                    except Exception as exc:
                        read_errors[rp_str] = str(exc)
                if engine is not None and inspected_batch:
                    latest_ws = engine.mark_inspected(sid, inspected_batch, root)
                entry: dict[str, Any] = {
                    "step": step_idx,
                    "tool": "read_files",
                    "files": files_out,
                }
                if read_errors:
                    entry["errors"] = read_errors
                history.append(entry)
                continue

            if tool == "run_tests":
                test_runs += 1
                ok, rc, parsed, out = run_repo_tests(root)
                if not ok:
                    test_failures += 1
                last_known_tests.update(parsed)
                if engine is not None and parsed:
                    latest_ws = engine.encode(session_id=sid, repo_root=root, verification_matrix=parsed)
                history.append({
                    "step": step_idx,
                    "tool": "run_tests",
                    "passed": ok,
                    "exit_code": rc,
                    "test_results": parsed,
                    "output": out[-900:],
                })
                continue

            if tool == "fork_plan":
                if mode != "jepa" or engine is None:
                    history.append({
                        "step": step_idx,
                        "tool": "fork_plan",
                        "error": "fork_plan is only available in jepa mode",
                    })
                    continue
                raw_cands = args.get("candidates")
                if not isinstance(raw_cands, list) or not raw_cands:
                    history.append({"step": step_idx, "tool": "fork_plan", "error": "candidates must be a non-empty list"})
                    continue
                actions = [
                    AbstractAction(
                        action_id=str(c.get("action_id") or f"cand-{i}"),
                        tool_name="write_file",
                        kind="write",
                        summary=str(c.get("summary") or ""),
                        target_files=[str(f) for f in c.get("target_files", [])],
                    )
                    for i, c in enumerate(raw_cands, start=1)
                    if isinstance(c, dict)
                ]
                if not actions:
                    history.append({"step": step_idx, "tool": "fork_plan", "error": "no valid candidate objects"})
                    continue
                fork_calls += 1
                fork_res = engine.plan_fork(sid, actions, root)
                for act in actions:
                    for tf in act.target_files:
                        forked_files.add(normalize_repo_path(tf, root))
                for cand in fork_res.ranked_candidates:
                    prov = cand.get("provider_used")
                    if prov == "static-short-circuit":
                        short_circuits += 1
                    elif prov and prov != "heuristic":
                        predictor_calls += 1
                history.append({
                    "step": step_idx,
                    "tool": "fork_plan",
                    "selected_action_id": fork_res.selected_action.action_id,
                    "decision": fork_res.decision.decision,
                    "ranked_candidates": fork_res.ranked_candidates,
                })
                continue

            if tool == "shadow_fork_apply":
                if mode != "jepa" or engine is None:
                    history.append({
                        "step": step_idx,
                        "tool": "shadow_fork_apply",
                        "error": "shadow_fork_apply is only available in jepa mode",
                    })
                    continue
                raw_cands = args.get("candidates")
                if not isinstance(raw_cands, list) or not raw_cands:
                    history.append({
                        "step": step_idx,
                        "tool": "shadow_fork_apply",
                        "error": "candidates must be a non-empty list",
                    })
                    continue
                shadow_cands = [
                    ShadowCandidate.from_dict(c)
                    for c in raw_cands
                    if isinstance(c, dict)
                ]
                if not shadow_cands:
                    history.append({
                        "step": step_idx,
                        "tool": "shadow_fork_apply",
                        "error": "no valid shadow candidate objects",
                    })
                    continue
                for sc in shadow_cands:
                    for fp in sc.file_edits:
                        forked_files.add(normalize_repo_path(fp, root))

                fork_calls += 1
                shadow_res = engine.shadow_eval(
                    session_id=sid,
                    repo_root=root,
                    candidates_raw=shadow_cands,
                    baseline_tests=last_known_tests,
                    auto_apply=True,
                )
                test_runs += len(shadow_cands)
                test_failures += sum(1 for o in shadow_res.outcomes if not o.all_passed)

                if shadow_res.applied and shadow_res.winner_id is not None:
                    winner_cand = next((c for c in shadow_cands if c.candidate_id == shadow_res.winner_id), None)
                    winner_out = next((o for o in shadow_res.outcomes if o.candidate_id == shadow_res.winner_id), None)
                    if winner_cand is not None:
                        mutations += len(winner_cand.file_edits)
                    if winner_out is not None:
                        for t in winner_out.passed_tests:
                            last_known_tests[t] = "pass"
                        for t in winner_out.failed_tests:
                            last_known_tests[t] = "fail"
                    latest_ws = engine._ensure_session(sid, root).world_state
                    world_summary = latest_ws.to_compact_summary()
                    history.append({
                        "step": step_idx,
                        "tool": "shadow_fork_apply",
                        "status": "applied_winner",
                        "winner_id": shadow_res.winner_id,
                        "all_passed": bool(winner_out and winner_out.all_passed),
                        "outcomes": [o.to_dict() for o in shadow_res.outcomes],
                    })
                else:
                    shadow_rejections += 1
                    history.append({
                        "step": step_idx,
                        "tool": "shadow_fork_apply",
                        "status": "all_candidates_rejected_in_shadow",
                        "workspace_untouched": True,
                        "outcomes": [o.to_dict() for o in shadow_res.outcomes],
                    })
                continue

            if tool == "write_file":
                raw_path = str(args.get("path") or "")
                new_content = str(args.get("content") or "")
                summary = str(args.get("summary") or f"write_file on {raw_path}")
                try:
                    target = _resolve_jailed_path(root, raw_path)
                except ValueError as exc:
                    history.append({"step": step_idx, "tool": "write_file", "path": raw_path, "error": str(exc)})
                    continue

                rel = normalize_repo_path(str(target), root)

                # JEPA pre-execution prediction & gating
                if mode == "jepa" and engine is not None:
                    if latest_ws is not None:
                        callers = latest_ws.dependents_graph.get(rel, [])
                        if len(callers) >= self.fork_fan_in_threshold and rel not in forked_files:
                            gate_interceptions += 1
                            short_circuits += 1
                            history.append({
                                "step": step_idx,
                                "tool": "write_file",
                                "path": rel,
                                "blocked_by_jepa_gate": True,
                                "gate_decision": "fork_required",
                                "reason": (
                                    f"JEPA Fork Gate: '{rel}' has {len(callers)} downstream callers "
                                    f"({', '.join(callers[:6])}). Call shadow_fork_apply or fork_plan with 2-3 "
                                    f"candidate designs before editing."
                                ),
                            })
                            continue

                    action = AbstractAction(
                        action_id=f"act-{step_idx}",
                        tool_name="write_file",
                        kind="write",
                        summary=summary,
                        target_files=[rel],
                    )
                    _, pred, gate = engine.predict_and_gate(sid, action, root)
                    if pred.provider_used == "static-short-circuit":
                        short_circuits += 1
                    elif pred.provider_used != "heuristic":
                        predictor_calls += 1

                    if gate.decision in ("deny", "probe"):
                        gate_interceptions += 1
                        history.append({
                            "step": step_idx,
                            "tool": "write_file",
                            "path": rel,
                            "blocked_by_jepa_gate": True,
                            "gate_decision": gate.decision,
                            "reason": gate.reason,
                            "suggested_probe": gate.suggested_probe,
                        })
                        continue

                    if self.enable_shadow_guard:
                        shadow_res = engine.shadow_eval(
                            session_id=sid,
                            repo_root=root,
                            candidates_raw=[
                                ShadowCandidate(
                                    candidate_id=f"write-{step_idx}",
                                    summary=summary,
                                    file_edits={rel: new_content},
                                )
                            ],
                            baseline_tests=last_known_tests,
                            auto_apply=True,
                        )
                        test_runs += 1
                        o = shadow_res.outcomes[0]
                        if not o.all_passed:
                            test_failures += 1
                        if not shadow_res.applied:
                            shadow_rejections += 1
                            auto_rollbacks += 1
                            history.append({
                                "step": step_idx,
                                "tool": "write_file",
                                "path": rel,
                                "status": "rejected_in_shadow",
                                "workspace_untouched": True,
                                "regressed_tests": o.regressed_tests,
                                "error": o.error_summary or f"Rejected in shadow sandbox: broke {', '.join(o.regressed_tests)}",
                            })
                            continue

                        mutations += 1
                        for t in o.passed_tests:
                            last_known_tests[t] = "pass"
                        for t in o.failed_tests:
                            last_known_tests[t] = "fail"
                        latest_ws = engine._ensure_session(sid, root).world_state
                        world_summary = latest_ws.to_compact_summary()
                        history.append({
                            "step": step_idx,
                            "tool": "write_file",
                            "path": rel,
                            "status": "applied",
                            "tests_passed": o.all_passed,
                            "passed_tests": o.passed_tests,
                            "failed_tests": o.failed_tests,
                            "output": o.error_summary,
                        })
                        continue

                existed = target.exists()
                prev_content = target.read_text(encoding="utf-8", errors="replace") if existed else None
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(new_content, encoding="utf-8")
                mutations += 1

                if mode == "jepa" and engine is not None:
                    # Syntax check + test check for Surprise calibration
                    syntax_err: str | None = None
                    if rel.endswith(".py"):
                        try:
                            ast.parse(new_content, filename=rel)
                        except SyntaxError as exc:
                            syntax_err = f"SyntaxError: {exc.msg} (line {exc.lineno})"

                    if syntax_err:
                        test_ok, rc, cur_tests, out = False, 1, {}, syntax_err
                        regressed: list[str] = []
                    else:
                        test_runs += 1
                        test_ok, rc, cur_tests, out = run_repo_tests(root)
                        if not test_ok:
                            test_failures += 1
                        regressed = [
                            t for t, status in last_known_tests.items()
                            if status == "pass" and cur_tests.get(t) == "fail"
                        ]

                    # Only pass regressed tests + newly failed tests as error surprise,
                    # so multi-file fixes don't trigger false rollbacks on file 1 of 2.
                    surprise_test_map: dict[str, str] = {}
                    for t in regressed:
                        surprise_test_map[t] = "fail"
                    for t, st in cur_tests.items():
                        if st == "pass":
                            surprise_test_map[t] = "pass"

                    broken_files = [rel] if syntax_err else []
                    has_regression = bool(syntax_err or regressed)
                    outcome = ActualOutcome(
                        tool_name="write_file",
                        is_error=has_regression,
                        exit_code=1 if has_regression else 0,
                        changed_files=[rel],
                        broken_files=broken_files,
                        test_results=surprise_test_map,
                        output_summary=syntax_err or (f"Regressed tests: {', '.join(regressed)}" if regressed else out[-400:]),
                    )
                    surprise, mem_entry, ws_after = engine.calibrate(sid, f"act-{step_idx}", outcome, root)
                    latest_ws = ws_after
                    world_summary = ws_after.to_compact_summary()

                    if has_regression and surprise.recommended_action == "rollback":
                        if existed and prev_content is not None:
                            target.write_text(prev_content, encoding="utf-8")
                        elif not existed and target.exists():
                            target.unlink()
                        auto_rollbacks += 1
                        history.append({
                            "step": step_idx,
                            "tool": "write_file",
                            "path": rel,
                            "status": "auto_rolled_back",
                            "surprise_score": surprise.surprise_score,
                            "surprise_type": surprise.surprise_type,
                            "lesson_learned": mem_entry.lesson if mem_entry else surprise.lesson_learned,
                            "regressed_tests": regressed,
                            "error": syntax_err or f"Reverted edit because it broke passing test(s): {', '.join(regressed)}",
                        })
                        continue

                    last_known_tests.update(cur_tests)
                    history.append({
                        "step": step_idx,
                        "tool": "write_file",
                        "path": rel,
                        "status": "applied",
                        "tests_passed": test_ok,
                        "test_results": cur_tests,
                        "surprise_score": surprise.surprise_score,
                        "output": out[-500:],
                    })
                else:
                    history.append({
                        "step": step_idx,
                        "tool": "write_file",
                        "path": rel,
                        "status": "applied",
                    })
                continue

            history.append({"step": step_idx, "error": f"Unknown tool '{tool}'"})

        final_passed, _, final_parsed, _ = run_repo_tests(root)
        trajectories_logged = 0
        if engine is not None:
            traj_file = engine._memory_for(root).trajectory_path
            if traj_file.is_file():
                trajectories_logged = len([ln for ln in traj_file.read_text(encoding="utf-8").splitlines() if ln.strip()])

        return RunMetrics(
            mode=mode,
            task_name=task_name,
            passed=final_passed,
            steps=steps,
            coder_llm_calls=coder_calls,
            predictor_llm_calls=predictor_calls,
            static_short_circuits=short_circuits,
            mutations=mutations,
            test_runs=test_runs,
            test_failures=test_failures,
            gate_interceptions=gate_interceptions,
            fork_calls=fork_calls,
            auto_rollbacks=auto_rollbacks,
            shadow_rejections=shadow_rejections,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            trajectories_logged=trajectories_logged,
            final_summary=final_summary or (f"final_tests={final_parsed}" if final_parsed else "ended"),
            error=error_msg,
        )

    @staticmethod
    def _build_system_prompt(mode: str) -> str:
        common = (
            "You are an autonomous software engineering agent fixing a local Python repository. "
            "At each step, respond with ONLY ONE JSON object representing your next tool call.\n"
            "Available tools:\n"
            '1. {"tool": "list_files", "args": {}}\n'
            '2. {"tool": "read_file", "args": {"path": "relative/path.py"}}\n'
            '3. {"tool": "read_files", "args": {"paths": ["path1.py", "path2.py"]}}  (batch read up to 5 files in one step)\n'
            '4. {"tool": "write_file", "args": {"path": "relative/path.py", "content": "FULL FILE CONTENT", "summary": "concise description of change"}}\n'
            '5. {"tool": "run_tests", "args": {}}\n'
            '6. {"tool": "finish", "args": {"summary": "what was changed and verified"}}\n'
        )
        if mode == "jepa":
            return (
                common
                + '7. {"tool": "shadow_fork_apply", "args": {"candidates": [{"candidate_id": "c1", "summary": "...", "edits": {"rel/path.py": "FULL CONTENT"}}]}}  (test 1-3 complete multi-file candidate fixes in parallel isolated shadow sandboxes and atomically apply the passing winner)\n'
                '8. {"tool": "fork_plan", "args": {"candidates": [{"action_id": "c1", "target_files": ["..."], "summary": "..."}]}}\n\n'
                "JEPA V2 Harness Rules:\n"
                "- Step 1 already includes jepa_focused_brief with failing test output, core module excerpts, and caller map. Do NOT waste steps calling list_files or re-reading files already shown there unless truncated.\n"
                "- Prefer shadow_fork_apply to apply multi-file edits or compare 2 candidate fixes in isolated shadow sandboxes in ONE step — if all_passed=true, call finish immediately.\n"
                "- All writes are verified in a shadow sandbox before touching the workspace, so broken edits are safely rejected without leaving dirty state.\n"
                "- Output strict JSON only."
            )
        return (
            common
            + "\nRules:\n"
            "- Inspect what you need, edit files with full valid Python content, run_tests to verify, then finish.\n"
            "- Output strict JSON only."
        )
