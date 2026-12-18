"""Anti-Circular Counterfactual World Probe Synthesizer (Code-JEPA V3).

Implements R0 §3.2 Anti-Circularity Protocol:
- Runs ONCE at Step 0 BEFORE any candidate patch exists.
- Sees ONLY the goal, invariants, public API signatures/callers, and public tests
  (never sees candidate patch implementations).
- Runs synthesized probes in an isolated shadow copy of s_0 and AST-prunes any
  probe method that invents nonexistent APIs/signatures so hallucinated probes
  never pollute shadow energy scoring.
"""

from __future__ import annotations

import ast
import json
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .llm.base import LLMProvider
from .shadow import _copy_repo_to_shadow, run_shadow_tests

CF_PROBE_DIR = "_jepa_cf_probes"
CF_PROBE_REL_PATH = f"{CF_PROBE_DIR}/test_cf_probes.py"
CF_STRESS_REL_PATH = f"{CF_PROBE_DIR}/test_cf_stress.py"

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_ERROR_BLOCK_RE = re.compile(
    r"^={10,}\n(ERROR|FAIL):\s+([A-Za-z0-9_]+)\s+\([^)]+\)\n-{10,}\n(.*?)(?=\n={10,}|\n-{10,}\nRan \d+ test|\Z)",
    re.MULTILINE | re.DOTALL,
)

_API_HALLUCINATION_MARKERS = (
    "ImportError:",
    "ModuleNotFoundError:",
    "NameError:",
    "SyntaxError:",
    "takes ",
    "unexpected keyword argument",
    "missing 1 required positional argument",
    "missing 2 required positional arguments",
    "missing 3 required positional arguments",
    "object has no attribute",
    "module '",
)


@dataclass
class CounterfactualProbeSuite:
    probe_rel_path: str = CF_PROBE_REL_PATH
    probe_code: str = ""
    method_names: list[str] = field(default_factory=list)
    baseline_results: dict[str, str] = field(default_factory=dict)
    pruned_methods: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0

    @property
    def is_valid(self) -> bool:
        return bool(self.probe_code.strip() and self.method_names)

    def to_shadow_files(self) -> dict[str, str]:
        if not self.is_valid:
            return {}
        return {
            f"{CF_PROBE_DIR}/__init__.py": "",
            self.probe_rel_path: self.probe_code,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    m = _CODE_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text


def _list_test_methods(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                    names.append(item.name)
    return names


class _PruneMethodsTransformer(ast.NodeTransformer):
    def __init__(self, drop_names: set[str]) -> None:
        self.drop_names = drop_names

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST | None:
        if node.name in self.drop_names:
            return None
        return node


def _prune_methods_from_code(code: str, drop_names: set[str]) -> str:
    if not drop_names:
        return code
    tree = ast.parse(code)
    new_tree = _PruneMethodsTransformer(drop_names).visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree) + "\n"


def extract_probe_method_sources(probe_code: str, method_names: list[str]) -> str:
    """Extract source code of specific failing counterfactual test methods for targeted feedback."""
    if not probe_code or not method_names:
        return ""
    wanted = set(method_names)
    try:
        tree = ast.parse(probe_code)
    except SyntaxError:
        return ""
    snippets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            snippets.append(ast.unparse(node))
    return "\n\n".join(snippets)


def _detect_api_hallucinated_methods(
    unittest_output: str,
    valid_method_names: set[str],
    probe_filename: str = "test_cf_probes.py",
) -> set[str]:
    bad: set[str] = set()
    for match in _ERROR_BLOCK_RE.finditer(unittest_output):
        kind = match.group(1)
        method_name = match.group(2)
        tb = match.group(3)
        if method_name not in valid_method_names:
            continue
        if kind != "ERROR":
            continue
        # Only prune methods that call nonexistent symbols/signatures inside the probe file itself
        if probe_filename in tb and any(marker in tb for marker in _API_HALLUCINATION_MARKERS):
            # Keep RecursionError/ZeroDivisionError/domain errors; only drop API-mismatch errors
            if "TypeError:" in tb and not any(
                sig in tb for sig in ("takes ", "unexpected keyword", "required positional")
            ):
                continue
            bad.add(method_name)
    return bad


class CounterfactualProbeSynthesizer:
    """Synthesizes independent adversarial unittest probes at Step 0 before patching."""

    def __init__(self, llm_provider: LLMProvider, timeout_sec: float = 15.0) -> None:
        self.llm_provider = llm_provider
        self.timeout_sec = timeout_sec

    def synthesize(
        self,
        repo_root: str | Path,
        goal: str,
        invariants: list[str],
        focused_brief: str,
        full_target_files: dict[str, str],
        public_test_files: dict[str, str],
    ) -> CounterfactualProbeSuite:
        t0 = time.perf_counter()
        if not self.llm_provider.is_configured():
            return CounterfactualProbeSuite(elapsed_sec=round(time.perf_counter() - t0, 3))

        system_prompt = (
            "You are an independent adversarial QA & formal-verification engineer building a "
            "Counterfactual World Probe suite BEFORE any fix is written.\n"
            "Your job is to catch 'Public Mirage' fixes — naive patches that pass weak smoke tests "
            "while violating deep domain invariants, edge cases, or cross-module contracts.\n\n"
            "Rules:\n"
            "1. Return strictly ONE JSON object: {\"test_code\": \"<valid standalone Python unittest module>\"}\n"
            "2. Use ONLY imports, classes, functions, method signatures, and exception classes that "
            "ACTUALLY EXIST in the provided repository files. Never invent new method names or keyword args.\n"
            "3. Write 6 to 8 focused, deterministic, fast test_* methods inside one unittest.TestCase subclass "
            "covering high-leverage axiomatic probe families relevant to this codebase:\n"
            "   - Boundary / degenerate inputs (0, empty, None/NULL, self-loops, unknown IDs, name collisions)\n"
            "   - Ordering / commutativity / idempotency / deduplication / conflict detection\n"
            "   - Atomicity & exception/crash recovery (rollback, try/finally state hygiene, torn/corrupt data)\n"
            "   - Dynamic topology / scoping / early-cutoff / isolation / side-effect short-circuiting\n"
            "4. Use pure Python stdlib only (unittest, tempfile, pathlib, itertools, etc.).\n"
            "5. Every assertion must reflect standard, unambiguous domain semantics grounded in the codebase.\n"
            "6. Output strict JSON only."
        )

        # Keep prompt compact and strictly grounded in pre-patch codebase
        trimmed_targets = {k: v[:5000] for k, v in list(full_target_files.items())[:6]}
        trimmed_tests = {k: v[:3000] for k, v in list(public_test_files.items())[:3]}
        user_payload = {
            "goal": goal,
            "invariants": invariants,
            "focused_brief": focused_brief[:3500],
            "existing_core_files": trimmed_targets,
            "existing_public_tests": trimmed_tests,
            "instruction": "Generate 6-8 adversarial unittest probes strictly using existing public APIs.",
        }

        raw = self.llm_provider.complete_json(
            system_prompt,
            json.dumps(user_payload, ensure_ascii=False),
        )
        if not isinstance(raw, dict):
            return CounterfactualProbeSuite(elapsed_sec=round(time.perf_counter() - t0, 3))

        code_val = raw.get("test_code") or raw.get("code") or raw.get("content") or ""
        if not isinstance(code_val, str) or not code_val.strip():
            return CounterfactualProbeSuite(elapsed_sec=round(time.perf_counter() - t0, 3))

        probe_code = _strip_code_fences(code_val)
        return self.validate_and_prune(repo_root=repo_root, probe_code=probe_code, started_at=t0)

    def synthesize_stress_probes(
        self,
        repo_root: str | Path,
        goal: str,
        invariants: list[str],
        focused_brief: str,
        full_target_files: dict[str, str],
        public_test_files: dict[str, str],
        existing_probe_names: list[str] | None = None,
    ) -> CounterfactualProbeSuite:
        """Synthesize 2nd-order adversarial stress probes strictly from pre-patch APIs to catch post-pass Mirages."""
        t0 = time.perf_counter()
        if not self.llm_provider.is_configured():
            return CounterfactualProbeSuite(probe_rel_path=CF_STRESS_REL_PATH, elapsed_sec=round(time.perf_counter() - t0, 3))

        system_prompt = (
            "You are a ruthless adversarial post-pass verifier.\n"
            "A patch might pass weak public smoke tests AND basic Step-0 probes while still hiding "
            "subtle 2nd-order semantic bugs under dynamic state transitions, re-entrancy, or operator boundary flips.\n\n"
            "Rules:\n"
            "1. Return strictly ONE JSON object: {\"test_code\": \"<valid standalone Python unittest module>\"}\n"
            "2. Use ONLY imports, classes, functions, method signatures, and exception classes that "
            "ACTUALLY EXIST in the provided pre-patch codebase. Never invent new APIs.\n"
            "3. Write 4 to 6 high-adversarial 2nd-order stress test_* methods (DO NOT repeat existing_probe_names) "
            "targeting multi-step dynamic interactions:\n"
            "   - Dynamic conditional dependency/route re-wiring mid-run (stale dependency/link cleanup when branches flip)\n"
            "   - Re-entrant callbacks / observers / watchers that mutate state or toggle sources during evaluation\n"
            "   - Exception-followed-by-recovery hygiene (verify state rolls back cleanly and valid operations succeed afterward)\n"
            "   - Boundary polarity (< vs <=, empty/singleton, interleaved concurrent permutations, repeated reopen idempotency)\n"
            "4. Use distinct test class and method names prefixed `test_stress_`.\n"
            "5. Output strict JSON only."
        )

        trimmed_targets = {k: v[:5000] for k, v in list(full_target_files.items())[:6]}
        trimmed_tests = {k: v[:2500] for k, v in list(public_test_files.items())[:3]}
        user_payload = {
            "goal": goal,
            "invariants": invariants,
            "focused_brief": focused_brief[:3000],
            "existing_probe_names": list(existing_probe_names or []),
            "pre_patch_core_files": trimmed_targets,
            "existing_public_tests": trimmed_tests,
            "instruction": "Generate 4-6 adversarial 2nd-order stress test_* methods strictly using existing public APIs.",
        }

        raw = self.llm_provider.complete_json(
            system_prompt,
            json.dumps(user_payload, ensure_ascii=False),
        )
        if not isinstance(raw, dict):
            return CounterfactualProbeSuite(probe_rel_path=CF_STRESS_REL_PATH, elapsed_sec=round(time.perf_counter() - t0, 3))

        code_val = raw.get("test_code") or raw.get("code") or raw.get("content") or ""
        if not isinstance(code_val, str) or not code_val.strip():
            return CounterfactualProbeSuite(probe_rel_path=CF_STRESS_REL_PATH, elapsed_sec=round(time.perf_counter() - t0, 3))

        probe_code = _strip_code_fences(code_val)
        return self.validate_and_prune(
            repo_root=repo_root,
            probe_code=probe_code,
            started_at=t0,
            probe_rel_path=CF_STRESS_REL_PATH,
        )

    def validate_and_prune(
        self,
        repo_root: str | Path,
        probe_code: str,
        started_at: float | None = None,
        probe_rel_path: str = CF_PROBE_REL_PATH,
    ) -> CounterfactualProbeSuite:
        """Validate syntax, run in isolated shadow copy, and AST-prune invalid-API probes."""
        t0 = started_at if started_at is not None else time.perf_counter()
        root = Path(repo_root).resolve()

        try:
            ast.parse(probe_code)
        except SyntaxError:
            return CounterfactualProbeSuite(probe_rel_path=probe_rel_path, elapsed_sec=round(time.perf_counter() - t0, 3))

        methods = _list_test_methods(probe_code)
        if not methods:
            return CounterfactualProbeSuite(probe_rel_path=probe_rel_path, elapsed_sec=round(time.perf_counter() - t0, 3))

        pruned: list[str] = []
        current_code = probe_code
        probe_filename = Path(probe_rel_path).name

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            shadow_root = Path(tmp_dir)
            _copy_repo_to_shadow(root, shadow_root)

            probe_dir = shadow_root / CF_PROBE_DIR
            probe_dir.mkdir(parents=True, exist_ok=True)
            (probe_dir / "__init__.py").write_text("", encoding="utf-8")
            probe_file = shadow_root / probe_rel_path
            probe_file.write_text(current_code, encoding="utf-8")

            cmd = ["python", "-B", "-m", "unittest", "discover", "-s", CF_PROBE_DIR, "-v"]
            import sys

            cmd[0] = sys.executable
            _, rc, parsed, out = run_shadow_tests(
                shadow_root,
                verify_cmd=cmd,
                timeout_sec=self.timeout_sec,
                max_output_chars=24000,
            )

            if rc != 0 and not parsed and "_FailedTest" in out:
                return CounterfactualProbeSuite(probe_rel_path=probe_rel_path, elapsed_sec=round(time.perf_counter() - t0, 3))

            bad_methods = _detect_api_hallucinated_methods(out, set(methods), probe_filename=probe_filename)
            if bad_methods:
                pruned = sorted(bad_methods)
                current_code = _prune_methods_from_code(current_code, bad_methods)
                remaining = _list_test_methods(current_code)
                if not remaining:
                    return CounterfactualProbeSuite(
                        probe_rel_path=probe_rel_path,
                        pruned_methods=pruned,
                        elapsed_sec=round(time.perf_counter() - t0, 3),
                    )
                probe_file.write_text(current_code, encoding="utf-8")
                _, _, parsed, _ = run_shadow_tests(shadow_root, verify_cmd=cmd, timeout_sec=self.timeout_sec)
                methods = remaining

        return CounterfactualProbeSuite(
            probe_rel_path=probe_rel_path,
            probe_code=current_code,
            method_names=methods,
            baseline_results=parsed,
            pruned_methods=pruned,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )
