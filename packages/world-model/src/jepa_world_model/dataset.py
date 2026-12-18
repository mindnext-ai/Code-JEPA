"""Grounded real-execution paired corpus generator for Code-JEPA V4 training & ablations.

Executes real candidate patches across Frontier & Frontier-Ultra repositories in isolated
shadow directories (running BOTH `tests/` and post-injected `hidden_tests/`) while
extracting strictly pre-execution static features `x_s` and `x_a`.
"""

from __future__ import annotations

import ast
import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from .encoder import StateEncoder
from .features import (
    extract_v4_action_features,
    extract_v4_state_features,
    extract_v5_action_features,
    extract_v5_state_features,
    extract_v6_action_features,
    extract_v6_state_features,
)
from .planner import discover_active_core_files
from .shadow import _copy_repo_to_shadow, _resolve_jailed, run_shadow_tests


def _ensure_benchmarks_on_path() -> None:
    bench_dir = Path(__file__).resolve().parents[4] / "benchmarks"
    if bench_dir.is_dir() and str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))


def _ast_remove_guard_sites(code: str, limit: int = 10) -> list[tuple[str, str]]:
    """Produce targeted single-site invariant/guard ablations of valid Python code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    mutants: list[tuple[str, str]] = []

    # 1. Collect all guard `if` statements (body contains Raise or Return)
    guard_ifs: list[int] = []
    # 2. Collect Try statements (with except or finally)
    try_nodes: list[int] = []
    # 3. Collect Compare/BoolOp/UnaryOp(Not) nodes
    cmp_nodes: list[int] = []
    bool_nodes: list[int] = []
    not_nodes: list[int] = []

    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.If) and any(isinstance(s, (ast.Raise, ast.Return)) for s in node.body):
            guard_ifs.append(idx)
        elif isinstance(node, ast.Try):
            try_nodes.append(idx)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = node.ops[0]
            if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                cmp_nodes.append(idx)
        elif isinstance(node, ast.BoolOp):
            bool_nodes.append(idx)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            not_nodes.append(idx)

    def _apply_idx_transform(target_idx: int, kind: str) -> str | None:
        cloned = copy.deepcopy(tree)
        # Assign deterministic pre-order IDs matching ast.walk
        all_nodes = list(ast.walk(cloned))
        if target_idx >= len(all_nodes):
            return None
        target = all_nodes[target_idx]

        class _Mutator(ast.NodeTransformer):
            def visit_If(self, node: ast.If) -> Any:
                self.generic_visit(node)
                if node is target and kind == "drop_guard":
                    if node.orelse:
                        return node.orelse
                    return ast.Pass()
                return node

            def visit_Try(self, node: ast.Try) -> Any:
                self.generic_visit(node)
                if node is target and kind == "unwrap_try":
                    return node.body if node.body else ast.Pass()
                return node

            def visit_Compare(self, node: ast.Compare) -> Any:
                self.generic_visit(node)
                if node is target and kind == "flip_cmp":
                    op = node.ops[0]
                    swap = {
                        ast.Lt: ast.LtE(),
                        ast.LtE: ast.Lt(),
                        ast.Gt: ast.GtE(),
                        ast.GtE: ast.Gt(),
                        ast.Eq: ast.NotEq(),
                        ast.NotEq: ast.Eq(),
                    }.get(type(op))
                    if swap is not None:
                        node.ops[0] = swap
                return node

            def visit_BoolOp(self, node: ast.BoolOp) -> Any:
                self.generic_visit(node)
                if node is target and kind == "flip_bool":
                    node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
                return node

            def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
                self.generic_visit(node)
                if node is target and kind == "drop_not":
                    return node.operand
                return node

        mutated = _Mutator().visit(cloned)
        ast.fix_missing_locations(mutated)
        try:
            src = ast.unparse(mutated)
            ast.parse(src)
            return src + "\n"
        except Exception:
            return None

    # Interleave different mutation types to maximize behavioral diversity
    schedule: list[tuple[int, str]] = []
    for lst, kname in (
        (guard_ifs, "drop_guard"),
        (try_nodes, "unwrap_try"),
        (cmp_nodes, "flip_cmp"),
        (bool_nodes, "flip_bool"),
        (not_nodes, "drop_not"),
    ):
        for i, node_idx in enumerate(lst):
            schedule.append((i * 5 + len(kname) % 3, f"{kname}:{node_idx}"))
    schedule.sort(key=lambda x: x[0])

    seen_code: set[str] = {code.strip()}
    for _, tag in schedule:
        if len(mutants) >= limit:
            break
        kname, idx_str = tag.split(":", 1)
        out = _apply_idx_transform(int(idx_str), kname)
        if out and out.strip() not in seen_code:
            seen_code.add(out.strip())
            mutants.append((kname, out))
    return mutants


def _make_benign_refactors(ref_solution: dict[str, str]) -> list[tuple[str, dict[str, str]]]:
    """Produce equivalent positive fixes preserving 100% semantics (module headers/pass-through)."""
    variants: list[tuple[str, dict[str, str]]] = [("golden_ref", dict(ref_solution))]
    # Variant 1: add harmless module docstring/comment trailer
    v1 = {
        k: v + "\n# Verified invariant-preserving implementation\n"
        for k, v in ref_solution.items()
    }
    variants.append(("golden_annotated", v1))

    # Variant 2: append an internal helper / explicit self-check comment block without changing logic
    v2 = {
        k: "# Code-JEPA hardened module\n" + v
        for k, v in ref_solution.items()
    }
    variants.append(("golden_prefixed", v2))
    return variants


def _generate_candidates_for_task(
    task: Any,
    public_files: dict[str, str],
    max_mutants: int = 30,
) -> list[tuple[str, dict[str, str]]]:
    """Generate diverse candidate edit sets spanning golden, partial, mirage-prone, & broken edits."""
    candidates: list[tuple[str, dict[str, str]]] = []
    ref = dict(task.reference_solution)
    ref_keys = sorted(ref.keys())

    # 1. Golden positive fixes (3 semantic variants)
    candidates.extend(_make_benign_refactors(ref))

    # 2. Partial multi-file fixes (apply subset of reference_solution files)
    if len(ref_keys) >= 2:
        for k in ref_keys:
            candidates.append((f"partial_only_{k}", {k: ref[k]}))
        if len(ref_keys) >= 3:
            candidates.append(("partial_missing_last", {k: ref[k] for k in ref_keys[:-1]}))

    # 3. Single-site AST guard/invariant ablation & operator perturbation on reference_solution
    per_file_budget = max(4, (max_mutants - len(candidates)) // max(1, len(ref_keys)))
    for k in ref_keys:
        muts = _ast_remove_guard_sites(ref[k], limit=per_file_budget + 2)
        for kind, mut_code in muts:
            edit_map = dict(ref)
            edit_map[k] = mut_code
            candidates.append((f"ast_{kind}_{k}", edit_map))

    # 4. Naive single-public-method drop / signature break & syntax error
    first_k = ref_keys[0]
    first_src = public_files.get(first_k, ref[first_k])
    lines = first_src.splitlines()
    if len(lines) > 4:
        candidates.append(("syntax_error", {first_k: "\n".join(lines[:4]) + "\n    def broken(:\n"}))
    candidates.append(("stub_regression", {first_k: '"""Broken stub."""\npass\n'}))
    candidates.append(("noop_initial", {first_k: first_src}))

    # Deduplicate by exact edit dict signature
    deduped: list[tuple[str, dict[str, str]]] = []
    seen_sigs: set[tuple[tuple[str, str], ...]] = set()
    for kind, edits in candidates:
        sig = tuple(sorted((k, v.strip()) for k, v in edits.items()))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        deduped.append((kind, edits))
        if len(deduped) >= max_mutants + 6:
            break
    return deduped


def _evaluate_candidate_real(
    base_repo: Path,
    task: Any,
    edits: dict[str, str],
    active_core: list[str],
    encoder: StateEncoder,
) -> dict[str, Any]:
    """Evaluate candidate edits against BOTH public `tests/` and injected `hidden_tests/`."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        shadow = Path(tmp)
        _copy_repo_to_shadow(base_repo, shadow)

        syntax_ok = True
        for raw_p, content in edits.items():
            target = _resolve_jailed(shadow, raw_p)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            if raw_p.endswith(".py"):
                try:
                    ast.parse(content, filename=raw_p)
                except SyntaxError:
                    syntax_ok = False

        if not syntax_ok:
            pub_ok, pub_ratio = False, 0.0
            hid_ok, hid_ratio = False, 0.0
            ws_next = encoder.encode(shadow, goal=task.goal, verification_matrix={"syntax": "fail"})
            x_next = extract_v4_state_features(
                shadow, ws_next, pub_results={"syntax": "fail"}, focus_files=active_core
            )
            return {
                "syntax_ok": False,
                "pub_passed": False,
                "pub_ratio": 0.0,
                "hidden_passed": False,
                "hidden_ratio": 0.0,
                "is_public_mirage": False,
                "true_energy": 1.0,
                "x_s_next": x_next,
            }

        pub_cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"]
        pub_ok, _, pub_parsed, _ = run_shadow_tests(shadow, verify_cmd=pub_cmd, timeout_sec=15.0)
        pub_tot = len(pub_parsed)
        pub_ratio = (sum(1 for v in pub_parsed.values() if v == "pass") / pub_tot) if pub_tot > 0 else (1.0 if pub_ok else 0.0)

        # Inject hidden tests purely for ground-truth grading inside ephemeral shadow dir
        from frontier_tasks import inject_hidden_tests

        inject_hidden_tests(task, shadow)
        hid_cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "hidden_tests", "-v"]
        hid_ok, _, hid_parsed, _ = run_shadow_tests(shadow, verify_cmd=hid_cmd, timeout_sec=15.0)
        hid_tot = len(hid_parsed)
        hid_ratio = (sum(1 for v in hid_parsed.values() if v == "pass") / hid_tot) if hid_tot > 0 else (1.0 if hid_ok else 0.0)

        ws_next = encoder.encode(shadow, goal=task.goal, verification_matrix=pub_parsed)
        x_next = extract_v4_state_features(
            shadow, ws_next, pub_results=pub_parsed, focus_files=active_core
        )
        true_energy = round(0.55 * (1.0 - pub_ratio) + 0.45 * (1.0 - hid_ratio), 6)
        return {
            "syntax_ok": True,
            "pub_passed": bool(pub_ok),
            "pub_ratio": round(pub_ratio, 6),
            "hidden_passed": bool(hid_ok),
            "hidden_ratio": round(hid_ratio, 6),
            "is_public_mirage": bool(pub_ok and not hid_ok),
            "true_energy": true_energy,
            "x_s_next": x_next,
        }


def build_v4_corpus(
    output_dir: str | Path | None = None,
    max_mutants_per_repo: int = 30,
    tasks: list[tuple[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build & persist real-execution transitions and same-parent paired forks across Frontier repos."""
    _ensure_benchmarks_on_path()
    from frontier_tasks import FRONTIER_TASKS, materialize_public_task
    from frontier_ultra_tasks import FRONTIER_ULTRA_TASKS

    if tasks is None:
        task_items = [("standard", t) for t in FRONTIER_TASKS] + [("ultra", t) for t in FRONTIER_ULTRA_TASKS]
    else:
        task_items = list(tasks)

    encoder = StateEncoder()
    transitions: list[dict[str, Any]] = []
    paired_forks: list[dict[str, Any]] = []

    for suite_name, task in task_items:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            base_repo = Path(tmp)
            materialize_public_task(task, base_repo)
            pub_cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"]
            _, _, base_pub, _ = run_shadow_tests(base_repo, verify_cmd=pub_cmd, timeout_sec=15.0)
            ws0 = encoder.encode(base_repo, goal=task.goal, verification_matrix=base_pub)
            active_core = discover_active_core_files(ws0, max_files=6)
            x_s0 = extract_v4_state_features(base_repo, ws0, pub_results=base_pub, focus_files=active_core)

            cand_specs = _generate_candidates_for_task(task, task.public_files, max_mutants=max_mutants_per_repo)
            repo_rows: list[dict[str, Any]] = []
            for idx, (cand_kind, edits) in enumerate(cand_specs):
                # Strictly pre-execution static action features BEFORE running any tests!
                x_a = extract_v4_action_features(base_repo, ws0, edits, active_core_files=active_core)
                ev = _evaluate_candidate_real(base_repo, task, edits, active_core, encoder)
                row = {
                    "repo_name": task.name,
                    "suite": suite_name,
                    "candidate_id": f"{task.name}-m{idx}",
                    "candidate_kind": cand_kind,
                    "x_s": x_s0,
                    "x_a": x_a,
                    "x_s_next": ev["x_s_next"],
                    "syntax_ok": ev["syntax_ok"],
                    "pub_passed": ev["pub_passed"],
                    "pub_ratio": ev["pub_ratio"],
                    "hidden_passed": ev["hidden_passed"],
                    "hidden_ratio": ev["hidden_ratio"],
                    "is_public_mirage": ev["is_public_mirage"],
                    "true_energy": ev["true_energy"],
                }
                transitions.append(row)
                repo_rows.append(row)

            # Construct balanced same-parent paired counterfactual forks within repo_name
            positives = [r for r in repo_rows if r["hidden_passed"]]
            negatives = [r for r in repo_rows if not r["hidden_passed"]]
            # Also include non-passing partial ordering pairs among negatives if distinct energy >= 0.15
            pair_count = 0
            for pos in positives:
                for neg in negatives:
                    if neg["true_energy"] - pos["true_energy"] < 0.04:
                        continue
                    paired_forks.append(
                        {
                            "repo_name": task.name,
                            "suite": suite_name,
                            "x_s": x_s0,
                            "x_a_pos": pos["x_a"],
                            "x_a_neg": neg["x_a"],
                            "energy_pos": pos["true_energy"],
                            "energy_neg": neg["true_energy"],
                            "pos_kind": pos["candidate_kind"],
                            "neg_kind": neg["candidate_kind"],
                            "is_hard_mirage_pair": bool(pos["pub_passed"] and neg["pub_passed"]),
                        }
                    )
                    pair_count += 1
                    if pair_count >= 90:
                        break
                if pair_count >= 90:
                    break

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "v4_corpus.jsonl").write_text(
            "\n".join(json.dumps(r) for r in transitions) + ("\n" if transitions else ""),
            encoding="utf-8",
        )
        (out_path / "v4_paired_forks.jsonl").write_text(
            "\n".join(json.dumps(p) for p in paired_forks) + ("\n" if paired_forks else ""),
            encoding="utf-8",
        )

    return transitions, paired_forks


def load_v4_corpus(input_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base = Path(input_dir)
    t_path = base / "v4_corpus.jsonl"
    p_path = base / "v4_paired_forks.jsonl"
    transitions = [json.loads(ln) for ln in t_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs = [json.loads(ln) for ln in p_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return transitions, pairs


def _ast_multi_site_mirages(code: str, limit: int = 4) -> list[tuple[str, str]]:
    """Produce realistic multi-site contract-omission Mirage mutants (`strip_finally`, `multi_drop_guards`, `neuter_raise`)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    finally_tries: list[int] = []
    guard_ifs: list[int] = []
    guard_raises: list[int] = []

    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.Try) and node.finalbody:
            finally_tries.append(idx)
        elif isinstance(node, ast.If) and any(isinstance(s, (ast.Raise, ast.Return)) for s in node.body):
            guard_ifs.append(idx)
            for s_idx, sub in enumerate(ast.walk(tree)):
                if isinstance(sub, ast.Raise) and sub in ast.walk(node):
                    guard_raises.append(s_idx)

    # Deduplicate guard_raises preserving order
    seen_gr: set[int] = set()
    guard_raises = [x for x in guard_raises if not (x in seen_gr or seen_gr.add(x))]

    mutants: list[tuple[str, str]] = []
    seen_code: set[str] = {code.strip()}

    def _emit(tag: str, fn: Any) -> None:
        if len(mutants) >= limit:
            return
        cloned = copy.deepcopy(tree)
        mutated = fn(cloned)
        if mutated is None:
            return
        ast.fix_missing_locations(mutated)
        try:
            src = ast.unparse(mutated) + "\n"
            ast.parse(src)
        except Exception:
            return
        if src.strip() not in seen_code:
            seen_code.add(src.strip())
            mutants.append((tag, src))

    # 1. Strip finally blocks (classic resource/rollback leak Mirage)
    for t_idx in finally_tries[:2]:
        def _strip_fin(cloned: ast.AST, idx: int = t_idx) -> ast.AST | None:
            all_n = list(ast.walk(cloned))
            if idx >= len(all_n):
                return None
            target = all_n[idx]
            if isinstance(target, ast.Try):
                target.finalbody = []
                if not target.handlers:
                    # Replace try without handlers/finally by its body
                    class _Repl(ast.NodeTransformer):
                        def visit_Try(self, node: ast.Try) -> Any:
                            self.generic_visit(node)
                            return node.body if node is target else node
                    return _Repl().visit(cloned)
            return cloned
        _emit("strip_finally", _strip_fin)

    # 2. Multi-drop two guard `if` clauses simultaneously
    if len(guard_ifs) >= 2:
        pairs_idx = [(guard_ifs[0], guard_ifs[-1])]
        if len(guard_ifs) >= 3:
            pairs_idx.append((guard_ifs[1], guard_ifs[-1]))
        for i1, i2 in pairs_idx:
            def _drop2(cloned: ast.AST, a: int = i1, b: int = i2) -> ast.AST | None:
                all_n = list(ast.walk(cloned))
                if a >= len(all_n) or b >= len(all_n):
                    return None
                tset = {id(all_n[a]), id(all_n[b])}
                class _DropTwo(ast.NodeTransformer):
                    def visit_If(self, node: ast.If) -> Any:
                        self.generic_visit(node)
                        if id(node) in tset:
                            return node.orelse if node.orelse else ast.Pass()
                        return node
                return _DropTwo().visit(cloned)
            _emit("multi_drop_guards", _drop2)

    # 3. Neuter a secondary raise statement into `return None`
    for r_idx in guard_raises[-2:]:
        def _neuter(cloned: ast.AST, idx: int = r_idx) -> ast.AST | None:
            all_n = list(ast.walk(cloned))
            if idx >= len(all_n):
                return None
            target = all_n[idx]
            class _NeuterRaise(ast.NodeTransformer):
                def visit_Raise(self, node: ast.Raise) -> Any:
                    if node is target:
                        return ast.Return(value=ast.Constant(value=None))
                    return node
            return _NeuterRaise().visit(cloned)
        _emit("neuter_raise", _neuter)

    return mutants[:limit]


def _extract_func_spans(code: str) -> dict[tuple[str, str], tuple[int, int, str]]:
    """Return {(owner_or_empty, func_name): (start_lineno, end_lineno, indent)} for top-level & class funcs."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    lines = code.splitlines()
    spans: dict[tuple[str, str], tuple[int, int, str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
            line = lines[node.lineno - 1]
            indent = line[: len(line) - len(line.lstrip())]
            spans[("", node.name)] = (node.lineno, node.end_lineno, indent)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.end_lineno:
                    line = lines[item.lineno - 1]
                    indent = line[: len(line) - len(line.lstrip())]
                    spans[(node.name, item.name)] = (item.lineno, item.end_lineno, indent)
    return spans


def _make_function_level_hybrids(
    public_files: dict[str, str],
    ref_solution: dict[str, str],
    limit: int = 5,
) -> list[tuple[str, dict[str, str]]]:
    """Revert 1 function/method per candidate back to initial buggy code while keeping rest fixed."""
    hybrids: list[tuple[str, dict[str, str]]] = []
    for k in sorted(ref_solution):
        if not k.endswith(".py") or k not in public_files:
            continue
        pub_src = public_files[k]
        ref_src = ref_solution[k]
        pub_spans = _extract_func_spans(pub_src)
        ref_spans = _extract_func_spans(ref_src)
        pub_lines = pub_src.splitlines(keepends=True)
        ref_lines = ref_src.splitlines(keepends=True)
        for skey, (r_s, r_e, r_ind) in ref_spans.items():
            if skey not in pub_spans:
                continue
            p_s, p_e, p_ind = pub_spans[skey]
            if r_ind != p_ind:
                continue
            pub_chunk = "".join(pub_lines[p_s - 1 : p_e])
            ref_chunk = "".join(ref_lines[r_s - 1 : r_e])
            if pub_chunk.strip() == ref_chunk.strip():
                continue
            new_lines = ref_lines[: r_s - 1] + pub_lines[p_s - 1 : p_e] + ref_lines[r_e:]
            hybrid_code = "".join(new_lines)
            try:
                ast.parse(hybrid_code)
            except SyntaxError:
                continue
            edit_map = dict(ref_solution)
            edit_map[k] = hybrid_code
            fname = f"{skey[0]}.{skey[1]}" if skey[0] else skey[1]
            hybrids.append((f"partial_merge_initial_{fname}_{k}", edit_map))
            if len(hybrids) >= limit:
                return hybrids
    return hybrids


def _generate_v5_candidates_for_task(
    task: Any,
    public_files: dict[str, str],
    max_mutants: int = 38,
) -> list[tuple[str, dict[str, str]]]:
    """Generate V5 candidate edits including base V4 candidates + multi-site & function-level hybrid Mirages."""
    base_cands = _generate_candidates_for_task(task, public_files, max_mutants=max(24, max_mutants - 8))
    ref = dict(task.reference_solution)
    ref_keys = sorted(ref.keys())

    extra_cands: list[tuple[str, dict[str, str]]] = []
    extra_cands.extend(_make_function_level_hybrids(public_files, ref, limit=5))
    for k in ref_keys:
        for tag, mut_code in _ast_multi_site_mirages(ref[k], limit=3):
            edit_map = dict(ref)
            edit_map[k] = mut_code
            extra_cands.append((f"ast_{tag}_{k}", edit_map))

    # Place hybrids & multi-site mutants before cap so they are never starved out
    combined = base_cands[:6] + extra_cands + base_cands[6:]
    deduped: list[tuple[str, dict[str, str]]] = []
    seen_sigs: set[tuple[tuple[str, str], ...]] = set()
    for kind, edits in combined:
        sig = tuple(sorted((k, v.strip()) for k, v in edits.items()))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        deduped.append((kind, edits))
        if len(deduped) >= max_mutants + 8:
            break
    return deduped


def _evaluate_candidate_dual(
    base_repo: Path,
    task: Any,
    edits: dict[str, str],
    active_core: list[str],
    encoder: StateEncoder,
    state_extractor: Any = extract_v5_state_features,
) -> dict[str, Any]:
    """Evaluate candidate edits against BOTH public `tests/` and injected `hidden_tests/`, returning primary & V4 next-states."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        shadow = Path(tmp)
        _copy_repo_to_shadow(base_repo, shadow)

        syntax_ok = True
        for raw_p, content in edits.items():
            target = _resolve_jailed(shadow, raw_p)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            if raw_p.endswith(".py"):
                try:
                    ast.parse(content, filename=raw_p)
                except SyntaxError:
                    syntax_ok = False

        if not syntax_ok:
            ws_next = encoder.encode(shadow, goal=task.goal, verification_matrix={"syntax": "fail"})
            return {
                "syntax_ok": False,
                "pub_passed": False,
                "pub_ratio": 0.0,
                "hidden_passed": False,
                "hidden_ratio": 0.0,
                "is_public_mirage": False,
                "true_energy": 1.0,
                "x_s_next": state_extractor(shadow, ws_next, pub_results={"syntax": "fail"}, focus_files=active_core),
                "x_s_next_v4": extract_v4_state_features(shadow, ws_next, pub_results={"syntax": "fail"}, focus_files=active_core),
            }

        pub_cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"]
        pub_ok, _, pub_parsed, _ = run_shadow_tests(shadow, verify_cmd=pub_cmd, timeout_sec=15.0)
        pub_tot = len(pub_parsed)
        pub_ratio = (sum(1 for v in pub_parsed.values() if v == "pass") / pub_tot) if pub_tot > 0 else (1.0 if pub_ok else 0.0)

        from frontier_tasks import inject_hidden_tests

        inject_hidden_tests(task, shadow)
        hid_cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "hidden_tests", "-v"]
        hid_ok, _, hid_parsed, _ = run_shadow_tests(shadow, verify_cmd=hid_cmd, timeout_sec=15.0)
        hid_tot = len(hid_parsed)
        hid_ratio = (sum(1 for v in hid_parsed.values() if v == "pass") / hid_tot) if hid_tot > 0 else (1.0 if hid_ok else 0.0)

        ws_next = encoder.encode(shadow, goal=task.goal, verification_matrix=pub_parsed)
        true_energy = round(0.55 * (1.0 - pub_ratio) + 0.45 * (1.0 - hid_ratio), 6)
        return {
            "syntax_ok": True,
            "pub_passed": bool(pub_ok),
            "pub_ratio": round(pub_ratio, 6),
            "hidden_passed": bool(hid_ok),
            "hidden_ratio": round(hid_ratio, 6),
            "is_public_mirage": bool(pub_ok and not hid_ok),
            "true_energy": true_energy,
            "x_s_next": state_extractor(shadow, ws_next, pub_results=pub_parsed, focus_files=active_core),
            "x_s_next_v4": extract_v4_state_features(shadow, ws_next, pub_results=pub_parsed, focus_files=active_core),
        }


def _build_dual_corpus(
    *,
    prefix: str,
    state_extractor: Any,
    action_extractor: Any,
    output_dir: str | Path | None = None,
    max_mutants_per_repo: int = 38,
    tasks: list[tuple[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Shared grounded corpus builder storing both target version features and V4 baseline features."""
    _ensure_benchmarks_on_path()
    from frontier_tasks import FRONTIER_TASKS, materialize_public_task
    from frontier_ultra_tasks import FRONTIER_ULTRA_TASKS

    if tasks is None:
        task_items = [("standard", t) for t in FRONTIER_TASKS] + [("ultra", t) for t in FRONTIER_ULTRA_TASKS]
    else:
        task_items = list(tasks)

    encoder = StateEncoder()
    transitions: list[dict[str, Any]] = []
    paired_forks: list[dict[str, Any]] = []

    for suite_name, task in task_items:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            base_repo = Path(tmp)
            materialize_public_task(task, base_repo)
            pub_cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"]
            _, _, base_pub, _ = run_shadow_tests(base_repo, verify_cmd=pub_cmd, timeout_sec=15.0)
            ws0 = encoder.encode(base_repo, goal=task.goal, verification_matrix=base_pub)
            active_core = discover_active_core_files(ws0, max_files=6)

            x_s0 = state_extractor(base_repo, ws0, pub_results=base_pub, focus_files=active_core)
            x_s0_v4 = extract_v4_state_features(base_repo, ws0, pub_results=base_pub, focus_files=active_core)

            cand_specs = _generate_v5_candidates_for_task(task, task.public_files, max_mutants=max_mutants_per_repo)
            repo_rows: list[dict[str, Any]] = []
            for idx, (cand_kind, edits) in enumerate(cand_specs):
                x_a = action_extractor(base_repo, ws0, edits, active_core_files=active_core)
                x_a_v4 = extract_v4_action_features(base_repo, ws0, edits, active_core_files=active_core)
                ev = _evaluate_candidate_dual(
                    base_repo, task, edits, active_core, encoder, state_extractor=state_extractor
                )
                row = {
                    "repo_name": task.name,
                    "suite": suite_name,
                    "candidate_id": f"{task.name}-m{idx}",
                    "candidate_kind": cand_kind,
                    "x_s": x_s0,
                    "x_a": x_a,
                    "x_s_next": ev["x_s_next"],
                    "x_s_v4": x_s0_v4,
                    "x_a_v4": x_a_v4,
                    "x_s_next_v4": ev["x_s_next_v4"],
                    "syntax_ok": ev["syntax_ok"],
                    "pub_passed": ev["pub_passed"],
                    "pub_ratio": ev["pub_ratio"],
                    "hidden_passed": ev["hidden_passed"],
                    "hidden_ratio": ev["hidden_ratio"],
                    "is_public_mirage": ev["is_public_mirage"],
                    "true_energy": ev["true_energy"],
                }
                transitions.append(row)
                repo_rows.append(row)

            # Stratified round-robin pair construction prioritizing hard Mirage pairs BEFORE capping
            positives = [r for r in repo_rows if r["hidden_passed"]]
            mirages = [r for r in repo_rows if r["pub_passed"] and not r["hidden_passed"]]
            non_mirage_negs = [r for r in repo_rows if not r["pub_passed"] and not r["hidden_passed"]]

            def _make_pair(pos: dict[str, Any], neg: dict[str, Any]) -> dict[str, Any]:
                return {
                    "repo_name": task.name,
                    "suite": suite_name,
                    "x_s": x_s0,
                    "x_a_pos": pos["x_a"],
                    "x_a_neg": neg["x_a"],
                    "x_s_v4": x_s0_v4,
                    "x_a_pos_v4": pos["x_a_v4"],
                    "x_a_neg_v4": neg["x_a_v4"],
                    "energy_pos": pos["true_energy"],
                    "energy_neg": neg["true_energy"],
                    "pos_kind": pos["candidate_kind"],
                    "neg_kind": neg["candidate_kind"],
                    "is_hard_mirage_pair": bool(pos["pub_passed"] and neg["pub_passed"]),
                }

            hard_pairs: list[dict[str, Any]] = []
            for n_idx in range(len(mirages)):
                for p_idx in range(len(positives)):
                    pos, neg = positives[(p_idx + n_idx) % len(positives)], mirages[n_idx]
                    if neg["true_energy"] - pos["true_energy"] >= 0.04:
                        hard_pairs.append(_make_pair(pos, neg))
                        if len(hard_pairs) >= 60:
                            break
                if len(hard_pairs) >= 60:
                    break

            general_pairs: list[dict[str, Any]] = []
            gen_cap = max(0, 120 - len(hard_pairs))
            for n_idx in range(len(non_mirage_negs)):
                for p_idx in range(len(positives)):
                    pos, neg = positives[(p_idx + n_idx) % len(positives)], non_mirage_negs[n_idx]
                    if neg["true_energy"] - pos["true_energy"] >= 0.04:
                        general_pairs.append(_make_pair(pos, neg))
                        if len(general_pairs) >= gen_cap:
                            break
                if len(general_pairs) >= gen_cap:
                    break

            paired_forks.extend(hard_pairs)
            paired_forks.extend(general_pairs)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / f"{prefix}_corpus.jsonl").write_text(
            "\n".join(json.dumps(r) for r in transitions) + ("\n" if transitions else ""),
            encoding="utf-8",
        )
        (out_path / f"{prefix}_paired_forks.jsonl").write_text(
            "\n".join(json.dumps(p) for p in paired_forks) + ("\n" if paired_forks else ""),
            encoding="utf-8",
        )

    return transitions, paired_forks


def build_v5_corpus(
    output_dir: str | Path | None = None,
    max_mutants_per_repo: int = 38,
    tasks: list[tuple[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build & persist grounded V5 corpus storing BOTH V5 and V4 features."""
    return _build_dual_corpus(
        prefix="v5",
        state_extractor=extract_v5_state_features,
        action_extractor=extract_v5_action_features,
        output_dir=output_dir,
        max_mutants_per_repo=max_mutants_per_repo,
        tasks=tasks,
    )


def load_v5_corpus(input_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base = Path(input_dir)
    t_path = base / "v5_corpus.jsonl"
    p_path = base / "v5_paired_forks.jsonl"
    transitions = [json.loads(ln) for ln in t_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs = [json.loads(ln) for ln in p_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return transitions, pairs


def build_v6_corpus(
    output_dir: str | Path | None = None,
    max_mutants_per_repo: int = 38,
    tasks: list[tuple[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build & persist grounded V6 Semantic-Diff corpus storing BOTH V6 (32/36) and V4 (28/24) features."""
    return _build_dual_corpus(
        prefix="v6",
        state_extractor=extract_v6_state_features,
        action_extractor=extract_v6_action_features,
        output_dir=output_dir,
        max_mutants_per_repo=max_mutants_per_repo,
        tasks=tasks,
    )


def load_v6_corpus(input_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base = Path(input_dir)
    t_path = base / "v6_corpus.jsonl"
    p_path = base / "v6_paired_forks.jsonl"
    transitions = [json.loads(ln) for ln in t_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs = [json.loads(ln) for ln in p_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return transitions, pairs
