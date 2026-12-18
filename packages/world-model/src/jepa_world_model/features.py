"""Deterministic numerical state & action feature extraction for Code-JEPA V3/V4.

Zero external dependencies (stdlib only). Produces fixed-length finite float vectors
for paired-fork dataset collection (`paired_forks.jsonl`) and downstream V4 neural
Code-JEPA + SIGReg + Fork-JEPA Critic training.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
from pathlib import Path
from typing import Any

from .encoder import normalize_repo_path
from .models import RepoWorldState

STATE_FEATURE_DIM = 20
ACTION_FEATURE_DIM = 14
V4_STATE_DIM = 28
V4_ACTION_DIM = 24
V5_STRUCT_STATE_DIM = 32
V5_SEM_STATE_DIM = 16
V5_STATE_DIM = 48
V5_STRUCT_ACTION_DIM = 28
V5_SEM_ACTION_DIM = 16
V5_ACTION_DIM = 44
V6_STATE_DIM = 32
V6_ACTION_DIM = 36


def _log_norm(val: float, scale: float = 10.0) -> float:
    return round(math.log1p(max(0.0, float(val))) / math.log1p(max(1.0, float(scale))), 6)


def _ast_stats(code: str) -> tuple[bool, dict[str, int]]:
    counts = {
        "funcs": 0,
        "classes": 0,
        "branches": 0,
        "loops": 0,
        "try_except": 0,
        "raises": 0,
        "returns": 0,
        "loc": len([ln for ln in code.splitlines() if ln.strip()]),
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, counts

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            counts["funcs"] += 1
        elif isinstance(node, ast.ClassDef):
            counts["classes"] += 1
        elif isinstance(node, (ast.If, ast.IfExp)):
            counts["branches"] += 1
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            counts["loops"] += 1
        elif isinstance(node, ast.Try):
            counts["try_except"] += 1
        elif isinstance(node, ast.Raise):
            counts["raises"] += 1
        elif isinstance(node, ast.Return):
            counts["returns"] += 1
    return True, counts


def _is_test_path(path: str) -> bool:
    return path.startswith(("tests/", "test_")) or "/test_" in path or path.endswith(("_test.py", ".test.ts", ".spec.ts"))


def extract_state_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    pub_results: dict[str, str] | None = None,
    cf_results: dict[str, str] | None = None,
    focus_files: list[str] | None = None,
) -> list[float]:
    """Return a fixed STATE_FEATURE_DIM-length numerical state representation."""
    root = Path(repo_root).resolve()
    total_files = len(world_state.repo_map)
    total_symbols = sum(len(syms) for syms in world_state.repo_map.values())
    total_edges = sum(len(v) for v in world_state.dependency_graph.values())
    edge_density = total_edges / max(1, total_files * max(1, total_files - 1))

    fan_ins = [len(v) for v in world_state.dependents_graph.values()]
    max_fan_in = max(fan_ins) if fan_ins else 0
    mean_fan_in = (sum(fan_ins) / len(fan_ins)) if fan_ins else 0.0

    inspected_ratio = len(world_state.inspected_files) / max(1, total_files)
    test_files = sum(1 for p in world_state.repo_map if _is_test_path(p))
    test_file_ratio = test_files / max(1, total_files)

    pub_map = pub_results if pub_results is not None else world_state.verification_matrix
    pub_total = len(pub_map)
    pub_pass = sum(1 for v in pub_map.values() if v == "pass")
    pub_fail = sum(1 for v in pub_map.values() if v != "pass")
    pub_pass_ratio = (pub_pass / pub_total) if pub_total > 0 else 0.5

    cf_map = cf_results or {}
    cf_total = len(cf_map)
    cf_pass = sum(1 for v in cf_map.values() if v == "pass")
    cf_fail = sum(1 for v in cf_map.values() if v != "pass")
    cf_pass_ratio = (cf_pass / cf_total) if cf_total > 0 else 0.5

    # Aggregate AST complexity over focus files (or all non-test Python files)
    if focus_files:
        candidates = [normalize_repo_path(p, root) for p in focus_files]
    else:
        candidates = [
            p for p in world_state.repo_map if p.endswith(".py") and not _is_test_path(p)
        ][:12]

    agg = {
        "funcs": 0,
        "classes": 0,
        "branches": 0,
        "loops": 0,
        "try_except": 0,
        "raises": 0,
        "returns": 0,
        "loc": 0,
    }
    for rel in candidates:
        fpath = root / rel
        if fpath.is_file() and rel.endswith(".py"):
            _, st = _ast_stats(fpath.read_text(encoding="utf-8", errors="replace"))
            for k in agg:
                agg[k] += st[k]

    vec = [
        _log_norm(total_files, 50.0),
        _log_norm(total_symbols, 200.0),
        _log_norm(total_edges, 100.0),
        round(min(1.0, edge_density * 10.0), 6),
        _log_norm(max_fan_in, 15.0),
        _log_norm(mean_fan_in, 10.0),
        round(min(1.0, inspected_ratio), 6),
        round(min(1.0, test_file_ratio), 6),
        round(pub_pass_ratio, 6),
        _log_norm(pub_fail, 10.0),
        round(cf_pass_ratio, 6),
        _log_norm(cf_fail, 10.0),
        _log_norm(agg["funcs"], 40.0),
        _log_norm(agg["classes"], 15.0),
        _log_norm(agg["branches"], 60.0),
        _log_norm(agg["loops"], 25.0),
        _log_norm(agg["try_except"], 15.0),
        _log_norm(agg["raises"], 20.0),
        _log_norm(agg["returns"], 60.0),
        _log_norm(agg["loc"], 500.0),
    ]
    assert len(vec) == STATE_FEATURE_DIM
    return vec


def extract_action_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    file_edits: dict[str, str],
) -> list[float]:
    """Return a fixed ACTION_FEATURE_DIM-length numerical delta representation for candidate edits."""
    root = Path(repo_root).resolve()
    n_edits = len(file_edits)
    fan_ins: list[int] = []
    total_new_loc = 0
    added_lines = 0
    removed_lines = 0
    all_syntax_ok = True

    deltas = {
        "funcs": 0,
        "classes": 0,
        "branches": 0,
        "loops": 0,
        "try_except": 0,
        "raises": 0,
        "returns": 0,
    }

    for raw_path, new_code in file_edits.items():
        rel = normalize_repo_path(raw_path, root)
        fan_ins.append(len(world_state.dependents_graph.get(rel, [])))

        old_path = root / rel
        old_code = old_path.read_text(encoding="utf-8", errors="replace") if old_path.is_file() else ""
        old_lines = old_code.splitlines()
        new_lines = new_code.splitlines()
        total_new_loc += len([ln for ln in new_lines if ln.strip()])

        old_set = set(old_lines)
        new_set = set(new_lines)
        added_lines += len(new_set - old_set)
        removed_lines += len(old_set - new_set)

        if rel.endswith(".py"):
            _, old_st = _ast_stats(old_code) if old_code else (True, {k: 0 for k in deltas})
            ok, new_st = _ast_stats(new_code)
            if not ok:
                all_syntax_ok = False
            for k in deltas:
                deltas[k] += new_st.get(k, 0) - old_st.get(k, 0)

    max_fi = max(fan_ins) if fan_ins else 0
    mean_fi = (sum(fan_ins) / len(fan_ins)) if fan_ins else 0.0

    def _signed_norm(v: int, scale: float = 15.0) -> float:
        return round(math.tanh(float(v) / scale), 6)

    vec = [
        _log_norm(n_edits, 8.0),
        _log_norm(max_fi, 15.0),
        _log_norm(mean_fi, 10.0),
        _log_norm(total_new_loc, 400.0),
        _log_norm(added_lines, 150.0),
        _log_norm(removed_lines, 150.0),
        1.0 if all_syntax_ok else 0.0,
        _signed_norm(deltas["funcs"], 10.0),
        _signed_norm(deltas["classes"], 5.0),
        _signed_norm(deltas["branches"], 20.0),
        _signed_norm(deltas["loops"], 10.0),
        _signed_norm(deltas["try_except"], 8.0),
        _signed_norm(deltas["raises"], 10.0),
        _signed_norm(deltas["returns"], 20.0),
    ]
    assert len(vec) == ACTION_FEATURE_DIM
    return vec


_COLLECTION_NAMES = {"set", "dict", "deque", "OrderedDict", "defaultdict", "copy", "pop", "setdefault"}


def _rich_ast_profile(code: str) -> tuple[bool, dict[str, int]]:
    """Extract deep static contract/invariant AST counts from Python source."""
    counts: dict[str, int] = {
        "funcs": 0,
        "classes": 0,
        "branches": 0,
        "loops": 0,
        "try_blocks": 0,
        "except_handlers": 0,
        "finally_blocks": 0,
        "raises": 0,
        "distinct_raise_names": 0,
        "none_checks": 0,
        "type_checks": 0,
        "guard_returns": 0,
        "collection_ops": 0,
        "loc": len([ln for ln in code.splitlines() if ln.strip()]),
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, counts

    raise_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            counts["funcs"] += 1
        elif isinstance(node, ast.ClassDef):
            counts["classes"] += 1
        elif isinstance(node, (ast.If, ast.IfExp)):
            counts["branches"] += 1
            if isinstance(node, ast.If):
                if any(isinstance(sub, (ast.Return, ast.Raise)) for sub in node.body):
                    counts["guard_returns"] += 1
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            counts["loops"] += 1
        elif isinstance(node, ast.Try):
            counts["try_blocks"] += 1
            counts["except_handlers"] += len(node.handlers)
            if node.finalbody:
                counts["finally_blocks"] += 1
        elif isinstance(node, ast.Raise):
            counts["raises"] += 1
            if isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                raise_names.add(node.exc.func.id)
            elif isinstance(node.exc, ast.Name):
                raise_names.add(node.exc.id)
        elif isinstance(node, ast.Compare):
            is_none_cmp = any(
                isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops
            ) and any(
                isinstance(c, ast.Constant) and c.value is None for c in [node.left, *node.comparators]
            )
            if is_none_cmp:
                counts["none_checks"] += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("isinstance", "type"):
                counts["type_checks"] += 1
            elif isinstance(node.func, ast.Name) and node.func.id in _COLLECTION_NAMES:
                counts["collection_ops"] += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _COLLECTION_NAMES:
                counts["collection_ops"] += 1
    counts["distinct_raise_names"] = len(raise_names)
    return True, counts


def _extract_symbol_sigs(code: str) -> tuple[bool, dict[tuple[str, str], tuple[int, int]]]:
    """Map (owner_or_module, name) -> (min_pos_args, max_pos_args_or_inf) for compatibility checks."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, {}

    sigs: dict[tuple[str, str], tuple[int, int]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            total_pos = len(node.args.posonlyargs) + len(node.args.args)
            min_pos = max(0, total_pos - len(node.args.defaults))
            max_pos = 999 if node.args.vararg is not None else total_pos
            sigs[("", node.name)] = (min_pos, max_pos)
        elif isinstance(node, ast.ClassDef):
            sigs[("", node.name)] = (0, 999)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    total_pos = len(item.args.posonlyargs) + len(item.args.args)
                    min_pos = max(0, total_pos - len(item.args.defaults))
                    max_pos = 999 if item.args.vararg is not None else total_pos
                    sigs[(node.name, item.name)] = (min_pos, max_pos)
    return True, sigs


def extract_v4_state_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    pub_results: dict[str, str] | None = None,
    focus_files: list[str] | None = None,
) -> list[float]:
    """Return a fixed V4_STATE_DIM-length pre-execution numerical state vector."""
    root = Path(repo_root).resolve()
    total_files = len(world_state.repo_map)
    total_symbols = sum(len(syms) for syms in world_state.repo_map.values())
    total_edges = sum(len(v) for v in world_state.dependency_graph.values())
    edge_density = total_edges / max(1, total_files * max(1, total_files - 1))

    fan_ins = [len(v) for v in world_state.dependents_graph.values()]
    max_fan_in = max(fan_ins) if fan_ins else 0
    mean_fan_in = (sum(fan_ins) / len(fan_ins)) if fan_ins else 0.0

    test_files = sum(1 for p in world_state.repo_map if _is_test_path(p))
    test_file_ratio = test_files / max(1, total_files)

    pub_map = pub_results if pub_results is not None else world_state.verification_matrix
    pub_total = len(pub_map)
    pub_pass = sum(1 for v in pub_map.values() if v == "pass")
    pub_fail = sum(1 for v in pub_map.values() if v != "pass")
    pub_pass_ratio = (pub_pass / pub_total) if pub_total > 0 else 0.5

    if focus_files:
        candidates = [normalize_repo_path(p, root) for p in focus_files if not _is_test_path(p)]
    else:
        candidates = [
            p for p in world_state.repo_map if p.endswith(".py") and not _is_test_path(p) and not p.endswith("__init__.py")
        ][:12]

    agg = {
        "funcs": 0,
        "classes": 0,
        "branches": 0,
        "loops": 0,
        "try_blocks": 0,
        "except_handlers": 0,
        "finally_blocks": 0,
        "raises": 0,
        "distinct_raise_names": 0,
        "none_checks": 0,
        "type_checks": 0,
        "guard_returns": 0,
        "collection_ops": 0,
        "loc": 0,
    }
    doc_lines = 0
    syntax_ok_count = 0
    for rel in candidates:
        fpath = root / rel
        if fpath.is_file() and rel.endswith(".py"):
            code = fpath.read_text(encoding="utf-8", errors="replace")
            ok, st = _rich_ast_profile(code)
            if ok:
                syntax_ok_count += 1
            for k in agg:
                agg[k] += st[k]
            doc_lines += code.count('"""') + code.count("'''")

    guard_density = (agg["branches"] + agg["raises"] + agg["none_checks"] + agg["try_blocks"]) / max(1, agg["loc"])
    doc_density = doc_lines / max(1, len(candidates) * 4)

    vec = [
        _log_norm(total_files, 50.0),
        _log_norm(total_symbols, 200.0),
        _log_norm(total_edges, 100.0),
        round(min(1.0, edge_density * 10.0), 6),
        _log_norm(max_fan_in, 15.0),
        _log_norm(mean_fan_in, 10.0),
        round(min(1.0, test_file_ratio), 6),
        round(pub_pass_ratio, 6),
        _log_norm(pub_fail, 10.0),
        _log_norm(len(candidates), 12.0),
        round(syntax_ok_count / max(1, len(candidates)), 6),
        round(min(1.0, guard_density * 3.0), 6),
        round(min(1.0, doc_density), 6),
        _log_norm(agg["funcs"], 45.0),
        _log_norm(agg["classes"], 15.0),
        _log_norm(agg["branches"], 70.0),
        _log_norm(agg["loops"], 30.0),
        _log_norm(agg["try_blocks"], 15.0),
        _log_norm(agg["except_handlers"], 15.0),
        _log_norm(agg["finally_blocks"], 10.0),
        _log_norm(agg["raises"], 25.0),
        _log_norm(agg["distinct_raise_names"], 12.0),
        _log_norm(agg["none_checks"], 25.0),
        _log_norm(agg["type_checks"], 20.0),
        _log_norm(agg["guard_returns"], 30.0),
        _log_norm(agg["collection_ops"], 25.0),
        _log_norm(agg["loc"], 600.0),
        round(min(1.0, agg["raises"] / max(1, agg["funcs"])), 6),
    ]
    assert len(vec) == V4_STATE_DIM
    return vec


def extract_v4_action_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    file_edits: dict[str, str],
    active_core_files: list[str] | None = None,
) -> list[float]:
    """Return a fixed V4_ACTION_DIM-length strictly pre-execution static delta vector."""
    root = Path(repo_root).resolve()
    n_edits = len(file_edits)
    core_set = set(active_core_files or [])
    fan_ins: list[int] = []
    total_new_loc = 0
    added_lines = 0
    removed_lines = 0
    all_syntax_ok = True

    sig_kept = 0
    sig_total = 0
    caller_syms_kept = 0
    caller_syms_total = 0

    delta_keys = (
        "funcs",
        "classes",
        "branches",
        "loops",
        "try_blocks",
        "except_handlers",
        "finally_blocks",
        "raises",
        "distinct_raise_names",
        "none_checks",
        "type_checks",
        "guard_returns",
        "collection_ops",
    )
    deltas: dict[str, int] = {k: 0 for k in delta_keys}

    for raw_path, new_code in file_edits.items():
        rel = normalize_repo_path(raw_path, root)
        fan_ins.append(len(world_state.dependents_graph.get(rel, [])))

        old_path = root / rel
        old_code = old_path.read_text(encoding="utf-8", errors="replace") if old_path.is_file() else ""
        old_lines = old_code.splitlines()
        new_lines = new_code.splitlines()
        total_new_loc += len([ln for ln in new_lines if ln.strip()])

        old_set = set(old_lines)
        new_set = set(new_lines)
        added_lines += len(new_set - old_set)
        removed_lines += len(old_set - new_set)

        if rel.endswith(".py"):
            _, old_st = _rich_ast_profile(old_code) if old_code else (True, {k: 0 for k in delta_keys})
            ok, new_st = _rich_ast_profile(new_code)
            if not ok:
                all_syntax_ok = False
            for k in delta_keys:
                deltas[k] += new_st.get(k, 0) - old_st.get(k, 0)

            old_ok, old_sigs = _extract_symbol_sigs(old_code) if old_code else (True, {})
            new_ok, new_sigs = _extract_symbol_sigs(new_code)
            if old_ok and old_sigs:
                for skey, (min_a, max_a) in old_sigs.items():
                    if skey[1].startswith("_"):
                        continue
                    sig_total += 1
                    if new_ok and skey in new_sigs:
                        n_min, n_max = new_sigs[skey]
                        if n_min <= min_a and n_max >= min_a:
                            sig_kept += 1

            # Check caller-imported symbols from rel
            mod_name = rel[:-3].replace("/", ".")
            for caller_rel in world_state.dependents_graph.get(rel, []):
                cpath = root / caller_rel
                if not cpath.is_file() or not caller_rel.endswith(".py"):
                    continue
                try:
                    ctree = ast.parse(cpath.read_text(encoding="utf-8", errors="replace"))
                except SyntaxError:
                    continue
                for cnode in ast.walk(ctree):
                    if isinstance(cnode, ast.ImportFrom) and cnode.module == mod_name:
                        for alias in cnode.names:
                            if alias.name == "*":
                                continue
                            caller_syms_total += 1
                            if new_ok and ("", alias.name) in new_sigs:
                                caller_syms_kept += 1

    max_fi = max(fan_ins) if fan_ins else 0
    mean_fi = (sum(fan_ins) / len(fan_ins)) if fan_ins else 0.0
    core_cov = (
        len([p for p in file_edits if normalize_repo_path(p, root) in core_set]) / max(1, len(core_set))
        if core_set
        else min(1.0, n_edits / 3.0)
    )
    sig_pres_ratio = (sig_kept / sig_total) if sig_total > 0 else 1.0
    caller_pres_ratio = (caller_syms_kept / caller_syms_total) if caller_syms_total > 0 else 1.0
    guard_shrink_flag = (
        1.0
        if (deltas["branches"] < 0 or deltas["raises"] < 0 or deltas["try_blocks"] < 0 or deltas["finally_blocks"] < 0 or deltas["none_checks"] < 0)
        else 0.0
    )

    def _signed_norm(v: int, scale: float = 12.0) -> float:
        return round(math.tanh(float(v) / scale), 6)

    vec = [
        _log_norm(n_edits, 8.0),
        round(min(1.0, core_cov), 6),
        _log_norm(max_fi, 15.0),
        _log_norm(mean_fi, 10.0),
        _log_norm(total_new_loc, 400.0),
        _log_norm(added_lines, 150.0),
        _log_norm(removed_lines, 150.0),
        1.0 if all_syntax_ok else 0.0,
        round(sig_pres_ratio, 6),
        round(caller_pres_ratio, 6),
        guard_shrink_flag,
        _signed_norm(deltas["funcs"], 8.0),
        _signed_norm(deltas["classes"], 4.0),
        _signed_norm(deltas["branches"], 16.0),
        _signed_norm(deltas["loops"], 8.0),
        _signed_norm(deltas["try_blocks"], 6.0),
        _signed_norm(deltas["except_handlers"], 6.0),
        _signed_norm(deltas["finally_blocks"], 4.0),
        _signed_norm(deltas["raises"], 8.0),
        _signed_norm(deltas["distinct_raise_names"], 6.0),
        _signed_norm(deltas["none_checks"], 8.0),
        _signed_norm(deltas["type_checks"], 8.0),
        _signed_norm(deltas["guard_returns"], 10.0),
        _signed_norm(deltas["collection_ops"], 8.0),
    ]
    assert len(vec) == V4_ACTION_DIM
    return vec


_IDIOM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"raise", "except", "error", "invalid", "fail", "conflict"}),
    frozenset({"finally", "with", "close", "cleanup", "release", "rollback", "revert"}),
    frozenset({"visited", "seen", "cycle", "topo", "stack", "queue", "depth"}),
    frozenset({"copy", "deepcopy", "snapshot", "clone", "freeze", "backup"}),
    frozenset({"none", "empty", "len", "bound", "min", "max", "clamp", "zero"}),
    frozenset({"version", "clock", "lamport", "ts", "timestamp", "order", "sort", "rank", "priority", "tie"}),
    frozenset({"crc", "checksum", "corrupt", "decode", "encode", "magic", "header", "truncate", "eof"}),
    frozenset({"state", "status", "transition", "env", "scope", "frame", "tombstone", "expire", "ttl", "dirty", "stale", "cache"}),
)

_IDIOM_LOOKUP: dict[str, int] = {
    stem: idx for idx, group in enumerate(_IDIOM_GROUPS) for stem in group
}

_COPY_SNAPSHOT_CALLS = frozenset({"copy", "deepcopy", "dict", "list", "tuple", "frozenset", "set"})
_NESTING_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _extract_repo_exception_classes(root: Path, world_state: RepoWorldState) -> set[str]:
    """Scan non-test `.py` files in `world_state.repo_map` for custom exception class names."""
    exc_classes: set[str] = set()
    for rel in sorted(world_state.repo_map):
        if not rel.endswith(".py") or _is_test_path(rel):
            continue
        fpath = root / rel
        if not fpath.is_file():
            continue
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            is_exc = node.name.endswith(("Error", "Exception"))
            if not is_exc:
                for base in node.bases:
                    bname = ""
                    if isinstance(base, ast.Name):
                        bname = base.id
                    elif isinstance(base, ast.Attribute):
                        bname = base.attr
                    if bname.endswith(("Error", "Exception")):
                        is_exc = True
                        break
            if is_exc:
                exc_classes.add(node.name)
    return exc_classes


def _max_ctrl_nesting(node: ast.AST, depth: int = 0) -> int:
    next_depth = depth + 1 if isinstance(node, _NESTING_NODES) else depth
    best = next_depth
    for child in ast.iter_child_nodes(node):
        best = max(best, _max_ctrl_nesting(child, next_depth))
    return best


def _v5_ast_bundle(
    code: str,
    repo_exc_classes: set[str],
) -> tuple[bool, dict[str, float], list[float], list[float]]:
    """Extract extended CFG/contract stats, 8-dim idiom densities, and 8-dim signed AST-edge bigram hash."""
    zero_counts: dict[str, float] = {
        "funcs": 0.0,
        "branches": 0.0,
        "loops": 0.0,
        "try_blocks": 0.0,
        "except_handlers": 0.0,
        "finally_blocks": 0.0,
        "raises": 0.0,
        "none_checks": 0.0,
        "cyclomatic": 0.0,
        "max_nesting": 0.0,
        "bool_ops": 0.0,
        "unary_nots": 0.0,
        "cmp_ops": 0.0,
        "asserts": 0.0,
        "state_mutations": 0.0,
        "copy_snapshot_ops": 0.0,
        "repo_exc_hits": 0.0,
        "helper_funcs": 0.0,
        "loc": float(len([ln for ln in code.splitlines() if ln.strip()])),
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, zero_counts, [0.0] * 8, [0.0] * 8

    ok_rich, rich = _rich_ast_profile(code)
    if not ok_rich:
        return False, zero_counts, [0.0] * 8, [0.0] * 8

    bool_ops = 0
    unary_nots = 0
    cmp_ops = 0
    asserts = 0
    state_mutations = 0
    copy_snapshot_ops = 0
    helper_funcs = 0
    exc_hits: set[str] = set()
    edge_bins = [0.0] * 8

    def _hash_edge(tag: str) -> None:
        digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=4).digest()
        h = int.from_bytes(digest, "little")
        bucket = h & 7
        sign = 1.0 if ((h >> 3) & 1) == 0 else -1.0
        edge_bins[bucket] += sign

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("_"):
            helper_funcs += 1
        elif isinstance(node, ast.BoolOp):
            bool_ops += 1
            _hash_edge(f"BoolOp->{type(node.op).__name__}")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            unary_nots += 1
            _hash_edge("UnaryOp->Not")
        elif isinstance(node, ast.Compare):
            cmp_ops += 1
            for op in node.ops:
                _hash_edge(f"Compare->{type(op).__name__}")
        elif isinstance(node, ast.Assert):
            asserts += 1
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
            state_mutations += 1
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            state_mutations += 1
        elif isinstance(node, ast.Try) and node.finalbody:
            _hash_edge("Try->Final")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _COPY_SNAPSHOT_CALLS:
                    copy_snapshot_ops += 1
                if node.func.id in repo_exc_classes:
                    exc_hits.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in _COPY_SNAPSHOT_CALLS:
                    copy_snapshot_ops += 1
                if node.func.attr in repo_exc_classes:
                    exc_hits.add(node.func.attr)
        elif isinstance(node, ast.Name) and node.id in repo_exc_classes:
            exc_hits.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in repo_exc_classes:
            exc_hits.add(node.attr)

        pname = type(node).__name__
        for child in ast.iter_child_nodes(node):
            _hash_edge(f"{pname}->{type(child).__name__}")

    edge_norm = math.sqrt(sum(v * v for v in edge_bins))
    if edge_norm > 1e-8:
        edge_vec = [round(v / edge_norm, 6) for v in edge_bins]
    else:
        edge_vec = [0.0] * 8

    loc = max(1.0, float(rich["loc"]))
    split_code = _CAMEL_RE.sub(r"\1_\2", code).lower()
    idiom_counts = [0] * 8
    for tok in _TOKEN_RE.findall(split_code):
        idx = _IDIOM_LOOKUP.get(tok)
        if idx is not None:
            idiom_counts[idx] += 1
    idiom_densities = [round(min(1.0, c / loc), 6) for c in idiom_counts]

    cyclomatic = 1 + rich["branches"] + rich["loops"] + rich["except_handlers"] + bool_ops
    max_nesting = _max_ctrl_nesting(tree, 0)

    counts: dict[str, float] = {
        "funcs": float(rich["funcs"]),
        "branches": float(rich["branches"]),
        "loops": float(rich["loops"]),
        "try_blocks": float(rich["try_blocks"]),
        "except_handlers": float(rich["except_handlers"]),
        "finally_blocks": float(rich["finally_blocks"]),
        "raises": float(rich["raises"]),
        "none_checks": float(rich["none_checks"]),
        "cyclomatic": float(cyclomatic),
        "max_nesting": float(max_nesting),
        "bool_ops": float(bool_ops),
        "unary_nots": float(unary_nots),
        "cmp_ops": float(cmp_ops),
        "asserts": float(asserts),
        "state_mutations": float(state_mutations),
        "copy_snapshot_ops": float(copy_snapshot_ops),
        "repo_exc_hits": float(len(exc_hits)),
        "helper_funcs": float(helper_funcs),
        "loc": float(rich["loc"]),
        "_exc_hits_set": float(len(exc_hits)),
    }
    return True, counts, idiom_densities, edge_vec


def extract_v5_state_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    pub_results: dict[str, str] | None = None,
    focus_files: list[str] | None = None,
) -> list[float]:
    """Return a fixed V5_STATE_DIM-length Dual-Channel (Graph+Semantic) pre-execution state vector."""
    root = Path(repo_root).resolve()
    v4_base = extract_v4_state_features(root, world_state, pub_results=pub_results, focus_files=focus_files)
    repo_exc_classes = _extract_repo_exception_classes(root, world_state)

    if focus_files:
        candidates = [normalize_repo_path(p, root) for p in focus_files if not _is_test_path(p)]
    else:
        candidates = [
            p for p in world_state.repo_map if p.endswith(".py") and not _is_test_path(p) and not p.endswith("__init__.py")
        ][:12]

    agg_cyc = 0.0
    max_nest = 0.0
    agg_copy_fin_bool = 0.0
    agg_loc = 0.0
    agg_exc_hits = 0.0
    agg_idioms = [0.0] * 8
    agg_edges = [0.0] * 8
    n_py = 0

    for rel in candidates:
        fpath = root / rel
        if fpath.is_file() and rel.endswith(".py"):
            code = fpath.read_text(encoding="utf-8", errors="replace")
            ok, st, idioms, edges = _v5_ast_bundle(code, repo_exc_classes)
            if ok:
                n_py += 1
                agg_cyc += st["cyclomatic"]
                max_nest = max(max_nest, st["max_nesting"])
                agg_copy_fin_bool += st["copy_snapshot_ops"] + st["finally_blocks"] + st["bool_ops"]
                agg_loc += st["loc"]
                agg_exc_hits += st["repo_exc_hits"]
                for i in range(8):
                    agg_idioms[i] += idioms[i] * max(1.0, st["loc"])
                    agg_edges[i] += edges[i]

    denom_loc = max(1.0, agg_loc)
    idiom_vec = [round(min(1.0, agg_idioms[i] / denom_loc), 6) for i in range(8)]
    edge_norm = math.sqrt(sum(v * v for v in agg_edges))
    edge_vec = [round(v / edge_norm, 6) for v in agg_edges] if edge_norm > 1e-8 else [0.0] * 8

    repo_exc_cov = min(1.0, agg_exc_hits / max(1.0, float(len(repo_exc_classes)) * max(1, n_py)))
    extra_struct = [
        round(repo_exc_cov, 6),
        _log_norm(agg_cyc, 120.0),
        _log_norm(max_nest, 8.0),
        round(min(1.0, (agg_copy_fin_bool / denom_loc) * 4.0), 6),
    ]
    vec = v4_base + extra_struct + idiom_vec + edge_vec
    assert len(vec) == V5_STATE_DIM
    assert all(math.isfinite(v) for v in vec)
    return vec


def extract_v5_action_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    file_edits: dict[str, str],
    active_core_files: list[str] | None = None,
) -> list[float]:
    """Return a fixed V5_ACTION_DIM-length Dual-Channel strictly pre-execution action delta vector."""
    root = Path(repo_root).resolve()
    v4_base = extract_v4_action_features(root, world_state, file_edits, active_core_files=active_core_files)
    repo_exc_classes = _extract_repo_exception_classes(root, world_state)

    old_exc_hits = 0.0
    new_exc_hits = 0.0
    old_guards = 0.0
    new_guards = 0.0
    old_loc = 0.0
    new_loc = 0.0
    old_cyc = 0.0
    new_cyc = 0.0
    old_bnca = 0.0
    new_bnca = 0.0
    old_idioms_weighted = [0.0] * 8
    new_idioms_weighted = [0.0] * 8
    old_edge_sum = [0.0] * 8
    new_edge_sum = [0.0] * 8

    for raw_path, new_code in file_edits.items():
        rel = normalize_repo_path(raw_path, root)
        if not rel.endswith(".py"):
            continue
        old_path = root / rel
        old_code = old_path.read_text(encoding="utf-8", errors="replace") if old_path.is_file() else ""

        if old_code:
            ok_o, st_o, id_o, ed_o = _v5_ast_bundle(old_code, repo_exc_classes)
        else:
            ok_o, st_o, id_o, ed_o = (
                True,
                {
                    "branches": 0.0,
                    "raises": 0.0,
                    "none_checks": 0.0,
                    "try_blocks": 0.0,
                    "finally_blocks": 0.0,
                    "loc": 0.0,
                    "cyclomatic": 0.0,
                    "bool_ops": 0.0,
                    "unary_nots": 0.0,
                    "copy_snapshot_ops": 0.0,
                    "asserts": 0.0,
                    "repo_exc_hits": 0.0,
                },
                [0.0] * 8,
                [0.0] * 8,
            )
        ok_n, st_n, id_n, ed_n = _v5_ast_bundle(new_code, repo_exc_classes)

        if ok_o:
            o_loc_f = max(1.0, st_o["loc"])
            old_exc_hits += st_o["repo_exc_hits"]
            old_guards += st_o["branches"] + st_o["raises"] + st_o["none_checks"] + st_o["try_blocks"] + st_o["finally_blocks"]
            old_loc += st_o["loc"]
            old_cyc += st_o["cyclomatic"]
            old_bnca += st_o["bool_ops"] + st_o["unary_nots"] + st_o["copy_snapshot_ops"] + st_o["asserts"]
            for i in range(8):
                old_idioms_weighted[i] += id_o[i] * o_loc_f
                old_edge_sum[i] += ed_o[i]

        if ok_n:
            n_loc_f = max(1.0, st_n["loc"])
            new_exc_hits += st_n["repo_exc_hits"]
            new_guards += st_n["branches"] + st_n["raises"] + st_n["none_checks"] + st_n["try_blocks"] + st_n["finally_blocks"]
            new_loc += st_n["loc"]
            new_cyc += st_n["cyclomatic"]
            new_bnca += st_n["bool_ops"] + st_n["unary_nots"] + st_n["copy_snapshot_ops"] + st_n["asserts"]
            for i in range(8):
                new_idioms_weighted[i] += id_n[i] * n_loc_f
                new_edge_sum[i] += ed_n[i]

    old_guard_density = old_guards / max(1.0, old_loc)
    new_guard_density = new_guards / max(1.0, new_loc)

    extra_struct = [
        round(math.tanh((new_exc_hits - old_exc_hits) / max(1.0, float(len(repo_exc_classes)) * 0.5)), 6),
        round(math.tanh((new_guard_density - old_guard_density) * 6.0), 6),
        round(math.tanh((new_cyc - old_cyc) / max(4.0, old_cyc)), 6),
        round(math.tanh((new_bnca - old_bnca) / 8.0), 6),
    ]

    o_denom = max(1.0, old_loc)
    n_denom = max(1.0, new_loc)
    idiom_delta = [
        round(math.tanh(((new_idioms_weighted[i] / n_denom) - (old_idioms_weighted[i] / o_denom)) * 8.0), 6)
        for i in range(8)
    ]

    raw_edge_delta = [new_edge_sum[i] - old_edge_sum[i] for i in range(8)]
    ed_norm = math.sqrt(sum(v * v for v in raw_edge_delta))
    edge_delta = [round(v / ed_norm, 6) for v in raw_edge_delta] if ed_norm > 1e-8 else [0.0] * 8

    vec = v4_base + extra_struct + idiom_delta + edge_delta
    assert len(vec) == V5_ACTION_DIM
    assert all(math.isfinite(v) for v in vec)
    return vec


def extract_v5_struct_state_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    pub_results: dict[str, str] | None = None,
    focus_files: list[str] | None = None,
) -> list[float]:
    """Return domain-invariant V5_STRUCT_STATE_DIM (32) structural/CFG state vector."""
    vec = extract_v5_state_features(
        repo_root, world_state, pub_results=pub_results, focus_files=focus_files
    )[:V5_STRUCT_STATE_DIM]
    assert len(vec) == V5_STRUCT_STATE_DIM
    return vec


def extract_v5_struct_action_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    file_edits: dict[str, str],
    active_core_files: list[str] | None = None,
) -> list[float]:
    """Return domain-invariant V5_STRUCT_ACTION_DIM (28) strictly pre-execution structural action vector."""
    vec = extract_v5_action_features(
        repo_root, world_state, file_edits, active_core_files=active_core_files
    )[:V5_STRUCT_ACTION_DIM]
    assert len(vec) == V5_STRUCT_ACTION_DIM
    return vec


_CLEANUP_METHODS = frozenset({"clear", "discard", "remove", "pop"})
_DEFENSIVE_COPY_CALLS = frozenset({"copy", "deepcopy", "list", "tuple", "set", "dict", "frozenset"})


def _v6_semantic_ast_profile(
    code: str,
) -> tuple[bool, dict[str, float], dict[tuple[str, str], str]]:
    """Extract domain-general operator-polarity, guard-complexity, and state-cleanup AST metrics + per-func dumps."""
    zero: dict[str, float] = {
        "strict_cmp": 0.0,
        "inclusive_cmp": 0.0,
        "eq_cmp": 0.0,
        "neq_cmp": 0.0,
        "and_ops": 0.0,
        "or_ops": 0.0,
        "unary_nots": 0.0,
        "membership_ops": 0.0,
        "if_count": 0.0,
        "if_test_nodes": 0.0,
        "cleanup_ops": 0.0,
        "defensive_copies": 0.0,
        "try_blocks": 0.0,
        "finally_blocks": 0.0,
        "raises": 0.0,
        "branches": 0.0,
        "none_checks": 0.0,
        "loc": float(len([ln for ln in code.splitlines() if ln.strip()])),
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, zero, {}

    ok_rich, rich = _rich_ast_profile(code)
    if not ok_rich:
        return False, zero, {}

    strict_cmp = 0
    inclusive_cmp = 0
    eq_cmp = 0
    neq_cmp = 0
    and_ops = 0
    or_ops = 0
    unary_nots = 0
    membership_ops = 0
    if_count = 0
    if_test_nodes = 0
    cleanup_ops = 0
    defensive_copies = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for op in node.ops:
                if isinstance(op, (ast.Lt, ast.Gt)):
                    strict_cmp += 1
                elif isinstance(op, (ast.LtE, ast.GtE)):
                    inclusive_cmp += 1
                elif isinstance(op, (ast.Eq, ast.Is)):
                    eq_cmp += 1
                elif isinstance(op, (ast.NotEq, ast.IsNot)):
                    neq_cmp += 1
                elif isinstance(op, (ast.In, ast.NotIn)):
                    membership_ops += 1
        elif isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                and_ops += 1
            elif isinstance(node.op, ast.Or):
                or_ops += 1
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            unary_nots += 1
        elif isinstance(node, ast.If):
            if_count += 1
            if_test_nodes += sum(1 for _ in ast.walk(node.test))

    func_ast_dumps: dict[tuple[str, str], str] = {}

    def _scan_func_hygiene(fn_node: ast.AST) -> None:
        nonlocal cleanup_ops, defensive_copies
        has_mutation = any(
            isinstance(n, (ast.Assign, ast.AugAssign, ast.Delete))
            or (isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)))
            for n in ast.walk(fn_node)
        )
        in_loop_ids: set[int] = set()
        for n in ast.walk(fn_node):
            if isinstance(n, (ast.For, ast.AsyncFor, ast.While)):
                for sub in ast.walk(n):
                    in_loop_ids.add(id(sub))

        for n in ast.walk(fn_node):
            if isinstance(n, ast.Delete):
                cleanup_ops += 1
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _CLEANUP_METHODS:
                cleanup_ops += 1
            if has_mutation or id(n) in in_loop_ids:
                if isinstance(n, ast.Call):
                    cname = (
                        n.func.id
                        if isinstance(n.func, ast.Name)
                        else (n.func.attr if isinstance(n.func, ast.Attribute) else "")
                    )
                    if cname in _DEFENSIVE_COPY_CALLS:
                        defensive_copies += 1

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_ast_dumps[("", node.name)] = ast.dump(node)
            _scan_func_hygiene(node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    func_ast_dumps[(node.name, item.name)] = ast.dump(item)
                    _scan_func_hygiene(item)

    counts: dict[str, float] = {
        "strict_cmp": float(strict_cmp),
        "inclusive_cmp": float(inclusive_cmp),
        "eq_cmp": float(eq_cmp),
        "neq_cmp": float(neq_cmp),
        "and_ops": float(and_ops),
        "or_ops": float(or_ops),
        "unary_nots": float(unary_nots),
        "membership_ops": float(membership_ops),
        "if_count": float(if_count),
        "if_test_nodes": float(if_test_nodes),
        "cleanup_ops": float(cleanup_ops),
        "defensive_copies": float(defensive_copies),
        "try_blocks": float(rich["try_blocks"]),
        "finally_blocks": float(rich["finally_blocks"]),
        "raises": float(rich["raises"]),
        "branches": float(rich["branches"]),
        "none_checks": float(rich["none_checks"]),
        "loc": float(rich["loc"]),
    }
    return True, counts, func_ast_dumps


def extract_v6_state_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    pub_results: dict[str, str] | None = None,
    focus_files: list[str] | None = None,
) -> list[float]:
    """Return V6_STATE_DIM (32) pre-execution state vector with operator-polarity & cleanup invariants."""
    root = Path(repo_root).resolve()
    v4_base = extract_v4_state_features(root, world_state, pub_results=pub_results, focus_files=focus_files)

    if focus_files:
        candidates = [normalize_repo_path(p, root) for p in focus_files if not _is_test_path(p)]
    else:
        candidates = [
            p for p in world_state.repo_map if p.endswith(".py") and not _is_test_path(p) and not p.endswith("__init__.py")
        ][:12]

    agg = {
        "strict_cmp": 0.0,
        "inclusive_cmp": 0.0,
        "cleanup_ops": 0.0,
        "defensive_copies": 0.0,
        "try_blocks": 0.0,
        "finally_blocks": 0.0,
        "if_count": 0.0,
        "if_test_nodes": 0.0,
        "loc": 0.0,
    }
    for rel in candidates:
        fpath = root / rel
        if fpath.is_file() and rel.endswith(".py"):
            ok, st, _ = _v6_semantic_ast_profile(fpath.read_text(encoding="utf-8", errors="replace"))
            if ok:
                for k in agg:
                    agg[k] += st[k]

    inc_ratio = agg["inclusive_cmp"] / max(1.0, agg["strict_cmp"] + agg["inclusive_cmp"])
    cleanup_density = min(1.0, (agg["cleanup_ops"] + agg["defensive_copies"]) / max(1.0, agg["loc"]) * 6.0)
    fin_ratio = (agg["finally_blocks"] / agg["try_blocks"]) if agg["try_blocks"] > 0 else 0.0
    avg_if_comp = agg["if_test_nodes"] / max(1.0, agg["if_count"])

    vec = v4_base + [
        round(inc_ratio, 6),
        round(cleanup_density, 6),
        round(min(1.0, fin_ratio), 6),
        _log_norm(avg_if_comp, 12.0),
    ]
    assert len(vec) == V6_STATE_DIM
    assert all(math.isfinite(v) for v in vec)
    return vec


def extract_v6_action_features(
    repo_root: str | Path,
    world_state: RepoWorldState,
    file_edits: dict[str, str],
    active_core_files: list[str] | None = None,
) -> list[float]:
    """Return V6_ACTION_DIM (36) strictly pre-execution semantic AST-diff vector."""
    root = Path(repo_root).resolve()
    v4_base = extract_v4_action_features(root, world_state, file_edits, active_core_files=active_core_files)

    keys = (
        "strict_cmp",
        "inclusive_cmp",
        "eq_cmp",
        "neq_cmp",
        "and_ops",
        "or_ops",
        "unary_nots",
        "membership_ops",
        "if_count",
        "if_test_nodes",
        "cleanup_ops",
        "defensive_copies",
        "try_blocks",
        "finally_blocks",
        "raises",
        "branches",
        "none_checks",
        "loc",
    )
    old_agg: dict[str, float] = {k: 0.0 for k in keys}
    new_agg: dict[str, float] = {k: 0.0 for k in keys}
    changed_funcs = 0
    total_old_funcs = 0

    for raw_path, new_code in file_edits.items():
        rel = normalize_repo_path(raw_path, root)
        if not rel.endswith(".py"):
            continue
        old_path = root / rel
        old_code = old_path.read_text(encoding="utf-8", errors="replace") if old_path.is_file() else ""
        if old_code:
            ok_o, st_o, dumps_o = _v6_semantic_ast_profile(old_code)
        else:
            ok_o, st_o, dumps_o = True, {k: 0.0 for k in keys}, {}
        ok_n, st_n, dumps_n = _v6_semantic_ast_profile(new_code)

        if ok_o:
            for k in keys:
                old_agg[k] += st_o[k]
        if ok_n:
            for k in keys:
                new_agg[k] += st_n[k]

        if dumps_o:
            total_old_funcs += len(dumps_o)
            for fkey, old_dump in dumps_o.items():
                if not ok_n or dumps_n.get(fkey) != old_dump:
                    changed_funcs += 1

    old_avg_if = old_agg["if_test_nodes"] / max(1.0, old_agg["if_count"])
    new_avg_if = new_agg["if_test_nodes"] / max(1.0, new_agg["if_count"])
    old_fin_ratio = (old_agg["finally_blocks"] / old_agg["try_blocks"]) if old_agg["try_blocks"] > 0 else 0.0
    new_fin_ratio = (new_agg["finally_blocks"] / new_agg["try_blocks"]) if new_agg["try_blocks"] > 0 else 0.0
    old_raise_cov = old_agg["raises"] / max(1.0, old_agg["branches"])
    new_raise_cov = new_agg["raises"] / max(1.0, new_agg["branches"])
    old_gd = (old_agg["branches"] + old_agg["raises"] + old_agg["none_checks"] + old_agg["try_blocks"] + old_agg["finally_blocks"]) / max(1.0, old_agg["loc"])
    new_gd = (new_agg["branches"] + new_agg["raises"] + new_agg["none_checks"] + new_agg["try_blocks"] + new_agg["finally_blocks"]) / max(1.0, new_agg["loc"])
    changed_func_ratio = (changed_funcs / max(1, total_old_funcs)) if total_old_funcs > 0 else (1.0 if file_edits else 0.0)

    extra_v6 = [
        round(math.tanh(((new_agg["inclusive_cmp"] - old_agg["inclusive_cmp"]) - (new_agg["strict_cmp"] - old_agg["strict_cmp"])) / 6.0), 6),
        round(math.tanh(((new_agg["eq_cmp"] - old_agg["eq_cmp"]) - (new_agg["neq_cmp"] - old_agg["neq_cmp"])) / 6.0), 6),
        round(math.tanh(((new_agg["and_ops"] - old_agg["and_ops"]) - (new_agg["or_ops"] - old_agg["or_ops"])) / 6.0), 6),
        round(math.tanh((new_agg["unary_nots"] - old_agg["unary_nots"]) / 6.0), 6),
        round(math.tanh((new_agg["membership_ops"] - old_agg["membership_ops"]) / 6.0), 6),
        round(math.tanh((new_avg_if - old_avg_if) / 4.0), 6),
        round(math.tanh((new_agg["cleanup_ops"] - old_agg["cleanup_ops"]) / 6.0), 6),
        round(math.tanh((new_fin_ratio - old_fin_ratio) * 3.0), 6),
        round(math.tanh((new_raise_cov - old_raise_cov) * 4.0), 6),
        round(math.tanh((new_agg["defensive_copies"] - old_agg["defensive_copies"]) / 6.0), 6),
        round(min(1.0, changed_func_ratio), 6),
        round(math.tanh((new_gd - old_gd) * 6.0), 6),
    ]
    vec = v4_base + extra_v6
    assert len(vec) == V6_ACTION_DIM
    assert all(math.isfinite(v) for v in vec)
    return vec
