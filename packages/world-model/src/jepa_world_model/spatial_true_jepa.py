"""Spatial-Hunk True-JEPA V2 (7x7 Spatial Patches + Zero-Truncation Multi-Hunk Cross-Attention).

100% Pure Self-Supervised Action-Conditioned Latent World Model upgrading V1 (`1x512` pooled CLIP +
truncated `diff[:1800]`) to:
  1. Spatial Visual State (`50x768`): `[CLS]` + `7x7 = 49` spatial patch tokens from CLIP ViT-B/32,
     plus `512`-dim CLIP projection anchor for zero-shot / zero-browser MPC energy evaluation.
  2. Zero-Truncation Action Representation:
       - `split_diff_into_multi_hunks(diff_text, max_hunks=12)`: samples `@@` hunks across head,
         middle, and tail of arbitrarily large diffs (30 KB+ SPAs never lose inline `<style>` edits).
       - `extract_zero_truncation_diff_topology(diff_text)` -> 24-dim structural diff telemetry
         (100% pure structural code statistics — ZERO supervised risk/bug labels).
  3. 4-Layer Spatial Self-Attention + Spatial-to-Hunk Cross-Attention Predictor with slow EMA
     target encoder (`stop_gradient`) and strict FP32 SIGReg covariance regularization.
"""

from __future__ import annotations

import ast
import copy
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .torch_terminal_jepa import sigreg_loss_torch

TOPO_DIM = 24
_HUNK_HDR_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@.*$", re.MULTILINE)
_CSS_PROP_RE = re.compile(r"[:{};]")


def extract_zero_truncation_diff_topology(diff_text: str) -> np.ndarray:
    """Scan 100% of any unified diff (zero truncation!) into a 24-dim pure structural telemetry vector."""
    added_lines = 0
    removed_lines = 0
    added_chars = 0
    removed_chars = 0
    hunk_count = 0

    style_open_rem = 0
    style_open_add = 0
    stylesheet_rem = 0
    stylesheet_add = 0
    css_rem = 0
    css_add = 0
    clip_rem = 0
    clip_add = 0
    hide_rem = 0
    hide_add = 0
    abs_rem = 0
    abs_add = 0
    unset_add = 0
    script_rem = 0
    script_add = 0
    dom_rem = 0
    dom_add = 0

    for raw in (diff_text or "").splitlines():
        if raw.startswith("@@"):
            hunk_count += 1
            continue
        if raw.startswith("+++") or raw.startswith("---") or raw.startswith("diff --git") or raw.startswith("index "):
            continue
        if raw.startswith("+"):
            line = raw[1:]
            low = line.lower()
            added_lines += 1
            added_chars += len(line)
            if "<style" in low or "</style" in low:
                style_open_add += 1
            if ("stylesheet" in low and "<link" in low) or ".css" in low:
                stylesheet_add += 1
            if _CSS_PROP_RE.search(low) or ("!important" in low):
                css_add += 1
            if "overflow:hidden" in low.replace(" ", "") or "max-height" in low or "height:" in low:
                clip_add += 1
            if "opacity:0" in low.replace(" ", "") or "visibility:hidden" in low.replace(" ", "") or "display:none" in low.replace(" ", ""):
                hide_add += 1
            if "position:absolute" in low.replace(" ", ""):
                abs_add += 1
            if "all:unset" in low.replace(" ", ""):
                unset_add += 1
            if "<script" in low or "undefined" in low:
                script_add += 1
            if "<div" in low or "<svg" in low or "<table" in low or "<section" in low or "<canvas" in low:
                dom_add += 1
        elif raw.startswith("-"):
            line = raw[1:]
            low = line.lower()
            removed_lines += 1
            removed_chars += len(line)
            if "<style" in low or "</style" in low:
                style_open_rem += 1
            if ("stylesheet" in low and "<link" in low) or ".css" in low:
                stylesheet_rem += 1
            if _CSS_PROP_RE.search(low) or ("!important" in low):
                css_rem += 1
            if "overflow:hidden" in low.replace(" ", "") or "max-height" in low or "height:" in low:
                clip_rem += 1
            if "opacity:0" in low.replace(" ", "") or "visibility:hidden" in low.replace(" ", "") or "display:none" in low.replace(" ", ""):
                hide_rem += 1
            if "position:absolute" in low.replace(" ", ""):
                abs_rem += 1
            if "<script" in low or "undefined" in low:
                script_rem += 1
            if "<div" in low or "<svg" in low or "<table" in low or "<section" in low or "<canvas" in low:
                dom_rem += 1

    tot_lines = max(1, added_lines + removed_lines)
    tot_chars = max(1, added_chars + removed_chars)
    tot_css = max(1, css_add + css_rem)
    tot_dom = max(1, dom_add + dom_rem)
    heavy_deletion = 1.0 if (removed_chars > 500 and removed_chars > 3 * max(1, added_chars)) else 0.0
    style_strip_shock = 1.0 if ((style_open_rem > style_open_add or stylesheet_rem > stylesheet_add) and css_rem > css_add + 3) else 0.0
    # Mutual-exclusion gate: bulk <style>/<link> removal naturally deletes legitimate overflow/height rules;
    # never misclassify it as a CSS clip/hide repair signal (topo[23]).
    is_style_removal = (style_strip_shock > 0.0) or (style_open_rem > style_open_add) or (stylesheet_rem > stylesheet_add)
    css_clip_hide_repair = 0.0 if is_style_removal else float(min(1.0, max(0, clip_rem - clip_add + hide_rem - hide_add) / 3.0))

    vec = np.asarray(
        [
            min(1.0, math.log1p(added_lines) / 6.0),                  # 0: log added lines
            min(1.0, math.log1p(removed_lines) / 6.0),                # 1: log removed lines
            float((added_lines - removed_lines) / tot_lines),         # 2: net line ratio [-1, 1]
            min(1.0, math.log1p(added_chars) / 10.0),                 # 3: log added chars
            min(1.0, math.log1p(removed_chars) / 10.0),               # 4: log removed chars
            float((added_chars - removed_chars) / tot_chars),         # 5: net char ratio [-1, 1]
            min(1.0, math.log1p(hunk_count) / 4.0),                   # 6: log hunk count
            float(min(1.0, style_open_rem / 2.0)),                    # 7: <style> tag removed
            float(min(1.0, style_open_add / 2.0)),                    # 8: <style> tag added
            float(min(1.0, stylesheet_rem / 2.0)),                    # 9: stylesheet link removed
            float(min(1.0, stylesheet_add / 2.0)),                    # 10: stylesheet link added
            min(1.0, math.log1p(css_rem) / 5.0),                      # 11: CSS rule lines removed
            min(1.0, math.log1p(css_add) / 5.0),                      # 12: CSS rule lines added
            float((css_add - css_rem) / tot_css),                     # 13: net CSS rule delta ratio [-1, 1]
            float(min(1.0, max(0, clip_add - clip_rem) / 3.0)),       # 14: net clip/overflow:hidden added
            float(min(1.0, max(0, hide_add - hide_rem) / 3.0)),       # 15: net opacity:0/hidden added
            float(min(1.0, max(0, abs_add - abs_rem) / 3.0)),         # 16: net position:absolute added
            float(min(1.0, unset_add)),                               # 17: all:unset added
            float(min(1.0, script_rem / 3.0)),                        # 18: script deleted
            float(min(1.0, script_add / 3.0)),                        # 19: script added
            float((dom_add - dom_rem) / tot_dom),                     # 20: net DOM/SVG tag ratio [-1, 1]
            heavy_deletion,                                           # 21: heavy deletion shock
            style_strip_shock,                                        # 22: stylesheet/<style> strip shock
            css_clip_hide_repair,                                     # 23: CSS clip/hide repair (gated vs style removal)
        ],
        dtype=np.float32,
    )
    return vec


CODE_AST_DIM = 24


def _apply_unified_diff_to_source(current_code: str, diff_text: str) -> str | None:
    """Apply a single-file unified diff to `current_code` in memory.

    Supports exact or +-3-line fuzzy alignment on context/removed lines.
    Returns `None` if no hunks exist, multiple files are touched, or alignment fails.
    """
    import re

    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    lines = (diff_text or "").splitlines()
    files_seen: set[str] = set()
    hunks: list[tuple[int, list[str]]] = []
    cur_start: int | None = None
    cur_body: list[str] = []

    for raw in lines:
        if raw.startswith("+++ "):
            fn = raw[4:].split("\t", 1)[0].strip()
            if fn and fn != "/dev/null":
                files_seen.add(fn)
            continue
        if raw.startswith(("--- ", "diff --git", "index ")):
            continue
        m = hunk_re.match(raw)
        if m:
            if cur_start is not None:
                hunks.append((cur_start, cur_body))
            cur_start = int(m.group(1))
            cur_body = []
            continue
        if cur_start is not None:
            if raw.startswith(("+", "-", " ")):
                cur_body.append(raw)
            elif raw.startswith("\\ No newline"):
                continue

    if cur_start is not None:
        hunks.append((cur_start, cur_body))
    if not hunks or len(files_seen) > 1:
        return None

    src_text = current_code or ""
    if "=== FILE:" in src_text:
        target_name = next(iter(files_seen), "")
        target_base = target_name.rsplit("/", 1)[-1]
        if target_base.startswith(("a/", "b/")):
            target_base = target_base[2:]
        sections: dict[str, list[str]] = {}
        cur_key: str | None = None
        for ln in src_text.splitlines():
            m_hdr = re.match(r"^=== FILE:\s*(.+?)\s*===\s*$", ln)
            if m_hdr:
                cur_key = m_hdr.group(1).strip().rsplit("/", 1)[-1]
                sections[cur_key] = []
            elif cur_key is not None:
                sections[cur_key].append(ln)
        if not sections:
            return None
        if target_base in sections:
            out = sections[target_base]
        elif len(sections) == 1:
            out = next(iter(sections.values()))
        else:
            return None
    else:
        out = src_text.splitlines()
    offset = 0
    for old_start, body in hunks:
        expect = [ln[1:] for ln in body if ln[0] in (" ", "-")]
        replace = [ln[1:] for ln in body if ln[0] in (" ", "+")]
        base_idx = max(0, old_start - 1 + offset)
        matched_idx: int | None = None
        if not expect:
            matched_idx = min(len(out), base_idx)
        else:
            candidates = [0]
            for d in range(1, 4):
                candidates.extend((d, -d))
            for d in candidates:
                pos = base_idx + d
                if 0 <= pos and pos + len(expect) <= len(out):
                    if out[pos : pos + len(expect)] == expect:
                        matched_idx = pos
                        break
        if matched_idx is None:
            return None
        out[matched_idx : matched_idx + len(expect)] = replace
        offset += len(replace) - len(expect)
    return "\n".join(out)


def extract_code_ast_telemetry(diff_text: str, current_code: str = "") -> np.ndarray:
    """Extract a 24-dim pure structural Python AST telemetry vector from a unified diff.

    Uses Python stdlib `ast` only (zero supervised labels, zero test keywords).
    Strips GNU `diff -u` tab timestamps from `+++ ` headers, parses each `.py` file
    independently, reconstructs full single-file Python source via `current_code` when
    possible, and avoids flagging unparseable partial hunks (`+new_start > 1`) as syntax errors.
    Non-Python diffs return `vec[0]=0.0, vec[1]=is_fe, vec[2:]=0.0`.
    """
    import ast
    import re
    import textwrap

    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    saw_hdr = False
    is_py = False
    is_fe = False
    py_chunks: list[tuple[list[str], int]] = []
    cur_lines: list[str] | None = None
    cur_min_new_start = 10**9
    saw_hunk_in_file = False
    no_hdr_lines: list[str] = []

    def _flush_cur() -> None:
        nonlocal cur_lines, cur_min_new_start, saw_hunk_in_file
        if cur_lines is not None:
            min_s = cur_min_new_start if saw_hunk_in_file else 1
            py_chunks.append((cur_lines, min_s))
        cur_lines = None
        cur_min_new_start = 10**9
        saw_hunk_in_file = False

    for raw in (diff_text or "").splitlines():
        if raw.startswith("+++ "):
            _flush_cur()
            saw_hdr = True
            fn = raw[4:].split("\t", 1)[0].strip()
            if fn.endswith(".py"):
                is_py = True
                cur_lines = []
            elif any(fn.endswith(ext) for ext in (".html", ".css", ".js", ".jsx", ".ts", ".tsx")):
                is_fe = True
            continue
        if raw.startswith(("--- ", "diff --git", "index ")):
            continue
        if raw.startswith("@@ "):
            m = hunk_re.match(raw)
            if m and cur_lines is not None:
                ns = int(m.group(1))
                saw_hunk_in_file = True
                if ns < cur_min_new_start:
                    cur_min_new_start = ns
            continue
        if saw_hdr:
            if cur_lines is not None and (raw.startswith("+") or raw.startswith(" ")):
                cur_lines.append(raw[1:])
        else:
            if raw.startswith("+") or raw.startswith(" "):
                no_hdr_lines.append(raw[1:])

    _flush_cur()

    if not saw_hdr:
        no_hdr_src = "\n".join(no_hdr_lines)
        if "def " in no_hdr_src or "import " in no_hdr_src:
            is_py = True
            py_chunks = [(no_hdr_lines, 1)]

    vec = np.zeros(CODE_AST_DIM, dtype=np.float32)
    vec[0] = 1.0 if is_py else 0.0
    vec[1] = 1.0 if is_fe else 0.0
    if not is_py:
        return vec

    parse_targets: list[tuple[str, int]] = []
    if (current_code or "").strip() and len(py_chunks) == 1:
        patched = _apply_unified_diff_to_source(current_code, diff_text)
        if patched is not None and patched.strip():
            parse_targets = [(patched, 1)]
    if not parse_targets:
        parse_targets = [("\n".join(lns), min_s) for lns, min_s in py_chunks if "\n".join(lns).strip()]

    if not parse_targets:
        return vec

    parsed_trees: list[ast.AST] = []
    total_src_lines = 0
    any_syntax_err = False
    for src, min_s in parse_targets:
        tree: ast.AST | None = None
        try:
            tree = ast.parse(src)
        except SyntaxError:
            try:
                tree = ast.parse(textwrap.dedent(src))
            except SyntaxError:
                if min_s <= 1:
                    any_syntax_err = True
        if tree is not None:
            parsed_trees.append(tree)
            total_src_lines += len([ln for ln in src.splitlines() if ln.strip()])

    if not parsed_trees:
        vec[3] = 1.0 if any_syntax_err else 0.0
        return vec

    vec[2] = 1.0
    vec[3] = 1.0 if any_syntax_err else 0.0

    n_funcs = n_if = n_loops = n_raise = 0
    n_guard_raise = n_empty_guard = n_none_type_guard = 0
    n_silent_except = n_pass_stub = n_ret = n_ret_empty = 0
    n_cmp = n_strict_cmp = n_boolop = n_subscript = n_neg_idx = 0
    n_mut_calls = n_nodes = unused_params = total_params = max_depth = 0

    def _walk_depth(node: ast.AST, d: int = 0) -> None:
        nonlocal max_depth
        if d > max_depth:
            max_depth = d
        for ch in ast.iter_child_nodes(node):
            _walk_depth(ch, d + (1 if isinstance(ch, (ast.If, ast.For, ast.While, ast.Try, ast.With)) else 0))

    for tree in parsed_trees:
        _walk_depth(tree)
        for node in ast.walk(tree):
            n_nodes += 1
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                n_funcs += 1
                arg_names = [a.arg for a in node.args.args + node.args.kwonlyargs if a.arg not in ("self", "cls")]
                total_params += len(arg_names)
                used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                unused_params += sum(1 for a in arg_names if a not in used)
                body = [
                    s for s in node.body
                    if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
                ]
                for s in body:
                    if isinstance(s, ast.Pass) or (
                        isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis
                    ):
                        n_pass_stub += 1
            elif isinstance(node, ast.If):
                n_if += 1
                if any(isinstance(s, ast.Raise) for s in node.body):
                    n_guard_raise += 1
                if (isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)) or any(
                    isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "len"
                    for x in ast.walk(node.test)
                ):
                    n_empty_guard += 1
                if any(
                    (isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "isinstance")
                    or (isinstance(x, ast.Constant) and x.value is None)
                    for x in ast.walk(node.test)
                ):
                    n_none_type_guard += 1
                for s in node.body:
                    if isinstance(s, ast.Pass):
                        n_pass_stub += 1
            elif isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
                n_loops += 1
            elif isinstance(node, ast.Raise):
                n_raise += 1
            elif isinstance(node, ast.Try):
                for h in node.handlers:
                    if all(
                        isinstance(s, ast.Pass)
                        or (
                            isinstance(s, ast.Return)
                            and (
                                s.value is None
                                or (isinstance(s.value, ast.Constant) and s.value.value in (None, False, 0, ""))
                            )
                        )
                        for s in h.body
                    ):
                        n_silent_except += 1
            elif isinstance(node, ast.Return):
                n_ret += 1
                if (
                    node.value is None
                    or (isinstance(node.value, ast.Constant) and node.value.value in (None, False, 0, ""))
                    or (
                        isinstance(node.value, (ast.List, ast.Dict, ast.Tuple, ast.Set))
                        and len(getattr(node.value, "elts", getattr(node.value, "keys", []))) == 0
                    )
                ):
                    n_ret_empty += 1
            elif isinstance(node, ast.Compare):
                n_cmp += len(node.ops)
                for op in node.ops:
                    if isinstance(op, (ast.Lt, ast.Gt, ast.LtE, ast.GtE)):
                        n_strict_cmp += 1
            elif isinstance(node, ast.BoolOp):
                n_boolop += 1
            elif isinstance(node, ast.Subscript):
                n_subscript += 1
                if isinstance(node.slice, ast.UnaryOp) and isinstance(node.slice.op, ast.USub):
                    n_neg_idx += 1
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("append", "pop", "extend", "update", "clear", "remove", "sort", "reverse"):
                    n_mut_calls += 1

    n_lines = max(1, total_src_lines)
    vec[4] = min(1.0, math.log1p(n_funcs) / 3.0)
    vec[5] = min(1.0, math.log1p(n_if + n_loops + n_boolop) / 4.0)
    vec[6] = min(1.0, max_depth / 8.0)
    vec[7] = min(1.0, math.log1p(n_raise) / 3.0)
    vec[8] = min(1.0, math.log1p(n_guard_raise) / 3.0)
    vec[9] = min(1.0, math.log1p(n_empty_guard) / 3.0)
    vec[10] = min(1.0, math.log1p(n_none_type_guard) / 3.0)
    vec[11] = min(1.0, n_pass_stub / 2.0)
    vec[12] = min(1.0, n_silent_except / 2.0)
    vec[13] = float(unused_params / max(1, total_params))
    vec[14] = min(1.0, math.log1p(n_ret) / 3.0)
    vec[15] = float(n_ret_empty / max(1, n_ret))
    vec[16] = min(1.0, math.log1p(n_loops) / 3.0)
    vec[17] = min(1.0, math.log1p(n_cmp) / 4.0)
    vec[18] = float(n_strict_cmp / max(1, n_cmp))
    vec[19] = min(1.0, math.log1p(n_subscript) / 4.0)
    vec[20] = min(1.0, math.log1p(n_neg_idx) / 2.0)
    vec[21] = min(1.0, math.log1p(n_mut_calls) / 3.0)
    vec[22] = min(1.0, (n_nodes / n_lines) / 20.0)
    vec[23] = min(1.0, math.log1p(n_lines) / 5.0)
    return vec


CODE_DELTA_AST_DIM = 48

_FE_EXTS = (".html", ".htm", ".css", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")


def _norm_bundle_path(raw_name: str) -> str:
    s = raw_name.split("\t", 1)[0].strip()
    if s.startswith(("a/", "b/")):
        s = s[2:]
    s = s.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def _resolve_bundle_key(path: str, known: dict[str, str]) -> str:
    if path in known:
        return path
    base = path.rsplit("/", 1)[-1]
    matches = [k for k in known if k != "__single__" and k.rsplit("/", 1)[-1] == base]
    if len(matches) == 1:
        return matches[0]
    return path


def _parse_bundle_files(bundle_text: str) -> dict[str, str]:
    """Parse `=== FILE: <name> ===` multi-file bundle text into `{normalized_path: content}`."""
    import re

    txt = bundle_text or ""
    if not txt.strip():
        return {}
    if "=== FILE:" not in txt:
        return {"__single__": txt}
    files: dict[str, list[str]] = {}
    cur_key: str | None = None
    for ln in txt.splitlines():
        m = re.match(r"^=== FILE:\s*(.+?)\s*===\s*$", ln)
        if m:
            key = _norm_bundle_path(m.group(1))
            cur_key = key
            files[cur_key] = []
        elif cur_key is not None:
            files[cur_key].append(ln)
    return {k: "\n".join(v) for k, v in files.items()}


def _apply_unified_diff_to_bundle(
    current_code: str,
    diff_text: str,
) -> tuple[dict[str, str], dict[str, str], dict[str, int], set[str]]:
    """Split a multi-file unified diff and reconstruct `(before_files, after_files, min_new_starts, touched_files)`."""
    import re

    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    before_files = _parse_bundle_files(current_code)
    after_files = dict(before_files)
    min_new_starts: dict[str, int] = {}
    touched_files: set[str] = set()

    file_sections: list[tuple[str, list[str], int, bool]] = []
    prev_old_name: str | None = None
    cur_name: str | None = None
    cur_lines: list[str] = []
    cur_min = 10**9
    saw_hunk = False

    def _flush() -> None:
        nonlocal cur_name, cur_lines, cur_min, saw_hunk
        if cur_name is not None:
            file_sections.append((cur_name, cur_lines, cur_min if saw_hunk else 1, False))
        cur_name = None
        cur_lines = []
        cur_min = 10**9
        saw_hunk = False

    for raw in (diff_text or "").splitlines():
        if raw.startswith("--- "):
            fn_old = _norm_bundle_path(raw[4:])
            prev_old_name = fn_old if (fn_old and fn_old != "/dev/null") else None
            continue
        if raw.startswith("+++ "):
            _flush()
            fn = _norm_bundle_path(raw[4:])
            if fn == "/dev/null":
                if prev_old_name:
                    del_key = _resolve_bundle_key(prev_old_name, before_files)
                    file_sections.append((del_key, [], 1, True))
                prev_old_name = None
                continue
            if fn:
                cur_name = _resolve_bundle_key(fn, before_files)
                cur_lines = [raw]
            prev_old_name = None
            continue
        if cur_name is not None:
            cur_lines.append(raw)
            if raw.startswith("@@ "):
                m = hunk_re.match(raw)
                if m:
                    saw_hunk = True
                    ns = int(m.group(1))
                    if ns < cur_min:
                        cur_min = ns

    _flush()

    if not file_sections and (diff_text or "").strip():
        # Headerless snippet fallback
        raw_lns = [ln[1:] for ln in diff_text.splitlines() if ln.startswith(("+", " "))]
        if raw_lns and ("def " in "\n".join(raw_lns) or "import " in "\n".join(raw_lns)):
            after_files["__snippet__.py"] = "\n".join(raw_lns)
            min_new_starts["__snippet__.py"] = 1
            touched_files.add("__snippet__.py")
        return before_files, after_files, min_new_starts, touched_files

    for fname, sec_lines, min_s, is_deleted in file_sections:
        touched_files.add(fname)
        min_new_starts[fname] = min_s
        if is_deleted:
            if fname not in before_files and "__single__" in before_files and len(file_sections) == 1:
                before_files = {fname: before_files["__single__"]}
                after_files.pop("__single__", None)
            after_files.pop(fname, None)
            continue
        sec_diff = "\n".join(sec_lines)
        base_src: str | None = before_files.get(fname)
        if base_src is None and "__single__" in before_files and len(file_sections) == 1:
            base_src = before_files["__single__"]
            before_files = {fname: base_src}
            after_files.pop("__single__", None)
        if base_src is not None:
            patched = _apply_unified_diff_to_source(base_src, sec_diff)
            if patched is not None:
                after_files[fname] = patched
                continue
        # Fallback: extract `+` and ` ` lines directly from this file section
        fb_lines = [
            ln[1:] for ln in sec_lines
            if not ln.startswith(("--- ", "+++ ", "@@ ", "diff --git", "index "))
            and ln.startswith(("+", " "))
        ]
        after_files[fname] = "\n".join(fb_lines)

    return before_files, after_files, min_new_starts, touched_files


def _py_ast_stats_for_file(src: str) -> dict[str, Any] | None:
    """Parse one Python source string and return raw structural counts (None if unparseable)."""
    import ast
    import textwrap

    if not src.strip():
        return None
    tree: ast.AST | None = None
    try:
        tree = ast.parse(src)
    except SyntaxError:
        try:
            tree = ast.parse(textwrap.dedent(src))
        except SyntaxError:
            return None

    pub_symbols: set[str] = set()
    local_imports: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            pub_symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    pub_symbols.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            pub_symbols.add(node.target.id)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod_base = node.module.lstrip(".").split(".")[-1]
            for alias in node.names:
                pub_symbols.add(alias.asname or alias.name)
                if alias.name != "*":
                    local_imports.append((mod_base, alias.name))

    n_funcs = n_if = n_loops = n_raise = 0
    n_guard_raise = n_empty_guard = n_none_type_guard = 0
    n_silent_except = n_pass_stub = n_ret = n_ret_empty = 0
    n_cmp = n_strict_cmp = n_boolop = n_subscript = n_mut_calls = 0
    unused_params = total_params = max_depth = n_nodes = 0

    def _walk_depth(node: ast.AST, d: int = 0) -> None:
        nonlocal max_depth
        if d > max_depth:
            max_depth = d
        for ch in ast.iter_child_nodes(node):
            _walk_depth(ch, d + (1 if isinstance(ch, (ast.If, ast.For, ast.While, ast.Try, ast.With)) else 0))

    _walk_depth(tree)

    for node in ast.walk(tree):
        n_nodes += 1
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            n_funcs += 1
            arg_names = [a.arg for a in node.args.args + node.args.kwonlyargs if a.arg not in ("self", "cls")]
            total_params += len(arg_names)
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            unused_params += sum(1 for a in arg_names if a not in used)
            body = [
                s for s in node.body
                if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
            ]
            for s in body:
                if (
                    isinstance(s, ast.Pass)
                    or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis)
                    or (
                        isinstance(s, ast.Raise)
                        and (
                            (isinstance(s.exc, ast.Name) and s.exc.id == "NotImplementedError")
                            or (isinstance(s.exc, ast.Call) and isinstance(s.exc.func, ast.Name) and s.exc.func.id == "NotImplementedError")
                        )
                    )
                ):
                    n_pass_stub += 1
        elif isinstance(node, ast.If):
            n_if += 1
            if any(isinstance(s, ast.Raise) for s in node.body):
                n_guard_raise += 1
            if (isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)) or any(
                isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "len"
                for x in ast.walk(node.test)
            ):
                n_empty_guard += 1
            if any(
                (isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "isinstance")
                or (isinstance(x, ast.Constant) and x.value is None)
                for x in ast.walk(node.test)
            ):
                n_none_type_guard += 1
            for s in node.body:
                if isinstance(s, ast.Pass):
                    n_pass_stub += 1
        elif isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
            n_loops += 1
        elif isinstance(node, ast.Raise):
            n_raise += 1
        elif isinstance(node, ast.Try):
            for h in node.handlers:
                if all(
                    isinstance(s, ast.Pass)
                    or (
                        isinstance(s, ast.Return)
                        and (s.value is None or (isinstance(s.value, ast.Constant) and s.value.value in (None, False, 0, "")))
                    )
                    for s in h.body
                ):
                    n_silent_except += 1
        elif isinstance(node, ast.Return):
            n_ret += 1
            if (
                node.value is None
                or (isinstance(node.value, ast.Constant) and node.value.value in (None, False, 0, ""))
                or (
                    isinstance(node.value, (ast.List, ast.Dict, ast.Tuple, ast.Set))
                    and len(getattr(node.value, "elts", getattr(node.value, "keys", []))) == 0
                )
            ):
                n_ret_empty += 1
        elif isinstance(node, ast.Compare):
            n_cmp += len(node.ops)
            for op in node.ops:
                if isinstance(op, (ast.Lt, ast.Gt, ast.LtE, ast.GtE)):
                    n_strict_cmp += 1
        elif isinstance(node, ast.BoolOp):
            n_boolop += 1
        elif isinstance(node, ast.Subscript):
            n_subscript += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("append", "pop", "extend", "update", "clear", "remove", "sort", "reverse"):
                n_mut_calls += 1

    # Also catch imports nested inside functions/blocks
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node not in tree.body:
            mod_base = node.module.lstrip(".").split(".")[-1]
            for alias in node.names:
                if alias.name != "*":
                    local_imports.append((mod_base, alias.name))

    n_lines = len([ln for ln in src.splitlines() if ln.strip()])
    return {
        "pub_symbols": pub_symbols,
        "local_imports": local_imports,
        "n_funcs": n_funcs,
        "n_if": n_if,
        "n_loops": n_loops,
        "n_raise": n_raise,
        "n_guard_raise": n_guard_raise,
        "n_empty_guard": n_empty_guard,
        "n_none_type_guard": n_none_type_guard,
        "n_silent_except": n_silent_except,
        "n_pass_stub": n_pass_stub,
        "n_ret": n_ret,
        "n_ret_empty": n_ret_empty,
        "n_cmp": n_cmp,
        "n_strict_cmp": n_strict_cmp,
        "n_boolop": n_boolop,
        "n_subscript": n_subscript,
        "n_mut_calls": n_mut_calls,
        "unused_params": unused_params,
        "total_params": total_params,
        "max_depth": max_depth,
        "n_nodes": n_nodes,
        "n_lines": n_lines,
    }


def _check_js_css_balance(src: str, *, braces_only: bool = False) -> bool:
    """Pure-stdlib comment/string/JS-regex-aware delimiter balance check for JS/TS/CSS."""
    stack: list[str] = []
    pairs = {"}": "{", ")": "(", "]": "["}
    opens = {"{", "(", "["} if not braces_only else {"{"}
    closes = set(pairs.keys()) if not braces_only else {"}"}
    regex_prev_chars = set("=(,[!&|?:;{}~^+-*%")
    regex_prev_words = {
        "return", "case", "throw", "typeof", "in", "of",
        "instanceof", "delete", "void", "yield", "await", "new",
    }
    prev_sig = ""
    prev_word = ""
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if not braces_only and ch == "/" and nxt not in ("/", "*"):
            if prev_sig == "" or prev_sig in regex_prev_chars or prev_word in regex_prev_words:
                j = i + 1
                in_char_class = False
                closed = False
                while j < n and src[j] not in ("\n", "\r"):
                    cj = src[j]
                    if cj == "\\":
                        j += 2
                        continue
                    if cj == "[":
                        in_char_class = True
                    elif cj == "]":
                        in_char_class = False
                    elif cj == "/" and not in_char_class:
                        closed = True
                        j += 1
                        while j < n and src[j].isalpha():
                            j += 1
                        break
                    j += 1
                if closed:
                    i = j
                    prev_sig = "/"
                    prev_word = ""
                    continue
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            prev_sig = quote
            prev_word = ""
            continue
        if ch in opens:
            stack.append(ch)
            prev_sig = ch
            prev_word = ""
        elif ch in closes:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
            prev_sig = ch
            prev_word = ""
        elif ch.isalpha() or ch in ("_", "$"):
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in ("_", "$")):
                j += 1
            prev_word = src[i:j]
            prev_sig = src[j - 1]
            i = j
            continue
        elif not ch.isspace():
            prev_sig = ch
            prev_word = ""
        i += 1
    return len(stack) == 0


def _fe_stats_for_bundle(files: dict[str, str]) -> dict[str, Any]:
    import re

    html_txt = "\n".join(v for k, v in files.items() if k.endswith((".html", ".htm")))
    css_txt = "\n".join(v for k, v in files.items() if k.endswith(".css"))
    js_txt = "\n".join(v for k, v in files.items() if k.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")))
    # Also scan inline <script> and <style> inside HTML
    if html_txt:
        js_inline = "\n".join(re.findall(r"<script[^>]*>([\s\S]*?)</script>", html_txt, re.I))
        css_inline = "\n".join(re.findall(r"<style[^>]*>([\s\S]*?)</style>", html_txt, re.I))
        if js_inline.strip():
            js_txt = f"{js_txt}\n{js_inline}"
        if css_inline.strip():
            css_txt = f"{css_txt}\n{css_inline}"

    html_ids = set(re.findall(r'\bid\s*=\s*["\']([A-Za-z_][\w-]*)["\']', html_txt))
    js_dyn_ids = set(re.findall(r'\bid\s*=\s*["\']([A-Za-z_][\w-]*)["\']', js_txt)) | set(
        re.findall(r'\.id\s*=\s*["\']([A-Za-z_][\w-]*)["\']', js_txt)
    )
    js_id_refs = set(re.findall(r'getElementById\(\s*["\']([A-Za-z_][\w-]*)["\']\s*\)', js_txt)) | set(
        re.findall(r'querySelector(?:All)?\(\s*["\']#([A-Za-z_][\w-]*)["\']\s*\)', js_txt)
    )
    known_ids = html_ids | js_dyn_ids
    dangling_ids = sum(1 for x in js_id_refs if x not in known_ids) if (html_txt and js_id_refs) else 0

    html_classes: set[str] = set()
    for m in re.findall(r'\bclass\s*=\s*["\']([^"\']+)["\']', html_txt):
        html_classes.update(m.split())
    js_dyn_classes: set[str] = set()
    for m in re.findall(r'\bclass\s*=\s*["\']([^"\']+)["\']', js_txt):
        js_dyn_classes.update(m.split())
    js_dyn_classes.update(re.findall(r'classList\.(?:add|toggle)\(\s*["\']([A-Za-z_][\w-]*)["\']', js_txt))
    js_class_refs = set(re.findall(r'querySelector(?:All)?\(\s*["\']\.([A-Za-z_][\w-]*)["\']\s*\)', js_txt))
    known_classes = html_classes | js_dyn_classes
    dangling_classes = sum(1 for x in js_class_refs if x not in known_classes) if (html_txt and js_class_refs) else 0

    local_refs = [
        ref.split("?", 1)[0].split("#", 1)[0].lstrip("./").rsplit("/", 1)[-1]
        for ref in (
            re.findall(r'<script[^>]+src\s*=\s*["\']([^"\']+)["\']', html_txt, re.I)
            + re.findall(r'<link[^>]+href\s*=\s*["\']([^"\']+\.css[^"\']*)["\']', html_txt, re.I)
        )
        if not ref.startswith(("http://", "https://", "//", "data:"))
    ]
    bundle_keys = {k.rsplit("/", 1)[-1] for k in files}
    broken_links = sum(1 for r in local_refs if r and r not in bundle_keys) if (html_txt and local_refs and len(files) > 1) else 0

    js_exports = set(re.findall(r'\bexport\s+(?:async\s+)?(?:function|class|const|let|var)\s+([A-Za-z_$][\w$]*)', js_txt))
    for grp in re.findall(r'\bmodule\.exports\s*=\s*\{([^}]+)\}', js_txt):
        for tok in grp.split(","):
            nm = tok.split(":", 1)[0].strip()
            if re.match(r"^[A-Za-z_$][\w$]*$", nm):
                js_exports.add(nm)

    n_listeners = len(re.findall(r'\baddEventListener\s*\(', js_txt)) + len(re.findall(r'\bon[a-z]+\s*=', js_txt + html_txt, re.I))
    n_dom_writes = len(re.findall(r'\.(?:textContent|innerHTML|innerText|appendChild|insertBefore|replaceChildren|classList)\b|document\.createElement\s*\(', js_txt))
    n_controls = len(re.findall(r'<(?:button|input|select|textarea)\b', html_txt, re.I))
    n_css_rules = len(re.findall(r'\{[^{}]*:[^{}]*\}', css_txt))
    n_js_funcs = len(re.findall(r'\bfunction\b|\b=>\b', js_txt))
    n_js_branches = len(re.findall(r'\b(?:if|else\s+if|switch|case)\b|\?\s*[^:?]+\s*:', js_txt))
    n_js_loops = len(re.findall(r'\b(?:for|while)\b|\.(?:map|filter|reduce|forEach|some|every|find)\s*\(', js_txt))
    n_silent_catch = len(re.findall(r'catch\s*(?:\([^)]*\))?\s*\{\s*\}', js_txt))
    n_todo_stubs = len(re.findall(r'\bTODO\b|throw\s+new\s+Error\(\s*["\']not\s+implemented', js_txt, re.I))
    all_fe_src = "\n".join(v for k, v in files.items() if k.endswith(_FE_EXTS))
    n_lines = len([ln for ln in all_fe_src.splitlines() if ln.strip()])

    js_balanced = _check_js_css_balance(js_txt) if js_txt.strip() else True
    css_balanced = _check_js_css_balance(css_txt, braces_only=True) if css_txt.strip() else True

    return {
        "html_ids": html_ids,
        "js_id_refs": len(js_id_refs),
        "dangling_ids": dangling_ids,
        "js_class_refs": len(js_class_refs),
        "dangling_classes": dangling_classes,
        "local_refs": len(local_refs),
        "broken_links": broken_links,
        "js_exports": js_exports,
        "n_listeners": n_listeners,
        "n_dom_writes": n_dom_writes,
        "n_controls": n_controls,
        "n_css_rules": n_css_rules,
        "n_js_funcs": n_js_funcs,
        "n_js_branches": n_js_branches,
        "n_js_loops": n_js_loops,
        "n_silent_catch": n_silent_catch,
        "n_todo_stubs": n_todo_stubs,
        "n_lines": n_lines,
        "js_unbalanced": not js_balanced,
        "css_unbalanced": not css_balanced,
        "has_css": bool(css_txt.strip()),
    }


def extract_code_delta_ast_telemetry(diff_text: str, current_code: str = "") -> np.ndarray:
    """Extract a 48-dim pure-stdlib multi-file Delta-AST telemetry vector.

    - `vec[0:24]`: Python multi-file Hybrid-AST (V3.3 log1p layout on touched `.py` files
      + cross-file deleted public symbols & broken local imports + full-file syntax error check).
    - `vec[24:48]`: Frontend HTML/CSS/JS/TS bounded integrity indicators, delimiter balance,
      dangling DOM/export refs & one-sided deletion losses (zero repo-size bias).
    Uses Python stdlib only (zero supervised labels, zero test keywords).
    """
    before_files, after_files, min_new_starts, touched_files = _apply_unified_diff_to_bundle(current_code, diff_text)
    touched_py = [f for f in touched_files if f.endswith(".py")]
    touched_fe = [f for f in touched_files if f.endswith(_FE_EXTS)]
    bundle_py_after = {k: v for k, v in after_files.items() if k.endswith(".py")}
    bundle_py_before = {k: v for k, v in before_files.items() if k.endswith(".py")}
    bundle_fe_after = {k: v for k, v in after_files.items() if k.endswith(_FE_EXTS)}
    bundle_fe_before = {k: v for k, v in before_files.items() if k.endswith(_FE_EXTS)}

    is_py = len(touched_py) > 0 or (len(touched_files) == 0 and len(bundle_py_before) > 0)
    is_fe = len(touched_fe) > 0 or (len(touched_files) == 0 and len(bundle_fe_before) > 0 and not is_py)

    vec = np.zeros(CODE_DELTA_AST_DIM, dtype=np.float32)
    vec[0] = 1.0 if is_py else 0.0
    vec[1] = 1.0 if is_fe else 0.0

    # ------------------------------------------------------------------
    # [0:24] Python Multi-File Hybrid-AST + Cross-File Import Integrity
    # ------------------------------------------------------------------
    if is_py:
        target_py = touched_py if touched_py else sorted(bundle_py_after.keys())
        after_stats: dict[str, dict[str, Any]] = {}
        before_stats: dict[str, dict[str, Any]] = {}
        any_parsed = False
        any_syntax_err = False

        for fname, src in bundle_py_after.items():
            st = _py_ast_stats_for_file(src)
            if st is not None:
                after_stats[fname] = st
                if fname in target_py:
                    any_parsed = True
            elif fname in target_py and src.strip():
                if (fname in before_files) or (min_new_starts.get(fname, 1) <= 1):
                    any_syntax_err = True
        for fname, src in bundle_py_before.items():
            st = _py_ast_stats_for_file(src)
            if st is not None:
                before_stats[fname] = st

        has_deleted_py = any(fn in before_stats and fn not in after_stats for fn in touched_py)
        if has_deleted_py and (after_stats or before_stats):
            any_parsed = True

        if any_parsed or any_syntax_err:
            vec[2] = 1.0 if any_parsed else 0.0
            vec[3] = 1.0 if any_syntax_err else 0.0
        if any_parsed:
            # Cross-file deleted public symbols (including full file deletions)
            bef_syms_total = 0
            bef_syms_removed = 0
            for fn, bst in before_stats.items():
                if fn in after_stats:
                    bef_syms_total += len(bst["pub_symbols"])
                    bef_syms_removed += len(bst["pub_symbols"] - after_stats[fn]["pub_symbols"])
                elif fn in touched_py:
                    bef_syms_total += len(bst["pub_symbols"])
                    bef_syms_removed += len(bst["pub_symbols"])
            removed_sym_ratio = float(bef_syms_removed / max(1, bef_syms_total)) if bef_syms_total > 0 else 0.0

            # Cross-file broken local imports across sibling .py modules (including deleted modules)
            mod_exports = {fn.rsplit("/", 1)[-1][:-3]: st["pub_symbols"] for fn, st in after_stats.items()}
            known_local_mods = {fn.rsplit("/", 1)[-1][:-3] for fn in before_stats} | set(mod_exports.keys())
            local_imp_total = 0
            local_imp_broken = 0
            for fn, st in after_stats.items():
                cur_stem = fn.rsplit("/", 1)[-1][:-3]
                for mod_base, imp_name in st["local_imports"]:
                    if mod_base in known_local_mods and mod_base != cur_stem:
                        local_imp_total += 1
                        if imp_name not in mod_exports.get(mod_base, set()):
                            local_imp_broken += 1
            broken_imp_ratio = float(local_imp_broken / max(1, local_imp_total)) if local_imp_total > 0 else 0.0

            vec[12] = min(1.0, removed_sym_ratio)
            vec[20] = min(1.0, broken_imp_ratio)

            vals = [after_stats[fn] for fn in target_py if fn in after_stats]
            if vals:
                def _s(k: str) -> float:
                    return float(sum(x[k] for x in vals))

                max_depth = float(max((x["max_depth"] for x in vals), default=0))
                n_lines = max(1.0, _s("n_lines"))

                vec[4] = min(1.0, math.log1p(_s("n_funcs")) / 3.0)
                vec[5] = min(1.0, math.log1p(_s("n_if") + _s("n_loops") + _s("n_boolop")) / 4.0)
                vec[6] = min(1.0, max_depth / 8.0)
                vec[7] = min(1.0, math.log1p(_s("n_raise")) / 3.0)
                vec[8] = min(1.0, math.log1p(_s("n_guard_raise")) / 3.0)
                vec[9] = min(1.0, math.log1p(_s("n_empty_guard")) / 3.0)
                vec[10] = min(1.0, math.log1p(_s("n_none_type_guard")) / 3.0)
                vec[11] = min(1.0, (_s("n_pass_stub") + _s("n_silent_except")) / 2.0)
                vec[13] = float(_s("unused_params") / max(1.0, _s("total_params")))
                vec[14] = min(1.0, math.log1p(_s("n_ret")) / 3.0)
                vec[15] = float(_s("n_ret_empty") / max(1.0, _s("n_ret")))
                vec[16] = min(1.0, math.log1p(_s("n_loops")) / 3.0)
                vec[17] = min(1.0, math.log1p(_s("n_cmp")) / 4.0)
                vec[18] = float(_s("n_strict_cmp") / max(1.0, _s("n_cmp")))
                vec[19] = min(1.0, math.log1p(_s("n_subscript")) / 4.0)
                vec[21] = min(1.0, math.log1p(_s("n_mut_calls")) / 3.0)
                vec[22] = min(1.0, (_s("n_nodes") / n_lines) / 20.0)
                vec[23] = min(1.0, math.log1p(n_lines) / 5.0)

    # ------------------------------------------------------------------
    # [24:48] Frontend HTML/CSS/JS/TS Bounded Integrity & Deletion Losses
    # ------------------------------------------------------------------
    if is_fe:
        a_fe = _fe_stats_for_bundle(bundle_fe_after)
        b_fe = _fe_stats_for_bundle(bundle_fe_before) if bundle_fe_before else None
        has_html = any(k.endswith((".html", ".htm")) for k in bundle_fe_after)

        vec[24] = 1.0
        vec[25] = 1.0 if a_fe["js_unbalanced"] else 0.0
        css_wiped = bool(b_fe and b_fe["n_css_rules"] >= 2 and a_fe["n_css_rules"] == 0)
        vec[26] = 1.0 if (a_fe["css_unbalanced"] or css_wiped) else 0.0
        vec[27] = float(a_fe["dangling_ids"] / max(1, a_fe["js_id_refs"])) if a_fe["js_id_refs"] > 0 else 0.0
        vec[28] = float(a_fe["dangling_classes"] / max(1, a_fe["js_class_refs"])) if a_fe["js_class_refs"] > 0 else 0.0
        if b_fe and b_fe["html_ids"]:
            removed_ids = len(b_fe["html_ids"] - a_fe["html_ids"])
            vec[29] = float(removed_ids / len(b_fe["html_ids"]))
        vec[30] = float(a_fe["broken_links"] / max(1, a_fe["local_refs"])) if a_fe["local_refs"] > 0 else 0.0
        vec[31] = 1.0 if (has_html and a_fe["n_listeners"] == 0) else 0.0
        vec[32] = float(min(1.0, max(0.0, (math.log1p(b_fe["n_listeners"]) - math.log1p(a_fe["n_listeners"])) / 3.0))) if b_fe else 0.0
        vec[33] = 1.0 if (has_html and a_fe["n_dom_writes"] == 0) else 0.0
        vec[34] = float(min(1.0, max(0.0, (math.log1p(b_fe["n_dom_writes"]) - math.log1p(a_fe["n_dom_writes"])) / 3.5))) if b_fe else 0.0
        vec[35] = 1.0 if (has_html and a_fe["n_controls"] == 0) else 0.0
        vec[36] = float(min(1.0, max(0.0, (math.log1p(b_fe["n_controls"]) - math.log1p(a_fe["n_controls"])) / 3.0))) if b_fe else 0.0
        vec[37] = 1.0 if (has_html and a_fe["n_css_rules"] == 0) else 0.0
        vec[38] = float(min(1.0, max(0.0, (math.log1p(b_fe["n_css_rules"]) - math.log1p(a_fe["n_css_rules"])) / 4.0))) if b_fe else 0.0
        vec[39] = 1.0 if (a_fe["n_js_funcs"] == 0) else 0.0
        vec[40] = float(min(1.0, max(0.0, (math.log1p(b_fe["n_js_funcs"]) - math.log1p(a_fe["n_js_funcs"])) / 3.5))) if b_fe else 0.0
        jf = max(1.0, float(a_fe["n_js_funcs"]))
        vec[41] = min(1.0, a_fe["n_js_branches"] / jf / 6.0)
        vec[42] = min(1.0, a_fe["n_js_loops"] / jf / 4.0)
        vec[43] = min(1.0, a_fe["n_silent_catch"] / 2.0)
        vec[44] = min(1.0, a_fe["n_todo_stubs"] / 2.0)
        if b_fe and b_fe["js_exports"]:
            rem_exp = len(b_fe["js_exports"] - a_fe["js_exports"])
            vec[45] = float(rem_exp / len(b_fe["js_exports"]))
        b_jf = max(1.0, float(b_fe["n_js_funcs"])) if b_fe else 1.0
        vec[46] = float(min(1.0, max(0.0, (b_fe["n_js_branches"] / b_jf - a_fe["n_js_branches"] / jf) / 6.0))) if (b_fe and b_fe["n_js_funcs"] > 0) else 0.0
        vec[47] = 1.0 if len(touched_files) == 0 else (float(min(1.0, max(0.0, (math.log1p(b_fe["n_lines"]) - math.log1p(a_fe["n_lines"])) / 4.0))) if b_fe else 0.0)

    return vec


CODE_SPEC_DIM = 24

_SPEC_EXT_RE = re.compile(r"\b([A-Za-z0-9_.-]+\.(?:py|html|htm|css|js|jsx|ts|tsx|mjs|cjs))\b")
_SPEC_ID_RE = re.compile(r"(?<![A-Za-z0-9_])#([A-Za-z][A-Za-z0-9_-]{1,40})\b")
_SPEC_CLS_RE = re.compile(r"(?<![A-Za-z0-9_.])\.([a-z][a-z0-9_-]{1,40})\b")
_SPEC_DATA_RE = re.compile(r"\b(data-[a-z0-9][a-z0-9-]{0,30})\b")
_SPEC_EXC_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*Error)\b")
_SPEC_BT_SYM_RE = re.compile(r"`\.?([A-Za-z_][A-Za-z0-9_]{2,40})(?:\([^`]*\))?(?:\s*->[^`]*)?`")
_SPEC_QUOTED_LIT_RE = re.compile(r"(?:'([a-z][a-z0-9_-]{1,24})'|\"([a-z][a-z0-9_-]{1,24})\")")
_SPEC_NUM_RE = re.compile(
    r"(?:=\s*|max\s+|min\s+|limit\s+|at\s+least\s+|>=|<=|>|<)\s*(\d+(?:\.\d+)?)",
    re.I,
)
_SPEC_HEX_RE = re.compile(r"^[0-9a-fA-F]{3,8}$")
_SPEC_SKIP_EXT = {"py", "html", "htm", "css", "js", "jsx", "ts", "tsx", "mjs", "cjs", "json", "md", "txt"}
_SPEC_JS_PROPS = {
    "checked", "indeterminate", "value", "textContent", "innerHTML", "innerText", "classList", "style",
    "focus", "blur", "length", "push", "pop", "map", "filter", "sort", "trim", "split", "join",
    "test", "match", "replace", "node", "names", "advance", "now", "get", "set", "put", "delete",
    "add", "remove", "click", "input", "change", "submit", "append", "extend", "items", "keys",
    "values", "strip", "lower", "upper", "startswith", "endswith", "isdigit", "appendChild",
}
_SPEC_BUILTINS = {
    "None", "True", "False", "str", "int", "float", "bool", "dict", "list", "tuple", "set",
    "bytes", "frozenset", "null", "true", "false", "undefined", "void", "any", "object",
    "string", "number", "boolean", "array", "return", "self", "cls", "args", "kwargs",
    "the", "and", "for", "with", "from", "into", "when", "then", "else", "all", "not", "yes",
}
_STRICT_INTER_WORDS = (
    "escape", "arrowdown", "arrowup", "indeterminate", "keydown", "localstorage", "aria-",
)
_BT_INTER_WORDS = (
    "enter", "shift", "ctrl", "focus", "input", "change", "submit", "disabled", "hidden",
)
_SPEC_TOK_RE = re.compile(r"[a-z_][a-z0-9_]{2,}|data-[a-z0-9-]+")
_SPEC_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "into", "when", "then", "else", "not",
    "are", "was", "were", "has", "have", "had", "will", "would", "can", "could", "should", "must",
    "each", "all", "any", "both", "only", "also", "via", "per", "use", "using", "used", "across",
    "file", "files", "exact", "return", "returns", "returning", "updated", "headers", "pure",
    "stdlib", "python", "javascript", "html", "css", "requirements", "implement", "upgrade",
    "build", "support", "handle", "raise", "raises", "throw", "throws", "note", "where", "means",
    "default", "defaults", "least", "more", "less", "than", "after", "before", "while", "until",
    "without", "instead", "otherwise", "same", "first", "last", "next", "new", "old", "true",
    "false", "none", "null", "string", "dict", "list", "tuple", "bool", "float", "int", "set",
    "value", "values", "name", "names", "keep", "starter", "render", "rendered", "click", "button",
    "buttons", "input", "inside", "initially", "live", "mode", "state", "text", "class", "classes",
    "element", "elements", "item", "items", "row", "rows", "step", "steps", "group", "level",
}


def _extract_spec_contracts(spec_text: str) -> dict[str, Any]:
    spec = spec_text or ""
    files = sorted(set(_SPEC_EXT_RE.findall(spec)))
    file_stems = {f.rsplit("/", 1)[-1].split(".", 1)[0] for f in files}
    ids = sorted({m for m in _SPEC_ID_RE.findall(spec) if not _SPEC_HEX_RE.match(m)})
    classes = sorted({
        m for m in _SPEC_CLS_RE.findall(spec)
        if m not in _SPEC_SKIP_EXT and m not in _SPEC_JS_PROPS
    })
    data_attrs = sorted({m for m in _SPEC_DATA_RE.findall(spec) if m != "data-jepa-probe"})
    exceptions = sorted({m for m in _SPEC_EXC_RE.findall(spec) if m != "NotImplementedError"})
    symbols = sorted({
        m for m in _SPEC_BT_SYM_RE.findall(spec)
        if m not in _SPEC_BUILTINS
        and m not in exceptions
        and m not in _SPEC_SKIP_EXT
        and not m.startswith("data-")
        and m not in file_stems
        and "." not in m
    })
    raw_lits = [a or b for a, b in _SPEC_QUOTED_LIT_RE.findall(spec)]
    literals = sorted({
        lit for lit in raw_lits
        if lit not in _SPEC_SKIP_EXT and lit not in _SPEC_STOPWORDS and lit not in ids and lit not in classes
    })
    low = spec.lower()
    bt_lower = {m.lower() for m in re.findall(r"`([^`]{2,40})`", spec)}
    interactions = sorted(
        {
            tok for tok in _STRICT_INTER_WORDS
            if (tok in low if tok.endswith("-") else bool(re.search(rf"\b{re.escape(tok)}\b", low)))
        }
        | {tok for tok in _BT_INTER_WORDS if tok in bt_lower}
    )
    numbers = sorted({m for m in _SPEC_NUM_RE.findall(spec)})
    requires_error_guard = bool(exceptions or re.search(r"\b(?:raise|raises|throw|throws)\b", spec, re.I))
    # Domain tokens for recall (excluding generic prose words)
    domain_tokens = sorted({
        tok for tok in _SPEC_TOK_RE.findall(low)
        if tok not in _SPEC_STOPWORDS and len(tok) >= 3
    })
    return {
        "files": files,
        "ids": ids,
        "classes": classes,
        "data_attrs": data_attrs,
        "exceptions": exceptions,
        "symbols": symbols,
        "literals": literals,
        "interactions": interactions,
        "numbers": numbers,
        "requires_error_guard": requires_error_guard,
        "domain_tokens": domain_tokens,
    }


def _spec_missing_stats(
    c: dict[str, Any],
    files_map: dict[str, str],
    touched_files: set[str],
    all_src: str,
    html_src: str,
    js_src: str,
    *,
    is_before: bool = False,
    before_src: str = "",
    before_js_src: str = "",
) -> dict[str, float]:
    norm_keys = {k.rsplit("/", 1)[-1] for k in files_map}
    touched_bases = {k.rsplit("/", 1)[-1] for k in touched_files}
    low_all = all_src.lower()
    low_html = html_src.lower()
    low_js = js_src.lower()

    def _miss_ratio(items: list[str], haystack: str, *, case_sens: bool = True) -> tuple[float, int, int]:
        if not items:
            return 0.0, 0, 0
        miss = 0
        for it in items:
            if case_sens:
                ok = it in haystack
            else:
                ok = it.lower() in haystack
            if not ok:
                miss += 1
        return float(miss / len(items)), miss, len(items)

    def _sym_present(sym: str, src: str) -> bool:
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])", src))

    m_files = sum(1 for f in c["files"] if f.rsplit("/", 1)[-1] not in norm_keys)
    r_files = float(m_files / len(c["files"])) if c["files"] else 0.0
    r_untouched = (
        float(sum(1 for f in c["files"] if f.rsplit("/", 1)[-1] not in touched_bases) / len(c["files"]))
        if (c["files"] and not is_before)
        else 0.0
    )

    m_syms = sum(1 for s in c["symbols"] if not _sym_present(s, all_src))
    r_syms = float(m_syms / len(c["symbols"])) if c["symbols"] else 0.0

    new_syms = [s for s in c["symbols"] if not _sym_present(s, before_src)] if before_src else list(c["symbols"])
    m_new_syms = sum(1 for s in new_syms if not _sym_present(s, all_src))
    r_new_syms = float(m_new_syms / len(new_syms)) if new_syms else 0.0

    prev_syms = [s for s in c["symbols"] if _sym_present(s, before_src)] if before_src else []
    m_rem_syms = sum(1 for s in prev_syms if not _sym_present(s, all_src))
    r_rem_syms = float(m_rem_syms / len(prev_syms)) if prev_syms else 0.0

    m_excs = sum(1 for e in c["exceptions"] if not _sym_present(e, all_src))
    r_excs = float(m_excs / len(c["exceptions"])) if c["exceptions"] else 0.0

    # Real raise/throw excluding NotImplementedError stubs
    stripped_notimpl = re.sub(r"\braise\s+NotImplementedError\b[^\n]*", "", all_src)
    has_real_raise = bool(re.search(r"\b(?:raise|throw)\b", stripped_notimpl))
    raise_deficit = 1.0 if (c["requires_error_guard"] and not has_real_raise) else 0.0

    r_ids_html, m_ids_html, n_ids_html = _miss_ratio(c["ids"], html_src) if html_src else (0.0, 0, 0)
    # Check JS regression strictly on spec #ids that were already referenced in before_js_src
    # to avoid false missingness on HTML-only container IDs.
    bef_js_ids = [it for it in c["ids"] if it in before_js_src] if before_js_src else []
    if (not is_before) and bef_js_ids:
        r_ids_js, m_ids_js, n_ids_js = _miss_ratio(bef_js_ids, js_src)
    else:
        r_ids_js, m_ids_js, n_ids_js = 0.0, 0, 0
    r_cls, m_cls, n_cls = _miss_ratio(c["classes"], all_src)
    r_data, m_data, n_data = _miss_ratio(c["data_attrs"], low_all, case_sens=False)
    r_lit, m_lit, n_lit = _miss_ratio(c["literals"], low_all, case_sens=False)
    r_int, m_int, n_int = _miss_ratio(c["interactions"], low_all, case_sens=False)
    r_num = 0.0
    m_num = 0
    if c["numbers"]:
        for num in c["numbers"]:
            if not re.search(rf"(?<![0-9.]){re.escape(num)}(?![0-9.])", all_src):
                m_num += 1
        r_num = float(m_num / len(c["numbers"]))

    # Pooled contract missing ratio across all extracted obligations
    tot_miss = m_files + m_syms + m_excs + m_ids_html + m_ids_js + m_cls + m_data + m_lit + m_int + m_num
    tot_items = (
        len(c["files"]) + len(c["symbols"]) + len(c["exceptions"])
        + n_ids_html + n_ids_js + n_cls + n_data + n_lit + n_int + len(c["numbers"])
    )
    if c["requires_error_guard"]:
        tot_miss += int(raise_deficit > 0.5)
        tot_items += 1
    tot_ratio = float(tot_miss / tot_items) if tot_items > 0 else 0.0
    return {
        "r_files": r_files,
        "r_untouched": r_untouched,
        "r_syms": r_syms,
        "r_new_syms": r_new_syms,
        "r_rem_syms": r_rem_syms,
        "r_excs": r_excs,
        "raise_deficit": raise_deficit,
        "r_ids_html": r_ids_html,
        "r_ids_js": r_ids_js,
        "r_cls": r_cls,
        "r_data": r_data,
        "r_lit": r_lit,
        "r_int": r_int,
        "r_num": r_num,
        "tot_ratio": tot_ratio,
    }


def extract_code_spec_contract_telemetry(
    spec_text: str,
    diff_text: str,
    current_code: str = "",
) -> np.ndarray:
    """Extract a 24-dim pure-stdlib Spec/Contract-Aware telemetry vector.

    Compares explicit contract obligations parsed from natural-language `spec_text`
    against the reconstructed `before`/`after` multi-file bundle and added `+` diff lines.
    Zero test keywords, zero supervised labels; returns all zeros when `spec_text` is empty.
    """
    vec = np.zeros(CODE_SPEC_DIM, dtype=np.float32)
    if not (spec_text or "").strip():
        return vec

    before_files, after_files, _, touched_files = _apply_unified_diff_to_bundle(current_code, diff_text)
    after_all_src = "\n".join(after_files.values())
    before_all_src = "\n".join(before_files.values())
    after_html_src = "\n".join(v for k, v in after_files.items() if k.endswith((".html", ".htm")))
    after_js_src = "\n".join(v for k, v in after_files.items() if k.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")))
    if after_html_src:
        js_inline = "\n".join(re.findall(r"<script[^>]*>([\s\S]*?)</script>", after_html_src, re.I))
        if js_inline.strip():
            after_js_src = f"{after_js_src}\n{js_inline}"
    before_html_src = "\n".join(v for k, v in before_files.items() if k.endswith((".html", ".htm")))
    before_js_src = "\n".join(v for k, v in before_files.items() if k.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")))
    if before_html_src:
        js_inline_b = "\n".join(re.findall(r"<script[^>]*>([\s\S]*?)</script>", before_html_src, re.I))
        if js_inline_b.strip():
            before_js_src = f"{before_js_src}\n{js_inline_b}"

    added_src = "\n".join(
        ln[1:] for ln in (diff_text or "").splitlines()
        if ln.startswith("+") and not ln.startswith("+++ ")
    )
    all_keys = set(after_files.keys()) | set(before_files.keys()) | touched_files
    is_py = any(k.endswith(".py") for k in all_keys)
    is_fe = any(k.endswith(_FE_EXTS) for k in all_keys)

    contracts = _extract_spec_contracts(spec_text)
    a_st = _spec_missing_stats(
        contracts, after_files, touched_files, after_all_src, after_html_src, after_js_src,
        is_before=False, before_src=before_all_src, before_js_src=before_js_src,
    )
    b_st = _spec_missing_stats(
        contracts, before_files, set(), before_all_src, before_html_src, before_js_src,
        is_before=True, before_src=before_all_src, before_js_src=before_js_src,
    )

    dtoks = contracts["domain_tokens"]
    low_after = after_all_src.lower()
    low_added = added_src.lower()
    tok_recall = float(sum(1 for t in dtoks if t in low_after) / len(dtoks)) if dtoks else 0.0
    diff_tok_recall = float(sum(1 for t in dtoks if t in low_added) / len(dtoks)) if dtoks else 0.0
    has_stub = bool(re.search(r"\bNotImplementedError\b|\bTODO\b", after_all_src))

    vec[0] = 1.0
    vec[1] = 1.0 if is_py else 0.0
    vec[2] = 1.0 if is_fe else 0.0
    vec[3] = a_st["r_files"]
    vec[4] = a_st["r_untouched"]
    vec[5] = a_st["r_syms"]
    vec[6] = a_st["r_new_syms"]
    vec[7] = a_st["r_rem_syms"]
    vec[8] = 1.0 if contracts["requires_error_guard"] else 0.0
    vec[9] = a_st["r_excs"]
    vec[10] = a_st["raise_deficit"]
    vec[11] = a_st["r_ids_html"]
    vec[12] = a_st["r_ids_js"]
    vec[13] = a_st["r_cls"]
    vec[14] = a_st["r_data"]
    vec[15] = a_st["r_lit"]
    vec[16] = a_st["r_int"]
    vec[17] = a_st["r_num"]
    vec[18] = a_st["tot_ratio"]
    vec[19] = float(max(0.0, b_st["tot_ratio"] - a_st["tot_ratio"]))
    vec[20] = float(max(0.0, a_st["tot_ratio"] - b_st["tot_ratio"]))
    vec[21] = 1.0 if has_stub else 0.0
    vec[22] = tok_recall
    vec[23] = diff_tok_recall
    return vec


_FRAMEWORK_DOT_JS = frozenset({
    "node.js", "next.js", "vue.js", "react.js", "nuxt.js",
    "express.js", "three.js", "chart.js", "d3.js", "p5.js",
})
_PROSE_DATA_ATTRS = frozenset({
    "data-driven", "data-structure", "data-flow", "data-type",
    "data-types", "data-model", "data-binding",
})
_ATTR_JS_TODO_STUB_RE = re.compile(
    r"(?://|/\*+|\#)\s*TODO\b|(?i:throw\s+new\s+Error\(\s*[\"'`]not\s+implemented)"
)
_PY_TYPING_SUBSCRIPT_NAMES = frozenset({
    "Optional", "Union", "List", "Dict", "Set", "Tuple", "Sequence",
    "Mapping", "MutableMapping", "Iterable", "Iterator", "Callable",
    "Type", "Literal", "Annotated", "Final", "ClassVar", "Generic",
    "Protocol", "list", "dict", "set", "tuple", "frozenset", "type",
})


def _py_has_runtime_subscript(src: str) -> bool | None:
    """Check via AST whether Python code contains a runtime subscript outside type annotations.

    Returns True if a runtime `ast.Subscript` exists, False if parsed cleanly without one,
    or None if `src` cannot be parsed as Python.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None

    found = False

    class _Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            for d in node.decorator_list:
                self.visit(d)
            for a in node.args.defaults:
                self.visit(a)
            for a in node.args.kw_defaults:
                if a is not None:
                    self.visit(a)
            for stmt in node.body:
                self.visit(stmt)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.visit_FunctionDef(node)  # type: ignore[arg-type]

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if node.value is not None:
                self.visit(node.value)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            for d in node.decorator_list:
                self.visit(d)
            for stmt in node.body:
                self.visit(stmt)

        def visit_TypeAlias(self, node: ast.AST) -> None:
            return

        def visit_Subscript(self, node: ast.Subscript) -> None:
            nonlocal found
            base = node.value
            base_name = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
            if base_name in _PY_TYPING_SUBSCRIPT_NAMES:
                return
            found = True

    _Visitor().visit(tree)
    return found


_ATTR_JS_DOM_MUTATION_RE = re.compile(
    r"\.(?:textContent|innerHTML|innerText|appendChild|insertBefore|replaceChildren|"
    r"classList|setAttribute|removeAttribute|toggleAttribute|dataset|style|remove)\b"
    r"|\.(?:hidden|disabled|checked|indeterminate|value)\s*="
    r"|document\.createElement\s*\("
)


def _split_noeol_concat_diff(diff_text: str, before_files: dict[str, str]) -> str:
    """Repair `difflib.unified_diff` lines where a missing trailing newline fused `-old+new`."""
    if not diff_text or not before_files:
        return diff_text
    out: list[str] = []
    cur_last_line = ""
    cur_base_line_set: set[str] = set()
    for raw in diff_text.splitlines():
        if raw.startswith("+++ "):
            fn = _resolve_bundle_key(_norm_bundle_path(raw[4:]), before_files)
            bsrc = before_files.get(fn)
            if bsrc is None and "__single__" in before_files:
                bsrc = before_files["__single__"]
            if bsrc:
                bls = bsrc.splitlines()
                cur_last_line = bls[-1] if bls else ""
                cur_base_line_set = set(bls)
            else:
                cur_last_line = ""
                cur_base_line_set = set()
            out.append(raw)
        elif raw.startswith("-") and not raw.startswith("--- ") and cur_last_line:
            if raw[1:] not in cur_base_line_set and raw.startswith("-" + cur_last_line + "+"):
                out.append("-" + cur_last_line)
                out.append(raw[1 + len(cur_last_line):])
            else:
                out.append(raw)
        else:
            out.append(raw)
    return "\n".join(out)


def _is_abstract_or_overload_func(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        name = ""
        if isinstance(dec, ast.Name):
            name = dec.id
        elif isinstance(dec, ast.Attribute):
            name = dec.attr
        elif isinstance(dec, ast.Call):
            if isinstance(dec.func, ast.Name):
                name = dec.func.id
            elif isinstance(dec.func, ast.Attribute):
                name = dec.func.attr
        if name in ("abstractmethod", "abstractproperty", "abstractclassmethod", "abstractstaticmethod", "overload"):
            return True
    return False


def _is_notimpl_raise(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Raise) and (
        (isinstance(stmt.exc, ast.Name) and stmt.exc.id == "NotImplementedError")
        or (isinstance(stmt.exc, ast.Call) and isinstance(stmt.exc.func, ast.Name) and stmt.exc.func.id == "NotImplementedError")
    )


def _py_func_stub_counts(src: str) -> tuple[int, int, int]:
    """Return `(n_funcs, n_stub_funcs, n_notimpl_funcs)` excluding abstract/overload methods."""
    import textwrap

    if not src.strip():
        return (0, 0, 0)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        try:
            tree = ast.parse(textwrap.dedent(src))
        except SyntaxError:
            return (0, 0, 0)
    n_funcs = 0
    n_stub_funcs = 0
    n_notimpl_funcs = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_abstract_or_overload_func(node):
                continue
            n_funcs += 1
            body = [
                s for s in node.body
                if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
            ]
            if not body:
                continue
            all_stub = all(
                isinstance(s, ast.Pass)
                or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis)
                or _is_notimpl_raise(s)
                for s in body
            )
            if all_stub:
                n_stub_funcs += 1
                if any(_is_notimpl_raise(s) for s in body):
                    n_notimpl_funcs += 1
    return (n_funcs, n_stub_funcs, n_notimpl_funcs)


def _is_starter_skeleton(bef_funcs: int, bef_stubs: int, bef_notimpl: int) -> bool:
    return bef_funcs > 0 and (
        bef_stubs * 2 >= bef_funcs
        or (bef_funcs <= 12 and bef_notimpl > 0)
    )


def _py_module_export_info(src: str) -> tuple[set[str], set[str], set[tuple[int, str, str]], bool]:
    """Collect `(all_exports, defined_exports, import_specs, has_dynamic_export)` for a Python module.

    - `all_exports`: defined symbols, `__all__` entries, and top-level imported names (including
      inside top-level `if`/`try`/`with`).
    - `defined_exports`: symbols actually defined/assigned in the module plus explicit `__all__`
      names (excludes bare imports so unused-import cleanup does not trigger false removals).
    - `import_specs`: `(level, module_str, imported_name)` across the module AST.
    """
    import textwrap

    if not src.strip():
        return (set(), set(), set(), False)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        try:
            tree = ast.parse(textwrap.dedent(src))
        except SyntaxError:
            return (set(), set(), set(), False)

    all_exports: set[str] = set()
    defined_exports: set[str] = set()
    import_specs: set[tuple[int, str, str]] = set()
    has_dynamic_export = False

    def _collect_dunder_all(val: ast.expr | None) -> None:
        if isinstance(val, (ast.List, ast.Tuple, ast.Set)):
            for elt in val.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    all_exports.add(elt.value)
                    defined_exports.add(elt.value)

    def _collect_stmts(stmts: list[ast.stmt]) -> None:
        nonlocal has_dynamic_export
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                all_exports.add(stmt.name)
                defined_exports.add(stmt.name)
                if stmt.name == "__getattr__":
                    has_dynamic_export = True
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        all_exports.add(t.id)
                        defined_exports.add(t.id)
                        if t.id == "__all__":
                            _collect_dunder_all(stmt.value)
                    elif isinstance(t, (ast.Tuple, ast.List)):
                        for elt in t.elts:
                            if isinstance(elt, ast.Name):
                                all_exports.add(elt.id)
                                defined_exports.add(elt.id)
                    elif (
                        isinstance(t, ast.Subscript)
                        and isinstance(t.value, ast.Call)
                        and isinstance(t.value.func, ast.Name)
                        and t.value.func.id == "globals"
                    ):
                        has_dynamic_export = True
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                all_exports.add(stmt.target.id)
                defined_exports.add(stmt.target.id)
                if stmt.target.id == "__all__":
                    _collect_dunder_all(stmt.value)
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name == "*":
                        has_dynamic_export = True
                    else:
                        all_exports.add(alias.asname or alias.name)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    all_exports.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(stmt, ast.If):
                _collect_stmts(stmt.body)
                _collect_stmts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _collect_stmts(stmt.body)
                _collect_stmts(stmt.orelse)
                _collect_stmts(stmt.finalbody)
                for h in stmt.handlers:
                    _collect_stmts(h.body)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _collect_stmts(stmt.body)

    _collect_stmts(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            lvl = int(node.level or 0)
            mod_s = str(node.module or "")
            if lvl > 0 or mod_s:
                for alias in node.names:
                    if alias.name != "*":
                        import_specs.add((lvl, mod_s, alias.name))
    return (all_exports, defined_exports, import_specs, has_dynamic_export)


def _resolve_py_import_target(
    importer_fn: str,
    level: int,
    mod_str: str,
    imp_name: str,
    known_files: set[str],
    unique_stem_map: dict[str, str],
) -> str | None:
    """Resolve a Python `ImportFrom` strictly by relative/package path, with unique-stem fallback."""
    if level > 0:
        parts = importer_fn.split("/")[:-1]
        up = level - 1
        if up > len(parts):
            return None
        base_parts = parts[: len(parts) - up] if up > 0 else parts
        base_dir = "/".join(base_parts)
        if mod_str:
            mod_rel = mod_str.replace(".", "/")
            rel_prefix = f"{base_dir}/{mod_rel}" if base_dir else mod_rel
            for cand in (f"{rel_prefix}.py", f"{rel_prefix}/__init__.py"):
                if cand in known_files:
                    return cand if cand != importer_fn else None
            return None
        # `from . import foo`
        sub_mod = f"{base_dir}/{imp_name}.py" if base_dir else f"{imp_name}.py"
        sub_pkg = f"{base_dir}/{imp_name}/__init__.py" if base_dir else f"{imp_name}/__init__.py"
        if sub_mod in known_files or sub_pkg in known_files:
            return None
        init_cand = f"{base_dir}/__init__.py" if base_dir else "__init__.py"
        if init_cand in known_files and init_cand != importer_fn:
            return init_cand
        return None

    if not mod_str:
        return None
    mod_path = mod_str.replace(".", "/")
    matches = [
        k for k in known_files
        if k != importer_fn
        and (
            k == f"{mod_path}.py"
            or k.endswith(f"/{mod_path}.py")
            or k == f"{mod_path}/__init__.py"
            or k.endswith(f"/{mod_path}/__init__.py")
        )
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return None
    fallback = unique_stem_map.get(mod_str.split(".")[-1])
    if fallback is not None and fallback != importer_fn:
        return fallback
    return None


def _check_js_ts_balance_v37(src: str) -> bool:
    """JS/TS delimiter balancer for attribution with nested `${...}` template literal support."""
    stack: list[str] = []
    pairs = {"}": "{", ")": "(", "]": "["}
    opens = {"{", "(", "["}
    closes = set(pairs.keys())
    regex_prev_chars = set("=(,[!&|?:;{}~^+-*%")
    regex_prev_words = {
        "return", "case", "throw", "typeof", "in", "of",
        "instanceof", "delete", "void", "yield", "await", "new",
    }
    # Stack of active template-literal brace depths; when stack len drops to saved depth on `}`, resume template string.
    tpl_expr_depths: list[int] = []
    prev_sig = ""
    prev_word = ""
    i = 0
    n = len(src)

    def _consume_template(pos: int) -> tuple[int, bool]:
        """Consume template literal chars from `pos`. Returns `(next_pos, entered_expr)`."""
        while pos < n:
            c = src[pos]
            if c == "\\":
                pos += 2
                continue
            if c == "`":
                return (pos + 1, False)
            if c == "$" and pos + 1 < n and src[pos + 1] == "{":
                return (pos + 2, True)
            pos += 1
        return (pos, False)

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch == "/" and nxt not in ("/", "*"):
            if prev_sig == "" or prev_sig in regex_prev_chars or prev_word in regex_prev_words:
                j = i + 1
                in_char_class = False
                closed = False
                while j < n and src[j] not in ("\n", "\r"):
                    cj = src[j]
                    if cj == "\\":
                        j += 2
                        continue
                    if cj == "[":
                        in_char_class = True
                    elif cj == "]":
                        in_char_class = False
                    elif cj == "/" and not in_char_class:
                        closed = True
                        j += 1
                        while j < n and src[j].isalpha():
                            j += 1
                        break
                    j += 1
                if closed:
                    i = j
                    prev_sig = "/"
                    prev_word = ""
                    continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            prev_sig = quote
            prev_word = ""
            continue
        if ch == "`":
            i, entered = _consume_template(i + 1)
            if entered:
                tpl_expr_depths.append(len(stack))
                stack.append("{")
                prev_sig = "{"
                prev_word = ""
            else:
                prev_sig = "`"
                prev_word = ""
            continue
        if ch in opens:
            stack.append(ch)
            prev_sig = ch
            prev_word = ""
        elif ch in closes:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
            if ch == "}" and tpl_expr_depths and len(stack) == tpl_expr_depths[-1]:
                tpl_expr_depths.pop()
                i, entered = _consume_template(i + 1)
                if entered:
                    tpl_expr_depths.append(len(stack))
                    stack.append("{")
                    prev_sig = "{"
                    prev_word = ""
                else:
                    prev_sig = "`"
                    prev_word = ""
                continue
            prev_sig = ch
            prev_word = ""
        elif ch.isalpha() or ch in ("_", "$"):
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in ("_", "$")):
                j += 1
            prev_word = src[i:j]
            prev_sig = src[j - 1]
            i = j
            continue
        elif not ch.isspace():
            prev_sig = ch
            prev_word = ""
        i += 1
    return len(stack) == 0 and len(tpl_expr_depths) == 0


_SPEC_CODE_FILE_EXTS = (".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".html", ".htm", ".css")


def extract_structured_violation_attribution(
    diff_text: str,
    current_code: str = "",
    spec_text: str = "",
    l1_gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract deterministic, pure-stdlib structured AST/DOM/Spec violation attributions.

    Does not modify `extract_code_delta_ast_telemetry` or `extract_code_spec_contract_telemetry`
    outputs, guaranteeing bit-exact `V3.5` neural parity.
    """
    from .v27_world_model import evaluate_orthogonal_l1_contract_gate

    has_full_ctx = bool((current_code or "").strip())
    parsed_bef = _parse_bundle_files(current_code) if has_full_ctx else {}
    repaired_diff = _split_noeol_concat_diff(diff_text or "", parsed_bef)
    l1 = l1_gate if l1_gate is not None else evaluate_orthogonal_l1_contract_gate(repaired_diff)
    before_files, after_files, min_new_starts, touched_files = _apply_unified_diff_to_bundle(
        current_code, repaired_diff
    )
    has_all_touched_ctx = has_full_ctx and all(
        (f in before_files) or min_new_starts.get(f, 1) <= 1
        for f in touched_files
    )

    violations: list[dict[str, Any]] = []
    violated_items: dict[str, Any] = {}

    def _add(code: str, severity: str, targets: list[str], directive: str) -> None:
        violations.append({
            "code": code,
            "severity": severity,
            "targets": list(targets),
            "directive": directive,
        })

    # 1. Orthogonal L1 hard-contract safety gate
    l1_flags = list(l1.get("flags") or [])
    if l1_flags:
        l1_sev = "critical" if bool(l1.get("hard_block")) else "high"
        violated_items["l1_flags"] = l1_flags
        _add(
            "L1_HARD_CONTRACT",
            l1_sev,
            l1_flags,
            f"Resolve L1 contract safety flag(s) ({', '.join(l1_flags)}) before committing the edit.",
        )

    all_keys = set(after_files.keys()) | set(before_files.keys()) | touched_files
    is_py = any(k.endswith(".py") for k in all_keys)
    is_fe = any(k.endswith(_FE_EXTS) for k in all_keys)

    # 2. Python multi-file AST & import/symbol integrity
    emitted_py_notimpl_stub = False
    if is_py:
        py_aft = {k: v for k, v in after_files.items() if k.endswith(".py")}
        py_bef = {k: v for k, v in before_files.items() if k.endswith(".py")}
        aft_st: dict[str, dict[str, Any]] = {}
        bef_st: dict[str, dict[str, Any]] = {}
        syn_files: list[str] = []
        for fn, src in py_bef.items():
            st = _py_ast_stats_for_file(src)
            if st is not None:
                bef_st[fn] = st
        for fn, src in py_aft.items():
            st = _py_ast_stats_for_file(src)
            if st is not None:
                aft_st[fn] = st
            elif fn in touched_files and src.strip() and (
                (fn in before_files and fn in bef_st)
                or (fn not in before_files and min_new_starts.get(fn, 1) <= 1)
            ):
                syn_files.append(fn)

        if syn_files:
            syn_sorted = sorted(syn_files)
            violated_items["py_syntax_error_files"] = syn_sorted
            _add(
                "PY_SYNTAX_ERROR",
                "critical",
                syn_sorted,
                f"Fix Python syntax error(s) in {', '.join(syn_sorted)} so every module parses cleanly with ast.parse.",
            )

        aft_exp_info = {fn: _py_module_export_info(py_aft[fn]) for fn in aft_st}
        bef_exp_info = {fn: _py_module_export_info(py_bef[fn]) for fn in bef_st}
        aft_stub_info = {fn: _py_func_stub_counts(py_aft[fn]) for fn in aft_st}
        bef_stub_info = {fn: _py_func_stub_counts(py_bef[fn]) for fn in bef_st}

        if has_full_ctx:
            known_py_files = set(aft_exp_info.keys()) | set(bef_exp_info.keys())
            stem_buckets: dict[str, list[str]] = {}
            for kf in known_py_files:
                if kf.endswith("/__init__.py"):
                    st_key = kf.rsplit("/", 2)[-2]
                elif kf == "__init__.py":
                    st_key = "__init__"
                else:
                    st_key = kf.rsplit("/", 1)[-1][:-3]
                stem_buckets.setdefault(st_key, []).append(kf)
            unique_stem_map = {st_k: v[0] for st_k, v in stem_buckets.items() if len(v) == 1}

            brk_imp: list[str] = []
            for fn, (_exps, _defs, imps, _is_dyn) in aft_exp_info.items():
                bef_fn_imps = bef_exp_info[fn][2] if fn in bef_exp_info else set()
                for lvl, mod_s, imp in imps:
                    target_fn = _resolve_py_import_target(fn, lvl, mod_s, imp, known_py_files, unique_stem_map)
                    if target_fn is None or target_fn == fn:
                        continue
                    if target_fn not in aft_exp_info:
                        if target_fn in bef_exp_info:
                            brk_imp.append(f"{fn}:{target_fn}.{imp}")
                        continue
                    aft_syms, _aft_defs, _aft_imps, aft_dyn = aft_exp_info[target_fn]
                    if aft_dyn or imp in aft_syms:
                        continue
                    is_regression = (
                        target_fn not in bef_exp_info
                        or imp in bef_exp_info[target_fn][0]
                        or (lvl, mod_s, imp) not in bef_fn_imps
                    )
                    if is_regression:
                        brk_imp.append(f"{fn}:{mod_s or '.'}.{imp}")
            if brk_imp:
                brk_sorted = sorted(set(brk_imp))
                violated_items["broken_local_imports"] = brk_sorted
                _add(
                    "PY_BROKEN_LOCAL_IMPORT",
                    "critical",
                    brk_sorted,
                    f"Restore missing local import target(s) ({', '.join(brk_sorted)}) across sibling Python modules.",
                )

            rem_syms: list[str] = []
            for fn, b_info in bef_exp_info.items():
                b_tracked = b_info[0] if fn.endswith("__init__.py") else b_info[1]
                if fn in aft_exp_info:
                    a_all = aft_exp_info[fn][0]
                    for sym in sorted(s for s in (b_tracked - a_all) if not s.startswith("_")):
                        rem_syms.append(f"{fn}:{sym}")
                elif fn in touched_files:
                    for sym in sorted(s for s in b_tracked if not s.startswith("_")):
                        rem_syms.append(f"{fn}:{sym}")
            if rem_syms:
                violated_items["removed_public_symbols"] = rem_syms
                _add(
                    "PY_REMOVED_PUBLIC_SYMBOL",
                    "high",
                    rem_syms,
                    f"Keep existing public symbol(s) intact ({', '.join(rem_syms)}).",
                )

        stub_files: list[str] = []
        has_notimpl_py = False
        for fn in sorted(touched_files):
            if fn in aft_st:
                _af, aft_stubs, aft_notimpl = aft_stub_info[fn]
                bef_funcs, bef_stubs, bef_notimpl = bef_stub_info.get(fn, (0, 0, 0))
                is_starter_skeleton = _is_starter_skeleton(bef_funcs, bef_stubs, bef_notimpl)
                bef_ast = bef_st.get(fn)
                new_pass_or_silent = (
                    (aft_st[fn]["n_pass_stub"] > (bef_ast["n_pass_stub"] if bef_ast else 0))
                    or (aft_st[fn]["n_silent_except"] > (bef_ast["n_silent_except"] if bef_ast else 0))
                )
                should_flag = (aft_stubs > 0 or new_pass_or_silent) and (
                    not has_full_ctx
                    or aft_stubs > bef_stubs
                    or aft_notimpl > bef_notimpl
                    or new_pass_or_silent
                    or (aft_stubs > 0 and is_starter_skeleton)
                )
                if should_flag and (has_full_ctx or min_new_starts.get(fn, 1) <= 1):
                    stub_files.append(fn)
                    if aft_notimpl > 0 and (not has_full_ctx or aft_notimpl > bef_notimpl or is_starter_skeleton):
                        has_notimpl_py = True
        if stub_files:
            violated_items["py_stub_or_silent_except_files"] = stub_files
            if has_notimpl_py:
                emitted_py_notimpl_stub = True
            _add(
                "PY_STUB_OR_SILENT_EXCEPT",
                "critical" if has_notimpl_py else "high",
                stub_files,
                f"Replace remaining pass/NotImplementedError stubs in {', '.join(stub_files)} with real logic.",
            )

    # 3. Frontend HTML/CSS/JS/TS structural & DOM binding integrity
    after_html = "\n".join(v for k, v in after_files.items() if k.endswith((".html", ".htm")))
    after_js = "\n".join(v for k, v in after_files.items() if k.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")))
    if after_html:
        js_in = "\n".join(re.findall(r"<script[^>]*>([\s\S]*?)</script>", after_html, re.I))
        if js_in.strip():
            after_js = f"{after_js}\n{js_in}"
    before_html = "\n".join(v for k, v in before_files.items() if k.endswith((".html", ".htm")))
    before_js = "\n".join(v for k, v in before_files.items() if k.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")))
    if before_html:
        js_in_b = "\n".join(re.findall(r"<script[^>]*>([\s\S]*?)</script>", before_html, re.I))
        if js_in_b.strip():
            before_js = f"{before_js}\n{js_in_b}"

    if is_fe:
        fe_aft = {k: v for k, v in after_files.items() if k.endswith(_FE_EXTS)}
        fe_bef = {k: v for k, v in before_files.items() if k.endswith(_FE_EXTS)}
        af = _fe_stats_for_bundle(fe_aft)
        bf = _fe_stats_for_bundle(fe_bef) if fe_bef else None
        has_html = any(k.endswith((".html", ".htm")) for k in fe_aft)
        min_fe_start = min((min_new_starts.get(f, 1) for f in touched_files if f.endswith(_FE_EXTS)), default=1)

        js_exts_fe = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
        if has_full_ctx or min_fe_start <= 1:
            unbal_files: list[str] = []
            for k, src_k in fe_aft.items():
                if k.endswith(js_exts_fe):
                    if not _check_js_ts_balance_v37(src_k):
                        is_full_k = (
                            (not has_full_ctx and min_new_starts.get(k, 1) <= 1)
                            or (k in fe_bef and _check_js_ts_balance_v37(fe_bef[k]))
                            or (k not in fe_bef and min_new_starts.get(k, 1) <= 1)
                        )
                        if is_full_k:
                            unbal_files.append(k)
                elif k.endswith((".html", ".htm")):
                    inl = "\n".join(re.findall(r"<script[^>]*>([\s\S]*?)</script>", src_k, re.I))
                    if inl.strip() and not _check_js_ts_balance_v37(inl):
                        bef_inl = "\n".join(re.findall(r"<script[^>]*>([\s\S]*?)</script>", fe_bef.get(k, ""), re.I))
                        is_full_h = (
                            (not has_full_ctx and min_new_starts.get(k, 1) <= 1)
                            or (k in fe_bef and _check_js_ts_balance_v37(bef_inl))
                            or (k not in fe_bef and min_new_starts.get(k, 1) <= 1)
                        )
                        if is_full_h:
                            unbal_files.append(k)
            if unbal_files:
                _add(
                    "FE_JS_UNBALANCED",
                    "critical",
                    sorted(unbal_files),
                    "Fix unbalanced JavaScript/TypeScript braces, parentheses, or brackets so all scripts parse cleanly.",
                )
        if has_full_ctx:
            css_wiped = bool(bf and bf["n_css_rules"] >= 2 and af["n_css_rules"] == 0)
            if af["css_unbalanced"] or css_wiped:
                _add(
                    "FE_CSS_UNBALANCED_OR_WIPED",
                    "critical" if af["css_unbalanced"] else "high",
                    sorted(k for k in fe_aft if k.endswith((".css", ".html", ".htm"))),
                    "Restore balanced CSS braces and preserve existing stylesheet rules." if af["css_unbalanced"] else "Preserve existing stylesheet rules instead of removing all CSS.",
                )
            if af["broken_links"] > 0:
                bundle_keys = {k.rsplit("/", 1)[-1] for k in after_files}
                local_refs = [
                    ref.split("?", 1)[0].split("#", 1)[0].lstrip("./").rsplit("/", 1)[-1]
                    for ref in (
                        re.findall(r'<script[^>]+src\s*=\s*["\']([^"\']+)["\']', after_html, re.I)
                        + re.findall(r'<link[^>]+href\s*=\s*["\']([^"\']+\.css[^"\']*)["\']', after_html, re.I)
                    )
                    if not ref.startswith(("http://", "https://", "//", "data:"))
                ]
                brk_links = sorted({r for r in local_refs if r and r not in bundle_keys})
                if brk_links:
                    violated_items["broken_local_links"] = brk_links
                    _add(
                        "FE_BROKEN_LOCAL_LINK",
                        "critical",
                        brk_links,
                        f"Fix broken local <script>/<link> reference(s) ({', '.join(brk_links)}) to match files in the bundle.",
                    )
            if has_html and af["dangling_ids"] > 0:
                js_dyn_ids = set(re.findall(r'\bid\s*=\s*["\']([A-Za-z_][\w-]*)["\']', after_js)) | set(
                    re.findall(r'\.id\s*=\s*["\']([A-Za-z_][\w-]*)["\']', after_js)
                )
                js_id_refs = set(re.findall(r'getElementById\(\s*["\']([A-Za-z_][\w-]*)["\']\s*\)', after_js)) | set(
                    re.findall(r'querySelector(?:All)?\(\s*["\']#([A-Za-z_][\w-]*)["\']\s*\)', after_js)
                )
                dangling = sorted(js_id_refs - (af["html_ids"] | js_dyn_ids))
                if dangling:
                    violated_items["dangling_dom_ids"] = dangling
                    _add(
                        "FE_DANGLING_DOM_ID",
                        "high",
                        dangling,
                        f"Ensure DOM element ID(s) referenced in JS exist in index.html ({', '.join('#' + x for x in dangling)}).",
                    )
            if bf and bf["html_ids"]:
                rem_ids = sorted(bf["html_ids"] - af["html_ids"])
                if rem_ids:
                    violated_items["removed_html_ids"] = rem_ids
                    _add(
                        "FE_REMOVED_HTML_ID",
                        "high",
                        rem_ids,
                        f"Restore removed HTML element ID(s): {', '.join('#' + x for x in rem_ids)}.",
                    )
            fe_script_targets = (
                sorted(k for k in fe_aft if k.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")))
                or sorted(fe_aft.keys())
            )
            if has_all_touched_ctx and has_html and af["n_listeners"] == 0:
                _add(
                    "FE_ZERO_EVENT_LISTENERS",
                    "high",
                    fe_script_targets,
                    "Attach interactive event listener(s) via addEventListener (or handler attributes) so controls respond to user actions.",
                )
            if has_all_touched_ctx and has_html and len(_ATTR_JS_DOM_MUTATION_RE.findall(after_js)) == 0:
                _add(
                    "FE_ZERO_DOM_MUTATIONS",
                    "high",
                    fe_script_targets,
                    "Update DOM state (textContent/innerHTML/classList/hidden/disabled/appendChild/setAttribute) inside event handlers.",
                )
            if bf and bf["js_exports"]:
                rem_exp = sorted(bf["js_exports"] - af["js_exports"])
                if rem_exp:
                    violated_items["removed_js_exports"] = rem_exp
                    _add(
                        "FE_REMOVED_JS_EXPORT",
                        "high",
                        rem_exp,
                        f"Keep existing JS export(s) intact: {', '.join(rem_exp)}.",
                    )
        if has_full_ctx or min_fe_start <= 1:
            aft_js_stubs = len(_ATTR_JS_TODO_STUB_RE.findall(after_js))
            bef_js_stubs = len(_ATTR_JS_TODO_STUB_RE.findall(before_js)) if has_full_ctx else 0
            fe_stub_flag = (
                aft_js_stubs > bef_js_stubs
                if has_full_ctx
                else aft_js_stubs > 0
            )
            if fe_stub_flag:
                _add(
                    "FE_STUB_OR_SILENT_CATCH",
                    "high",
                    sorted(k for k in fe_aft if k.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".html", ".htm"))),
                    "Remove comment TODO or not-implemented stubs and complete the implementation.",
                )

    # 4. Spec/Contract violations (requires full pre-edit context and non-empty spec_text)
    if (spec_text or "").strip() and has_full_ctx:
        contracts = _extract_spec_contracts(spec_text)
        after_all = "\n".join(after_files.values())
        spec_files = [
            f for f in contracts["files"]
            if f.lower() not in _FRAMEWORK_DOT_JS
            and f.lower().endswith(_SPEC_CODE_FILE_EXTS)
            and not f.lower().endswith((".d.ts", ".min.js"))
            and ".test." not in f.lower()
            and ".spec." not in f.lower()
            and not f.lower().startswith(("dist/", "build/"))
        ]
        if "__single__" not in after_files and spec_files:
            nkeys = {k.rsplit("/", 1)[-1] for k in after_files}
            bkeys = {k.rsplit("/", 1)[-1] for k in before_files}
            is_partial_multidir = any("/" in k for k in before_files)
            miss_files = sorted(
                f for f in spec_files
                if f.rsplit("/", 1)[-1] not in nkeys
                and (not is_partial_multidir or f.rsplit("/", 1)[-1] in bkeys)
            )
            if miss_files:
                violated_items["spec_missing_files"] = miss_files
                _add(
                    "SPEC_MISSING_FILE",
                    "high",
                    miss_files,
                    f"Include required file(s) from the specification: {', '.join(miss_files)}.",
                )
        if has_all_touched_ctx:
            miss_syms = sorted(
                s for s in contracts["symbols"]
                if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(s)}(?![A-Za-z0-9_])", after_all)
            )
            if miss_syms:
                violated_items["spec_missing_symbols"] = miss_syms
                _add(
                    "SPEC_MISSING_SYMBOL",
                    "high",
                    miss_syms,
                    f"Implement or preserve required symbol(s) from the specification: {', '.join(miss_syms)}.",
                )
            pos_spec = re.sub(
                r"\b(?:do\s+not|don't|must\s+not|never|without)\s+(?:raise|raising|throw|throwing)\b[^.;\n]*",
                "",
                spec_text,
                flags=re.I,
            )
            pos_req_err = bool(
                contracts["exceptions"]
                or re.search(r"\b(?:raise|raises|throw|throws)\b", pos_spec, re.I)
            )
            stripped_notimpl = re.sub(r"\braise\s+NotImplementedError\b[^\n]*", "", after_all)
            if is_py:
                py_sub_results = [
                    _py_has_runtime_subscript(re.sub(r"\braise\s+NotImplementedError\b[^\n]*", "", v))
                    for k, v in after_files.items()
                    if k.endswith(".py")
                ]
                if any(r is True for r in py_sub_results):
                    has_native_keyerr = True
                elif any(r is None for r in py_sub_results):
                    fallback_lines = "\n".join(
                        ln for ln in stripped_notimpl.splitlines()
                        if not re.match(r"^\s*(?:async\s+)?def\s+", ln) and "->" not in ln
                    )
                    has_native_keyerr = bool(re.search(r"\[[^\]]+\]", fallback_lines))
                else:
                    has_native_keyerr = False
            else:
                has_native_keyerr = bool(re.search(r"\[[^\]]+\]", stripped_notimpl))
            miss_excs = sorted(
                e for e in contracts["exceptions"]
                if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(e)}(?![A-Za-z0-9_])", after_all)
                and not (e == "KeyError" and has_native_keyerr)
            )
            raise_deficit = bool(
                pos_req_err
                and not re.search(r"\b(?:raise|throw)\b", stripped_notimpl)
                and not ("KeyError" in contracts["exceptions"] and has_native_keyerr)
            )
            if miss_excs or raise_deficit:
                exc_targets = list(miss_excs) if miss_excs else ["raise/throw"]
                if miss_excs:
                    violated_items["spec_missing_exceptions"] = miss_excs
                if raise_deficit:
                    violated_items["spec_raise_deficit"] = True
                _add(
                    "SPEC_MISSING_ERROR_GUARD",
                    "high",
                    exc_targets,
                    f"Add explicit error guard(s) raising/throwing {', '.join(exc_targets)} as specified.",
                )
            if after_html and contracts["ids"]:
                miss_ih = sorted(it for it in contracts["ids"] if it not in after_html)
                if miss_ih:
                    violated_items["spec_missing_html_ids"] = miss_ih
                    _add(
                        "SPEC_MISSING_HTML_ID",
                        "high",
                        miss_ih,
                        f"Add or preserve required HTML element ID(s): {', '.join('#' + x for x in miss_ih)}.",
                    )
        bef_js_ids = [it for it in contracts["ids"] if it in before_js] if before_js else []
        if bef_js_ids:
            miss_ij = sorted(it for it in bef_js_ids if it not in after_js)
            if miss_ij:
                violated_items["spec_dropped_js_ids"] = miss_ij
                _add(
                    "SPEC_DROPPED_JS_ID_BINDING",
                    "high",
                    miss_ij,
                    f"Keep JS wiring for existing spec element ID(s): {', '.join('#' + x for x in miss_ij)}.",
                )
        after_all_low = after_all.lower()

        def _data_attr_present(attr_name: str) -> bool:
            if attr_name.lower() in after_all_low:
                return True
            parts = attr_name[5:].split("-") if attr_name.lower().startswith("data-") else attr_name.split("-")
            if parts:
                camel = parts[0] + "".join(p.capitalize() for p in parts[1:])
                if (
                    f"dataset.{camel}" in after_js
                    or f"dataset['{camel}']" in after_js
                    or f'dataset["{camel}"]' in after_js
                ):
                    return True
            return False

        if has_all_touched_ctx:
            miss_data = sorted(
                d for d in contracts["data_attrs"]
                if d.lower() not in _PROSE_DATA_ATTRS and not _data_attr_present(d)
            )
            if miss_data:
                violated_items["spec_missing_data_attrs"] = miss_data
                _add(
                    "SPEC_MISSING_DATA_ATTR",
                    "high",
                    miss_data,
                    f"Include required data-* attribute(s) from the specification: {', '.join(miss_data)}.",
                )
        unfulfilled_py_notimpl = False
        if is_py and not emitted_py_notimpl_stub:
            for fn, fsrc in after_files.items():
                if not fn.endswith(".py"):
                    continue
                _af, _astub, aft_ni = _py_func_stub_counts(fsrc)
                if aft_ni <= 0:
                    continue
                bef_f, bef_s, bef_ni = _py_func_stub_counts(before_files.get(fn, ""))
                if not has_full_ctx or aft_ni > bef_ni or _is_starter_skeleton(bef_f, bef_s, bef_ni):
                    unfulfilled_py_notimpl = True
                    break
        non_py_notimpl = (not is_py) and bool(re.search(r"\bNotImplementedError\b", after_all))
        if not emitted_py_notimpl_stub and (unfulfilled_py_notimpl or non_py_notimpl):
            _add(
                "SPEC_UNFULFILLED_STUB",
                "critical",
                ["NotImplementedError"],
                "Replace every remaining NotImplementedError stub with complete implementation code.",
            )

    n_violations = len(violations)
    n_critical = sum(1 for v in violations if v["severity"] == "critical")
    severity = "critical" if n_critical > 0 else ("high" if n_violations > 0 else "none")
    base_attr_risk = 0.88 if n_critical > 0 else 0.0
    attribution_risk = round(float(max(float(l1.get("l1_penalty") or 0.0), base_attr_risk)), 4)
    violation_codes = [v["code"] for v in violations]
    repair_directives = [v["directive"] for v in violations]
    repair_prompt = (
        "\n".join(f"- [{v['code']}] {v['directive']}" for v in violations)
        if violations
        else ""
    )
    return {
        "n_violations": n_violations,
        "n_critical": n_critical,
        "severity": severity,
        "attribution_risk": attribution_risk,
        "violation_codes": violation_codes,
        "violated_items": violated_items,
        "violations": violations,
        "repair_directives": repair_directives,
        "repair_prompt": repair_prompt,
    }


def compute_style_bytes_removed_ratio(diff_text: str) -> float:
    """Compute fraction of removed diff bytes that belong to <style> / CSS rules (pure structural metric)."""
    rem_total = 0
    rem_style = 0
    in_del_style = False
    for raw in (diff_text or "").splitlines():
        if raw.startswith("@@") or raw.startswith("+++") or raw.startswith("---") or raw.startswith("diff --git") or raw.startswith("index "):
            continue
        if raw.startswith("-"):
            line = raw[1:]
            low = line.lower()
            n_bytes = len(line.encode("utf-8", errors="ignore")) + 1
            rem_total += n_bytes
            if "<style" in low:
                in_del_style = True
            if in_del_style or _CSS_PROP_RE.search(low) or ("stylesheet" in low and "<link" in low):
                rem_style += n_bytes
            if "</style" in low:
                in_del_style = False
    if rem_total == 0:
        return 0.0
    return float(min(1.0, rem_style / rem_total))


def _update_style_block_depth(text: str, del_depth: int, add_depth: int) -> tuple[int, int]:
    """Track net open <style> tag depth separately for deleted (-) and added (+) diff lines."""
    for raw in text.splitlines():
        if raw.startswith("---") or raw.startswith("+++"):
            continue
        if raw.startswith("-"):
            low = raw[1:].lower()
            del_depth += low.count("<style") - low.count("</style")
            if del_depth < 0:
                del_depth = 0
        elif raw.startswith("+"):
            low = raw[1:].lower()
            add_depth += low.count("<style") - low.count("</style")
            if add_depth < 0:
                add_depth = 0
    return del_depth, add_depth


def split_diff_into_multi_hunks(diff_text: str, max_hunks: int = 12, chunk_chars: int = 700) -> list[str]:
    """Split arbitrarily large diffs on @@ boundaries and slice uniformly across head/mid/tail."""
    txt = (diff_text or "").strip()
    if not txt:
        return []
    matches = list(_HUNK_HDR_RE.finditer(txt))
    raw_hunks: list[str] = []
    if not matches:
        raw_hunks = [txt]
    else:
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(txt)
            seg = txt[start:end].strip()
            if seg:
                raw_hunks.append(seg)

    slices: list[str] = []
    for seg in raw_hunks:
        if len(seg) <= chunk_chars:
            slices.append(seg)
        else:
            # Preserve the @@ header (and active <style> block tag!) on sliced chunks of large inline hunks
            nl = seg.find("\n")
            hdr = seg[: nl + 1] if nl != -1 else ""
            body = seg[nl + 1 :] if nl != -1 else seg
            del_depth = 0
            add_depth = 0
            pos = 0
            while pos < len(body):
                tag_prefix = ""
                if del_depth > 0 and add_depth == 0:
                    tag_prefix = "[-<style> deleted]\n"
                elif add_depth > 0 and del_depth == 0:
                    tag_prefix = "[+<style> added]\n"
                step = max(200, chunk_chars - len(hdr) - len(tag_prefix))
                end = min(len(body), pos + step)
                if end < len(body):
                    nl_cut = body.rfind("\n", pos + 200, end)
                    if nl_cut != -1:
                        end = nl_cut + 1
                chunk = body[pos:end]
                chunk_low = chunk.lower()
                eff_prefix = ""
                if tag_prefix == "[-<style> deleted]\n" and "-<style" not in chunk_low and "</style" not in chunk_low:
                    eff_prefix = tag_prefix
                elif tag_prefix == "[+<style> added]\n" and "+<style" not in chunk_low and "</style" not in chunk_low:
                    eff_prefix = tag_prefix
                part = (hdr + eff_prefix + chunk).strip()
                if part:
                    slices.append(part)
                del_depth, add_depth = _update_style_block_depth(chunk, del_depth, add_depth)
                pos = end

    if len(slices) <= max_hunks:
        return slices
    idxs = np.linspace(0, len(slices) - 1, num=max_hunks, dtype=int)
    seen: list[int] = []
    for idx in idxs.tolist():
        if idx not in seen:
            seen.append(idx)
    return [slices[i] for i in seen]


@torch.no_grad()
def encode_clip_spatial_and_global(
    clip_model: Any,
    processor: Any,
    images: list[Image.Image],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract CLIP ViT-B/32 `50x768` spatial patch grid ([CLS] + 7x7) and `512` global embeddings."""
    patch_parts: list[np.ndarray] = []
    global_parts: list[np.ndarray] = []
    is_cuda = device.type == "cuda"
    for s in range(0, len(images), batch_size):
        batch = images[s : s + batch_size]
        inputs = processor(images=batch, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        if is_cuda:
            pixel_values = pixel_values.to(torch.float16)
        vout = clip_model.vision_model(pixel_values=pixel_values)
        patches = F.normalize(vout.last_hidden_state.float(), dim=-1)  # (B, 50, 768)
        proj = clip_model.visual_projection(vout.pooler_output)
        g_emb = F.normalize(proj.float(), dim=-1)  # (B, 512)
        patch_parts.append(patches.cpu().numpy().astype(np.float32))
        global_parts.append(g_emb.cpu().numpy().astype(np.float32))
    return np.concatenate(patch_parts, axis=0), np.concatenate(global_parts, axis=0)


@dataclass
class SpatialHunkJEPAConfig:
    patch_dim: int = 768
    global_dim: int = 512
    n_patches: int = 50
    hunk_dim: int = 768
    max_hunks: int = 12
    topo_dim: int = TOPO_DIM
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 4
    dropout: float = 0.08
    ema_tau_start: float = 0.985
    ema_tau_end: float = 0.998
    sigreg_weight: float = 0.25
    global_align_weight: float = 0.60
    # V2.6 opt-in upgrades (all default False/0.0 for 100% backward compatibility with V2/V2.5 checkpoints)
    use_topk_max_pool: bool = False
    topk_patches: int = 8
    use_step_emb: bool = False
    max_rollout_steps: int = 4
    centered_patch_sigreg: bool = False
    delta_sigreg_weight: float = 0.0
    hard_patch_weight: float = 0.0
    pushforward_prob: float = 0.0


class _SpatialCrossAttnBlock(nn.Module):
    """Pre-LN Spatial Self-Attention (50 patches) -> Cross-Attention to Multi-Hunk Action Tokens -> FFN."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.ln_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_cross_q = nn.LayerNorm(d_model)
        self.ln_cross_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        action_kv: torch.Tensor,
        action_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xs = self.ln_self(x)
        sa_out, _ = self.self_attn(xs, xs, xs, need_weights=False)
        x = x + sa_out

        xq = self.ln_cross_q(x)
        akv = self.ln_cross_kv(action_kv)
        ca_out, _ = self.cross_attn(xq, akv, akv, key_padding_mask=action_key_padding_mask, need_weights=False)
        x = x + ca_out

        x = x + self.ffn(self.ln_ffn(x))
        return x


class SpatialHunkTrueJEPAV2(nn.Module):
    """Spatial 7x7 + Zero-Truncation Multi-Hunk Pure Self-Supervised Latent JEPA."""

    def __init__(self, cfg: SpatialHunkJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        self.context_patch_enc = nn.Sequential(
            nn.LayerNorm(cfg.patch_dim),
            nn.Linear(cfg.patch_dim, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.target_patch_enc = copy.deepcopy(self.context_patch_enc)
        for p in self.target_patch_enc.parameters():
            p.requires_grad_(False)

        self.spatial_pos_emb = nn.Parameter(torch.randn(1, cfg.n_patches, D) * 0.02)
        self.hunk_pos_emb = nn.Parameter(torch.randn(1, cfg.max_hunks + 1, D) * 0.02)

        self.hunk_enc = nn.Sequential(
            nn.LayerNorm(cfg.hunk_dim),
            nn.Linear(cfg.hunk_dim, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.topo_enc = nn.Sequential(
            nn.LayerNorm(cfg.topo_dim),
            nn.Linear(cfg.topo_dim, D),
            nn.GELU(),
            nn.Linear(D, D),
        )

        self.blocks = nn.ModuleList([_SpatialCrossAttnBlock(D, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)])
        self.delta_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
        )
        self.action_gate = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.Sigmoid(),
        )
        g_in_mult = 6 if cfg.use_topk_max_pool else 4
        self.global_delta_head = nn.Sequential(
            nn.LayerNorm(D * g_in_mult),
            nn.Linear(D * g_in_mult, D),
            nn.GELU(),
            nn.Linear(D, cfg.global_dim),
        )
        if cfg.use_step_emb:
            self.step_emb = nn.Embedding(max(1, int(cfg.max_rollout_steps)), D)
            nn.init.zeros_(self.step_emb.weight)
        else:
            self.step_emb = None

    @torch.no_grad()
    def update_ema(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        tau = self.cfg.ema_tau_start + (self.cfg.ema_tau_end - self.cfg.ema_tau_start) * p
        for p_src, p_tgt in zip(self.context_patch_enc.parameters(), self.target_patch_enc.parameters()):
            p_tgt.data.mul_(tau).add_(p_src.data, alpha=1.0 - tau)
        return tau

    def _encode_actions(
        self,
        hunks: torch.Tensor,      # (B, M, 768)
        hunk_mask: torch.Tensor,  # (B, M) bool, True = valid hunk
        topo: torch.Tensor,       # (B, TOPO_DIM)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, _ = hunks.shape
        t_tok = self.topo_enc(topo).unsqueeze(1)  # (B, 1, D)
        h_tok = self.hunk_enc(hunks)              # (B, M, D)
        act_tokens = torch.cat([t_tok, h_tok], dim=1) + self.hunk_pos_emb[:, : M + 1, :]  # (B, M+1, D)

        # MultiheadAttention key_padding_mask expects True where ignored; token 0 (topo) is always valid.
        topo_valid = torch.zeros((B, 1), dtype=torch.bool, device=hunks.device)
        kpm = torch.cat([topo_valid, ~hunk_mask.bool()], dim=1)  # (B, M+1)

        # Constant 50/50 split between zero-truncation topology and valid hunk summary
        # (prevents 12-hunk diffs from diluting the structural topology signal!)
        hm_f = hunk_mask.float()
        h_mean = (h_tok * hm_f.unsqueeze(-1)).sum(dim=1) / hm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        act_summary = 0.5 * t_tok.squeeze(1) + 0.5 * h_mean  # (B, D)
        return act_tokens, kpm, act_summary

    def encode_context(self, p0: torch.Tensor) -> torch.Tensor:
        """Encode raw CLIP spatial patch grid `(B, 50, 768)` into latent tokens `(B, 50, D)`."""
        return self.context_patch_enc(p0)

    def forward_step_latent(
        self,
        z_cur: torch.Tensor,         # (B, 50, D)
        s_cur_global: torch.Tensor,  # (B, 512)
        hunks: torch.Tensor,         # (B, M, 768)
        hunk_mask: torch.Tensor,     # (B, M) bool
        topo: torch.Tensor,          # (B, 24)
        step_idx: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Single closed-loop latent dynamics step `z_cur -> z_hat_next` (never touches raw target pixels)."""
        h = z_cur + self.spatial_pos_emb
        act_tokens, kpm, act_summary = self._encode_actions(hunks, hunk_mask, topo)
        if self.step_emb is not None:
            k_clamp = max(0, min(int(step_idx), int(self.cfg.max_rollout_steps) - 1))
            se = self.step_emb.weight[k_clamp].view(1, 1, -1)
            h = h + se
            act_summary = act_summary + se.squeeze(1)

        for blk in self.blocks:
            h = blk(h, act_tokens, action_key_padding_mask=kpm)

        raw_delta = self.delta_head(h)  # (B, 50, D)
        gate = self.action_gate(act_summary).unsqueeze(1)  # (B, 1, D)
        delta = raw_delta * (0.25 + 1.5 * gate)
        z_hat_next = z_cur + delta

        patch_d = delta[:, 1:, :]  # (B, 49, D)
        patch_mean_delta = patch_d.mean(dim=1)  # (B, D)
        if self.cfg.use_topk_max_pool:
            patch_norms = patch_d.norm(dim=-1)  # (B, 49)
            k_top = max(1, min(int(self.cfg.topk_patches), patch_d.shape[1]))
            top_idx = torch.topk(patch_norms, k=k_top, dim=1).indices  # (B, k)
            top_exp = top_idx.unsqueeze(-1).expand(-1, -1, patch_d.shape[-1])
            patch_topk_delta = torch.gather(patch_d, dim=1, index=top_exp).mean(dim=1)  # (B, D)
            max_idx = patch_norms.argmax(dim=1, keepdim=True).unsqueeze(-1).expand(-1, 1, patch_d.shape[-1])
            patch_max_delta = torch.gather(patch_d, dim=1, index=max_idx).squeeze(1)  # (B, D)
            g_in = torch.cat(
                [delta[:, 0, :], patch_mean_delta, patch_topk_delta, patch_max_delta, z_hat_next[:, 0, :], act_summary],
                dim=-1,
            )
        else:
            g_in = torch.cat([delta[:, 0, :], patch_mean_delta, z_hat_next[:, 0, :], act_summary], dim=-1)
        s_hat_global = F.normalize(s_cur_global + self.global_delta_head(g_in), dim=-1)

        patch_delta_7x7 = patch_d.norm(dim=-1).reshape(z_cur.shape[0], 7, 7)
        delta_norm = delta.norm(dim=-1).mean(dim=-1)
        return {
            "z_hat_next": z_hat_next,
            "s_hat_global": s_hat_global,
            "patch_delta_7x7": patch_delta_7x7,
            "delta_norm": delta_norm,
            "delta_tokens": delta,
        }

    def forward_imagine(
        self,
        p0: torch.Tensor,         # (B, 50, 768)
        s0_global: torch.Tensor,  # (B, 512)
        hunks: torch.Tensor,      # (B, M, 768)
        hunk_mask: torch.Tensor,  # (B, M) bool
        topo: torch.Tensor,       # (B, 24)
    ) -> dict[str, torch.Tensor]:
        z_ctx = self.encode_context(p0)  # (B, 50, D)
        step = self.forward_step_latent(z_ctx, s0_global, hunks, hunk_mask, topo)
        step["z_ctx"] = z_ctx
        return step

    def rollout_latent(
        self,
        p0: torch.Tensor,             # (B, 50, 768)
        s0_global: torch.Tensor,      # (B, 512)
        hunks_seq: torch.Tensor,      # (B, H, M, 768)
        hunk_mask_seq: torch.Tensor,  # (B, H, M) bool
        topo_seq: torch.Tensor,       # (B, H, TOPO_DIM)
        *,
        pushforward_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Pure closed-loop multi-step latent rollout: z_0 -> z_hat_1 -> ... -> z_hat_H (no intermediate peeking)."""
        H = int(hunks_seq.shape[1])
        z_0 = self.encode_context(p0)
        z_cur = z_0
        s_cur = s0_global
        z_preds: list[torch.Tensor] = []
        s_preds: list[torch.Tensor] = []
        deltas_7x7: list[torch.Tensor] = []
        delta_norms: list[torch.Tensor] = []
        delta_toks: list[torch.Tensor] = []
        pf = float(pushforward_prob)
        for k in range(H):
            # Brandstetter et al. (ICLR 2022) Pushforward Trick: detach prefix state on training rollouts
            # so multi-step BPTT does not damp single-step delta magnitude.
            if k > 0 and self.training and pf > 0.0:
                if pf >= 1.0:
                    z_in = z_cur.detach()
                    s_in = s_cur.detach()
                else:
                    det_mask = (torch.rand((z_cur.shape[0],), device=z_cur.device) < pf).float()
                    m3 = det_mask.view(-1, 1, 1)
                    m2 = det_mask.view(-1, 1)
                    z_in = m3 * z_cur.detach() + (1.0 - m3) * z_cur
                    s_in = m2 * s_cur.detach() + (1.0 - m2) * s_cur
            else:
                z_in = z_cur
                s_in = s_cur
            step = self.forward_step_latent(
                z_in,
                s_in,
                hunks_seq[:, k],
                hunk_mask_seq[:, k],
                topo_seq[:, k],
                step_idx=k,
            )
            z_next = step["z_hat_next"]
            s_next = step["s_hat_global"]
            z_preds.append(z_next)
            s_preds.append(s_next)
            deltas_7x7.append(step["patch_delta_7x7"])
            delta_norms.append(step["delta_norm"])
            delta_toks.append(step["delta_tokens"])
            z_cur = z_next
            s_cur = s_next
        return {
            "z_0": z_0,
            "z_preds": torch.stack(z_preds, dim=1),            # (B, H, 50, D)
            "s_preds": torch.stack(s_preds, dim=1),            # (B, H, 512)
            "patch_deltas_7x7": torch.stack(deltas_7x7, dim=1),  # (B, H, 7, 7)
            "delta_norms": torch.stack(delta_norms, dim=1),    # (B, H)
            "delta_tokens": torch.stack(delta_toks, dim=1),    # (B, H, 50, D)
        }

    def compute_rollout_loss(
        self,
        p0: torch.Tensor,                 # (B, 50, 768)
        s0_global: torch.Tensor,          # (B, 512)
        hunks_seq: torch.Tensor,          # (B, H, M, 768)
        hunk_mask_seq: torch.Tensor,      # (B, H, M) bool
        topo_seq: torch.Tensor,           # (B, H, TOPO_DIM)
        p_tgts: torch.Tensor,             # (B, H, 50, 768)
        s_tgts_global: torch.Tensor,      # (B, H, 512)
        step_mask: torch.Tensor | None = None,  # (B, H) float/bool
        horizon_weights: tuple[float, ...] = (1.0, 0.7, 0.5),
    ) -> dict[str, Any]:
        """100% pure self-supervised closed-loop multi-step JEPA loss (ZERO supervised risk/bug labels)."""
        B, H = int(p_tgts.shape[0]), int(p_tgts.shape[1])
        out = self.rollout_latent(
            p0,
            s0_global,
            hunks_seq,
            hunk_mask_seq,
            topo_seq,
            pushforward_prob=self.cfg.pushforward_prob,
        )
        with torch.no_grad():
            z_tgts = self.target_patch_enc(p_tgts.reshape(B * H, p_tgts.shape[2], p_tgts.shape[3])).reshape(
                B, H, p_tgts.shape[2], -1
            )

        if step_mask is None:
            mask_f = torch.ones((B, H), device=p0.device, dtype=torch.float32)
        else:
            mask_f = step_mask.float()

        w_list = [horizon_weights[k] if k < len(horizon_weights) else horizon_weights[-1] for k in range(H)]
        hw = torch.tensor(w_list, device=p0.device, dtype=torch.float32).unsqueeze(0)  # (1, H)
        weights = mask_f * hw
        w_denom = weights.sum().clamp(min=1e-6)

        z_hat_n = F.normalize(out["z_preds"].float(), dim=-1)
        z_tgt_n = F.normalize(z_tgts.float(), dim=-1)
        per_step_l1 = F.smooth_l1_loss(z_hat_n, z_tgt_n, reduction="none").mean(dim=(-1, -2))  # (B, H)
        per_step_cos = 1.0 - (z_hat_n * z_tgt_n).sum(dim=-1).mean(dim=-1)                      # (B, H)
        patch_jepa_loss = ((per_step_l1 + 0.5 * per_step_cos) * weights).sum() / w_denom

        # Optional V2.6 Hard-Patch Top-k auxiliary loss (prevents localized CSS collapses from washing out)
        hard_patch_loss = torch.tensor(0.0, device=p0.device, dtype=torch.float32)
        if self.cfg.hard_patch_weight > 0.0:
            per_patch_err = 1.0 - (z_hat_n[:, :, 1:, :] * z_tgt_n[:, :, 1:, :]).sum(dim=-1)  # (B, H, 49)
            k_hard = max(1, min(int(self.cfg.topk_patches), per_patch_err.shape[-1]))
            topk_err = torch.topk(per_patch_err, k=k_hard, dim=-1).values.mean(dim=-1)  # (B, H)
            hard_patch_loss = (topk_err * weights).sum() / w_denom

        s_hat_g = out["s_preds"].float()
        s_tgt_g = F.normalize(s_tgts_global.float(), dim=-1)
        per_step_gcos = 1.0 - (s_hat_g * s_tgt_g).sum(dim=-1)                                  # (B, H)
        per_step_gl1 = F.smooth_l1_loss(s_hat_g, s_tgt_g, reduction="none").mean(dim=-1)       # (B, H)
        global_align_loss = ((per_step_gcos + 0.5 * per_step_gl1) * weights).sum() / w_denom

        # FP32 SIGReg anti-collapse: when centered_patch_sigreg=True, regularize BOTH raw tokens
        # (protects global DC/CLS rank) AND per-image centered patches (breaks theme DC monopoly).
        d_mod = out["z_0"].shape[-1]
        z0_reg = out["z_0"].float()
        valid_steps = mask_f > 0.5
        zp_reg = out["z_preds"][valid_steps].float() if valid_steps.any() else out["z_preds"][:, 0].float()
        sig_ctx_raw, sig_stats_ctx = sigreg_loss_torch(z0_reg.reshape(-1, d_mod))
        sig_hat_raw, sig_stats_hat = sigreg_loss_torch(zp_reg.reshape(-1, d_mod))
        if self.cfg.centered_patch_sigreg:
            z0_p = z0_reg[:, 1:, :] - z0_reg[:, 1:, :].mean(dim=1, keepdim=True)
            zp_p = zp_reg[:, 1:, :] - zp_reg[:, 1:, :].mean(dim=1, keepdim=True)
            sig_ctx_c, _ = sigreg_loss_torch(z0_p.reshape(-1, d_mod))
            sig_hat_c, _ = sigreg_loss_torch(zp_p.reshape(-1, d_mod))
            sigreg_loss = 0.25 * (sig_ctx_raw + sig_hat_raw + sig_ctx_c + sig_hat_c)
        else:
            sigreg_loss = 0.5 * (sig_ctx_raw + sig_hat_raw)

        delta_sig_loss = torch.tensor(0.0, device=p0.device, dtype=torch.float32)
        if self.cfg.delta_sigreg_weight > 0.0:
            dt_reg = out["delta_tokens"][valid_steps].float() if valid_steps.any() else out["delta_tokens"][:, 0].float()
            delta_sig_loss, _ = sigreg_loss_torch(dt_reg.reshape(-1, d_mod))

        total_loss = (
            patch_jepa_loss
            + self.cfg.hard_patch_weight * hard_patch_loss
            + self.cfg.global_align_weight * global_align_loss
            + self.cfg.sigreg_weight * sigreg_loss
            + self.cfg.delta_sigreg_weight * delta_sig_loss
        )
        r_eff = float(sig_stats_ctx.get("eff_rank", 0.0) + sig_stats_hat.get("eff_rank", 0.0)) * 0.5
        return {
            "loss": total_loss,
            "patch_jepa_loss": float(patch_jepa_loss.detach().item()),
            "hard_patch_loss": float(hard_patch_loss.detach().item()),
            "global_align_loss": float(global_align_loss.detach().item()),
            "sigreg_loss": float(sigreg_loss.detach().item()),
            "delta_sigreg_loss": float(delta_sig_loss.detach().item()),
            "r_eff": r_eff,
        }

    def compute_self_supervised_loss(
        self,
        p0: torch.Tensor,
        s0_global: torch.Tensor,
        hunks: torch.Tensor,
        hunk_mask: torch.Tensor,
        topo: torch.Tensor,
        p_tgt: torch.Tensor,
        s_tgt_global: torch.Tensor,
    ) -> dict[str, Any]:
        """100% pure self-supervised JEPA objective (ZERO supervised risk/bug labels)."""
        out = self.forward_imagine(p0, s0_global, hunks, hunk_mask, topo)
        with torch.no_grad():
            z_tgt = self.target_patch_enc(p_tgt)

        z_hat = out["z_hat_next"]
        z_hat_n = F.normalize(z_hat.float(), dim=-1)
        z_tgt_n = F.normalize(z_tgt.float(), dim=-1)
        patch_l1 = F.smooth_l1_loss(z_hat_n, z_tgt_n)
        patch_cos = 1.0 - (z_hat_n * z_tgt_n).sum(dim=-1).mean()
        patch_jepa_loss = patch_l1 + 0.5 * patch_cos

        hard_patch_loss = torch.tensor(0.0, device=p0.device, dtype=torch.float32)
        if self.cfg.hard_patch_weight > 0.0:
            per_patch_err = 1.0 - (z_hat_n[:, 1:, :] * z_tgt_n[:, 1:, :]).sum(dim=-1)  # (B, 49)
            k_hard = max(1, min(int(self.cfg.topk_patches), per_patch_err.shape[-1]))
            hard_patch_loss = torch.topk(per_patch_err, k=k_hard, dim=-1).values.mean()

        s_hat_g = out["s_hat_global"]
        g_cos = 1.0 - F.cosine_similarity(s_hat_g, s_tgt_global, dim=-1).mean()
        g_l1 = F.smooth_l1_loss(s_hat_g, s_tgt_global)
        global_align_loss = g_cos + 0.5 * g_l1

        # Strict FP32 SIGReg anti-collapse: hybrid raw + centered when centered_patch_sigreg=True
        d_mod = z_hat.shape[-1]
        z0_reg = out["z_ctx"].float()
        zh_reg = z_hat.float()
        sig_ctx_raw, sig_stats_ctx = sigreg_loss_torch(z0_reg.reshape(-1, d_mod))
        sig_hat_raw, sig_stats_hat = sigreg_loss_torch(zh_reg.reshape(-1, d_mod))
        if self.cfg.centered_patch_sigreg:
            z0_p = z0_reg[:, 1:, :] - z0_reg[:, 1:, :].mean(dim=1, keepdim=True)
            zh_p = zh_reg[:, 1:, :] - zh_reg[:, 1:, :].mean(dim=1, keepdim=True)
            sig_ctx_c, _ = sigreg_loss_torch(z0_p.reshape(-1, d_mod))
            sig_hat_c, _ = sigreg_loss_torch(zh_p.reshape(-1, d_mod))
            sigreg_loss = 0.25 * (sig_ctx_raw + sig_hat_raw + sig_ctx_c + sig_hat_c)
        else:
            sigreg_loss = 0.5 * (sig_ctx_raw + sig_hat_raw)

        delta_sig_loss = torch.tensor(0.0, device=p0.device, dtype=torch.float32)
        if self.cfg.delta_sigreg_weight > 0.0:
            delta_sig_loss, _ = sigreg_loss_torch(out["delta_tokens"].float().reshape(-1, d_mod))

        total_loss = (
            patch_jepa_loss
            + self.cfg.hard_patch_weight * hard_patch_loss
            + self.cfg.global_align_weight * global_align_loss
            + self.cfg.sigreg_weight * sigreg_loss
            + self.cfg.delta_sigreg_weight * delta_sig_loss
        )
        r_eff = float(sig_stats_ctx.get("eff_rank", 0.0) + sig_stats_hat.get("eff_rank", 0.0)) * 0.5
        return {
            "loss": total_loss,
            "patch_jepa_loss": float(patch_jepa_loss.detach().item()),
            "hard_patch_loss": float(hard_patch_loss.detach().item()),
            "global_align_loss": float(global_align_loss.detach().item()),
            "sigreg_loss": float(sigreg_loss.detach().item()),
            "delta_sigreg_loss": float(delta_sig_loss.detach().item()),
            "r_eff": r_eff,
        }

    @torch.no_grad()
    def imagine_next(
        self,
        p0: torch.Tensor,
        s0_global: torch.Tensor,
        hunks: torch.Tensor,
        hunk_mask: torch.Tensor,
        topo: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.forward_imagine(p0, s0_global, hunks, hunk_mask, topo)
        return {
            "z_hat_next": out["z_hat_next"],
            "s_hat_global": out["s_hat_global"],
            "patch_delta_7x7": out["patch_delta_7x7"],
            "delta_norm": out["delta_norm"],
        }

    def save_checkpoint(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.cfg),
                "state_dict": self.state_dict(),
                "extra": extra or {},
            },
            path,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["SpatialHunkTrueJEPAV2", dict[str, Any]]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        cfg = SpatialHunkJEPAConfig(**ckpt["config"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        return model, ckpt.get("extra", {})

    @classmethod
    def warm_start_v26_from_v2(
        cls,
        v2_path: Path,
        v26_cfg: SpatialHunkJEPAConfig,
        map_location: str | torch.device = "cpu",
    ) -> "SpatialHunkTrueJEPAV2":
        """Warm-start a V2.6 model from V2/V2.5 weights, zero-initializing new [topk, max] & step_emb slots."""
        ckpt = torch.load(v2_path, map_location=map_location, weights_only=False)
        src_sd = ckpt["state_dict"]
        model = cls(v26_cfg)
        dst_sd = model.state_dict()
        D = v26_cfg.d_model

        for k, v in src_sd.items():
            if k not in dst_sd:
                continue
            if dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)
            elif v26_cfg.use_topk_max_pool and k == "global_delta_head.0.weight" and v.shape[0] == D * 4:
                dst_sd[k].fill_(1.0)
                dst_sd[k][: D * 2].copy_(v[: D * 2])
                dst_sd[k][D * 4 :].copy_(v[D * 2 :])
            elif v26_cfg.use_topk_max_pool and k == "global_delta_head.0.bias" and v.shape[0] == D * 4:
                dst_sd[k].zero_()
                dst_sd[k][: D * 2].copy_(v[: D * 2])
                dst_sd[k][D * 4 :].copy_(v[D * 2 :])
            elif v26_cfg.use_topk_max_pool and k == "global_delta_head.1.weight" and v.shape[1] == D * 4:
                # Zero-init the two new [topk, max] columns so epoch-0 preserves exact V2/V2.5 behavior!
                dst_sd[k].zero_()
                dst_sd[k][:, : D * 2].copy_(v[:, : D * 2])
                dst_sd[k][:, D * 4 :].copy_(v[:, D * 2 :])
        model.load_state_dict(dst_sd, strict=True)
        return model


class SpatialLatentMPCPlanner:
    """Zero-Browser Multi-Step Beam-Search Model Predictive Control (MPC) in Spatial JEPA Latent Space.

    Plans action sequences `(a_1, ..., a_H)` purely via closed-loop latent rollouts
    `z_0 -> z_hat_1 -> ... -> z_hat_H` (zero intermediate ground-truth peeking, zero browser renders).
    """

    def __init__(self, model: SpatialHunkTrueJEPAV2, device: torch.device | None = None) -> None:
        self.model = model
        self.device = device or next(model.parameters()).device

    @torch.no_grad()
    def plan_beam(
        self,
        p0: np.ndarray | torch.Tensor,          # (50, 768) or (1, 50, 768)
        s0_global: np.ndarray | torch.Tensor,   # (512,) or (1, 512)
        candidate_actions: list[dict[str, Any]],
        goal_vec: np.ndarray,                   # (512,)
        defect_vec: np.ndarray,                 # (512,)
        *,
        horizon: int = 2,
        beam_width: int = 4,
        gamma: float = 0.9,
        lambda_peak: float = 0.0,
        allow_repeat: bool = False,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Run batched Beam-Search MPC returning Top-K minimum-cost action sequences."""
        if not candidate_actions or horizon <= 0:
            return []

        dev = self.device
        p0_t = torch.as_tensor(p0, dtype=torch.float32, device=dev)
        if p0_t.ndim == 2:
            p0_t = p0_t.unsqueeze(0)
        s0_t = torch.as_tensor(s0_global, dtype=torch.float32, device=dev)
        if s0_t.ndim == 1:
            s0_t = s0_t.unsqueeze(0)
        s0_t = F.normalize(s0_t, dim=-1)

        gv = np.asarray(goal_vec, dtype=np.float32)
        gv = gv / max(1e-8, float(np.linalg.norm(gv)))
        dv = np.asarray(defect_vec, dtype=np.float32)
        dv = dv / max(1e-8, float(np.linalg.norm(dv)))

        act_names = [str(a.get("name") or f"act_{i}") for i, a in enumerate(candidate_actions)]
        act_hunks = torch.as_tensor(
            np.stack([np.asarray(a["hunks"], dtype=np.float32) for a in candidate_actions], axis=0),
            dtype=torch.float32,
            device=dev,
        )  # (A, M, 768)
        act_masks = torch.as_tensor(
            np.stack([np.asarray(a["hunk_mask"], dtype=bool) for a in candidate_actions], axis=0),
            dtype=torch.bool,
            device=dev,
        )  # (A, M)
        act_topos = torch.as_tensor(
            np.stack([np.asarray(a["topo"], dtype=np.float32) for a in candidate_actions], axis=0),
            dtype=torch.float32,
            device=dev,
        )  # (A, TOPO_DIM)
        n_act = len(candidate_actions)

        z0 = self.model.encode_context(p0_t)  # (1, 50, D)

        # Each beam entry: (cum_cost, z_cur (1,50,D), s_cur (1,512), idx_seq, energies, peaks, g_cos, d_cos)
        beams: list[tuple[float, torch.Tensor, torch.Tensor, list[int], list[float], list[float], list[float], list[float]]] = [
            (0.0, z0, s0_t, [], [], [], [], [])
        ]

        for step_k in range(horizon):
            exp_z_list: list[torch.Tensor] = []
            exp_s_list: list[torch.Tensor] = []
            exp_act_idx: list[int] = []
            exp_parent: list[int] = []

            for b_i, (_, z_c, s_c, seq, _, _, _, _) in enumerate(beams):
                for a_i in range(n_act):
                    if not allow_repeat and a_i in seq:
                        continue
                    exp_z_list.append(z_c)
                    exp_s_list.append(s_c)
                    exp_act_idx.append(a_i)
                    exp_parent.append(b_i)

            if not exp_act_idx:
                break

            bz = torch.cat(exp_z_list, dim=0)
            bs = torch.cat(exp_s_list, dim=0)
            a_ids = torch.tensor(exp_act_idx, dtype=torch.long, device=dev)
            step_out = self.model.forward_step_latent(
                bz,
                bs,
                act_hunks[a_ids],
                act_masks[a_ids],
                act_topos[a_ids],
                step_idx=step_k,
            )
            z_next_all = step_out["z_hat_next"]
            s_next_all = step_out["s_hat_global"]
            s_next_np = s_next_all.cpu().numpy()
            peaks_np = step_out["patch_delta_7x7"].flatten(1).max(dim=1).values.cpu().numpy()

            g_sims = s_next_np @ gv
            d_sims = s_next_np @ dv
            energies = d_sims - g_sims
            discount = float(gamma ** step_k)

            new_beams = []
            for e_i in range(len(exp_act_idx)):
                p_i = exp_parent[e_i]
                a_i = exp_act_idx[e_i]
                prev_cost, _, _, seq, e_hist, pk_hist, g_hist, d_hist = beams[p_i]
                en = float(energies[e_i])
                pk = float(peaks_np[e_i])
                step_cost = discount * (en + float(lambda_peak) * pk)
                new_beams.append(
                    (
                        prev_cost + step_cost,
                        z_next_all[e_i : e_i + 1],
                        s_next_all[e_i : e_i + 1],
                        seq + [a_i],
                        e_hist + [round(en, 4)],
                        pk_hist + [round(pk, 4)],
                        g_hist + [round(float(g_sims[e_i]), 4)],
                        d_hist + [round(float(d_sims[e_i]), 4)],
                    )
                )

            new_beams.sort(key=lambda item: item[0])
            beams = new_beams[: max(1, int(beam_width))]

        plans: list[dict[str, Any]] = []
        for cost, _, _, seq, e_hist, pk_hist, g_hist, d_hist in beams[: max(1, int(top_k))]:
            plans.append(
                {
                    "actions": [act_names[i] for i in seq],
                    "action_indices": seq,
                    "total_cost": round(float(cost), 4),
                    "final_energy": e_hist[-1] if e_hist else 0.0,
                    "step_energies": e_hist,
                    "step_peaks": pk_hist,
                    "step_goal_cos": g_hist,
                    "step_defect_cos": d_hist,
                }
            )
        return plans
