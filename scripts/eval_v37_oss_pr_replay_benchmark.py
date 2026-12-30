"""V3.7: 6-Repo Real Multi-Directory Python & TypeScript OSS Historical PR Zero-Leakage Replay Benchmark.

Evaluates Code-JEPA V3.0–V3.6 on strictly zero-overlap, same-base (`B = sha^`) historical PR
replays across 6 real multi-directory OSS repositories (0 paid APIs, 100% offline):
  - Python (4 repos, stdlib `unittest`):
      1. `more-itertools/more-itertools`
      2. `jmespath/jmespath.py`
      3. `hukkin/tomli`
      4. `yaml/pyyaml`
  - TypeScript (2 repos, Node 24 native TS `node --test`, zero `npm install`):
      5. `markedjs/marked`
      6. `fabian-hiller/valibot`

For each execution-verified historical commit `sha` (`good_rc == 0` at `sha`, `base_rc != 0` with
`src_files` reverted to `sha^`):
  - Builds a multi-directory `current_code` bundle at `B = sha^` (touched files + up to 3 locally
    imported sibling/cross-directory files, capped at `<= 32,000` chars).
  - Builds sanitized `spec_text` from `git log -1 --format=%B sha` (strips hashes, `#PR` IDs,
    URLs, git trailers, and any test-file references; asserted zero test-path leakage).
  - Physically tests same-base (`B = sha^`) candidate variants:
      * `pass_merged_pr` (`rc == 0`)
      * `fail_partial_file_drop` (`n_src_files >= 2`, `rc != 0`)
      * `fail_partial_hunk_or_guard_drop` (`rc != 0`)
      * `fail_symbol_or_export_break` (`rc != 0`)
      * `fail_unfulfilled_stub` (`rc != 0`)
      * `fail_subtle_logic_flip` (syntax-valid, L1-clean operator flip in `+` lines, `rc != 0`)

Runs a 10-arm controlled evaluation (`static_rule`, `l1_only`, `v30_diff_only`, `v31_diff_only`,
`v33_ctx_ast`, `v34_delta_ast`, `v35_diff_only_ablation`, `v35_ctx_spec`,
`v36_pre_hardening_attr`, `v37_full_oss_attribution`) plus a live localhost HTTP `/world-v3/predict`
parity & latency check over sampled multi-directory Python + TypeScript PR tasks.

Outputs:
  - `data/v37_oss_pr_replay_tasks.jsonl`
  - `docs/v30/v37_oss_pr_replay_report.json`
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_multiversion_unified_matrix import _atomic_write_json  # noqa: E402
from eval_v27_m4c_real_patches import _static_rule_diff_risk  # noqa: E402
from eval_v30e_multifile_llm_showdown import _http_post_json  # noqa: E402
from jepa_world_model.config import WorldModelConfig  # noqa: E402
from jepa_world_model.engine import JEPAWorldModelEngine  # noqa: E402
from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    _check_js_css_balance,
    _check_js_ts_balance_v37,
    _extract_spec_contracts,
    _py_ast_stats_for_file,
    _split_noeol_concat_diff,
    _apply_unified_diff_to_bundle,
    _parse_bundle_files,
    extract_code_ast_telemetry,
    extract_code_delta_ast_telemetry,
    extract_code_spec_contract_telemetry,
    extract_structured_violation_attribution,
    extract_zero_truncation_diff_topology,
)
from jepa_world_model.v27_world_model import evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3, score_with_orthogonal_l1  # noqa: E402
from rtx4060_jepa_guard_server import RTX4060GuardBundle, create_rtx4060_server  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import _load_jsonl  # noqa: E402
from train_v30b_oss_dom_continual import _compute_ece, _encode_hunks  # noqa: E402

OUT_TASKS_JSONL = REPO_ROOT / "data" / "v37_oss_pr_replay_tasks.jsonl"
OUT_REPORT_JSON = REPO_ROOT / "docs" / "v30" / "v37_oss_pr_replay_report.json"
SCRATCH_ROOT = REPO_ROOT / "data" / "_scratch_v37_oss"

MAX_BUNDLE_CHARS = 96_000
MAX_PRS_PER_REPO = 10

REPO_CONFIGS: list[dict[str, Any]] = [
    {
        "repo_id": "more-itertools__more-itertools",
        "name": "more-itertools/more-itertools",
        "lang": "py",
        "path": REPO_ROOT / "data" / "sealed_external" / "more-itertools__more-itertools",
        "src_prefix": "more_itertools/",
        "test_prefix": "tests/",
        "py_path_rel": ".",
        "ext": ".py",
        "max_scan": 260,
        "timeout_sec": 15.0,
    },
    {
        "repo_id": "jmespath__jmespath.py",
        "name": "jmespath/jmespath.py",
        "lang": "py",
        "path": REPO_ROOT / "data" / "sealed_external_exec" / "jmespath__jmespath.py",
        "src_prefix": "jmespath/",
        "test_prefix": "tests/",
        "py_path_rel": ".",
        "ext": ".py",
        "max_scan": 240,
        "timeout_sec": 15.0,
    },
    {
        "repo_id": "hukkin__tomli",
        "name": "hukkin/tomli",
        "lang": "py",
        "path": REPO_ROOT / "data" / "sealed_external_exec" / "hukkin__tomli",
        "src_prefix": "src/tomli/",
        "test_prefix": "tests/",
        "py_path_rel": "src",
        "ext": ".py",
        "max_scan": 220,
        "timeout_sec": 15.0,
    },
    {
        "repo_id": "yaml__pyyaml",
        "name": "yaml/pyyaml",
        "lang": "py",
        "path": REPO_ROOT / "data" / "sealed_external_exec" / "yaml__pyyaml",
        "src_prefix": "lib/yaml/",
        "test_prefix": "tests/",
        "py_path_rel": "lib",
        "ext": ".py",
        "max_scan": 200,
        "timeout_sec": 20.0,
    },
    {
        "repo_id": "markedjs__marked",
        "name": "markedjs/marked",
        "lang": "ts",
        "path": REPO_ROOT / "data" / "sealed_external" / "markedjs__marked",
        "src_prefix": "src/",
        "test_prefix": "test/unit/",
        "ext": ".ts",
        "max_scan": 260,
        "timeout_sec": 15.0,
    },
    {
        "repo_id": "fabian-hiller__valibot",
        "name": "fabian-hiller/valibot",
        "lang": "ts",
        "path": REPO_ROOT / "data" / "sealed_external" / "fabian-hiller__valibot",
        "src_prefix": "library/src/",
        "test_prefix": "library/src/",
        "ext": ".ts",
        "max_scan": 320,
        "timeout_sec": 15.0,
    },
]

# ---------------------------------------------------------------------------
# Zero-dependency Node 24 shims (strictly written inside E: scratch copy)
# ---------------------------------------------------------------------------

MARKED_TESTUTILS_JS = r"""
function norm(html) {
  return String(html)
    .replace(/\r\n/g, '\n')
    .replace(/>\s+</g, '><')
    .replace(/\s+/g, ' ')
    .trim();
}
export async function htmlIsEqual(expected, actual) {
  return norm(expected) === norm(actual);
}
export async function firstDiff(actual, expected) {
  return { expected: norm(expected).slice(0, 180), actual: norm(actual).slice(0, 180) };
}
"""

VALIBOT_VITEST_SHIM_MJS = r"""
import { describe, it, test, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';

const ANY_TAG = Symbol('vitest.any');
const OBJ_TAG = Symbol('vitest.objectContaining');
const ARR_TAG = Symbol('vitest.arrayContaining');

function isAsym(v) {
  return v && typeof v === 'object' && (v[ANY_TAG] || v[OBJ_TAG] || v[ARR_TAG]);
}

function matchValue(actual, expected) {
  if (isAsym(expected)) {
    if (expected[ANY_TAG]) {
      const ctor = expected[ANY_TAG];
      if (ctor === Function) return typeof actual === 'function';
      if (ctor === String) return typeof actual === 'string';
      if (ctor === Number) return typeof actual === 'number';
      if (ctor === Boolean) return typeof actual === 'boolean';
      if (ctor === Object) return actual !== null && typeof actual === 'object';
      if (ctor === Array) return Array.isArray(actual);
      return actual instanceof ctor;
    }
    if (expected[OBJ_TAG]) {
      if (actual === null || typeof actual !== 'object') return false;
      for (const k of Object.keys(expected[OBJ_TAG])) {
        if (!matchValue(actual[k], expected[OBJ_TAG][k])) return false;
      }
      return true;
    }
    if (expected[ARR_TAG]) {
      if (!Array.isArray(actual)) return false;
      return expected[ARR_TAG].every(e => actual.some(a => matchValue(a, e)));
    }
  }
  if (Object.is(actual, expected)) return true;
  if (actual === null || expected === null || typeof actual !== 'object' || typeof expected !== 'object') {
    return false;
  }
  if (actual instanceof Date && expected instanceof Date) return actual.getTime() === expected.getTime();
  if (actual instanceof RegExp && expected instanceof RegExp) return actual.toString() === expected.toString();
  if (actual instanceof Map && expected instanceof Map) {
    if (actual.size !== expected.size) return false;
    for (const [k, v] of expected) {
      if (!actual.has(k) || !matchValue(actual.get(k), v)) return false;
    }
    return true;
  }
  if (actual instanceof Set && expected instanceof Set) {
    if (actual.size !== expected.size) return false;
    for (const v of expected) {
      let ok = false;
      for (const a of actual) if (matchValue(a, v)) { ok = true; break; }
      if (!ok) return false;
    }
    return true;
  }
  if (Array.isArray(actual) !== Array.isArray(expected)) return false;
  if (Array.isArray(actual)) {
    if (actual.length !== expected.length) return false;
    return expected.every((e, i) => matchValue(actual[i], e));
  }
  const ak = Object.keys(actual);
  const ek = Object.keys(expected);
  if (ak.length !== ek.length) return false;
  for (const k of ek) {
    if (!Object.prototype.hasOwnProperty.call(actual, k)) return false;
    if (!matchValue(actual[k], expected[k])) return false;
  }
  return true;
}

function makeExpect(actual, neg = false) {
  const check = (cond, msg) => {
    if (neg ? cond : !cond) {
      assert.fail((neg ? 'Expected NOT: ' : 'Expected: ') + msg);
    }
  };
  return {
    get not() { return makeExpect(actual, !neg); },
    toBe(exp) { check(Object.is(actual, exp), `${String(actual)} toBe ${String(exp)}`); },
    toEqual(exp) { check(matchValue(actual, exp), 'deep equality failed'); },
    toStrictEqual(exp) { check(matchValue(actual, exp), 'strict deep equality failed'); },
    toBeTruthy() { check(Boolean(actual), `${String(actual)} toBeTruthy`); },
    toBeFalsy() { check(!actual, `${String(actual)} toBeFalsy`); },
    toBeNull() { check(actual === null, `${String(actual)} toBeNull`); },
    toBeUndefined() { check(actual === undefined, `${String(actual)} toBeUndefined`); },
    toBeDefined() { check(actual !== undefined, `${String(actual)} toBeDefined`); },
    toBeNaN() { check(Number.isNaN(actual), `${String(actual)} toBeNaN`); },
    toBeInstanceOf(ctor) { check(actual instanceof ctor, `instanceof ${ctor?.name}`); },
    toBeGreaterThan(n) { check(actual > n, `${actual} > ${n}`); },
    toBeGreaterThanOrEqual(n) { check(actual >= n, `${actual} >= ${n}`); },
    toBeLessThan(n) { check(actual < n, `${actual} < ${n}`); },
    toBeLessThanOrEqual(n) { check(actual <= n, `${actual} <= ${n}`); },
    toHaveLength(n) { check(actual?.length === n, `length ${actual?.length} === ${n}`); },
    toContain(item) {
      const ok = typeof actual === 'string' ? actual.includes(item) : Array.isArray(actual) && actual.includes(item);
      check(ok, `toContain ${String(item)}`);
    },
    toMatch(re) {
      const ok = re instanceof RegExp ? re.test(String(actual)) : String(actual).includes(String(re));
      check(ok, `toMatch ${String(re)}`);
    },
    toThrow(exp) {
      let threw = false, err;
      try { actual(); } catch (e) { threw = true; err = e; }
      let ok = threw;
      if (ok && exp !== undefined) {
        const msg = err?.message ?? String(err);
        ok = exp instanceof RegExp ? exp.test(msg) : typeof exp === 'string' ? msg.includes(exp) : err instanceof exp;
      }
      check(ok, 'toThrow');
    },
    toThrowError(exp) { return this.toThrow(exp); },
    toHaveBeenCalled() { check((actual?.mock?.calls?.length ?? 0) > 0, 'toHaveBeenCalled'); },
    toHaveBeenCalledTimes(n) { check((actual?.mock?.calls?.length ?? 0) === n, `toHaveBeenCalledTimes(${n})`); },
    toHaveBeenCalledWith(...args) {
      const ok = (actual?.mock?.calls ?? []).some(c => matchValue(c, args));
      check(ok, 'toHaveBeenCalledWith');
    },
    toHaveProperty(key, val) {
      const has = actual != null && Object.prototype.hasOwnProperty.call(actual, key);
      const ok = has && (arguments.length < 2 || matchValue(actual[key], val));
      check(ok, `toHaveProperty(${String(key)})`);
    },
  };
}

export function expect(actual) { return makeExpect(actual, false); }
expect.any = (ctor) => ({ [ANY_TAG]: ctor });
expect.objectContaining = (obj) => ({ [OBJ_TAG]: obj });
expect.arrayContaining = (arr) => ({ [ARR_TAG]: arr });
expect.extend = () => {};

export function expectTypeOf() {
  const proxy = new Proxy(() => proxy, { get: () => proxy });
  return proxy;
}

export const vi = {
  fn(impl) {
    const fn = (...args) => { fn.mock.calls.push(args); return impl ? impl(...args) : undefined; };
    fn.mock = { calls: [] };
    fn.mockReturnValue = (v) => { impl = () => v; return fn; };
    fn.mockImplementation = (f) => { impl = f; return fn; };
    fn.mockClear = () => { fn.mock.calls = []; return fn; };
    return fn;
  },
  spyOn(obj, method) {
    const orig = obj[method];
    const fn = vi.fn((...args) => orig.apply(obj, args));
    fn.mockRestore = () => { obj[method] = orig; };
    obj[method] = fn;
    return fn;
  },
  useFakeTimers() {},
  useRealTimers() {},
  clearAllMocks() {},
  restoreAllMocks() {},
};

export { describe, it, test, beforeEach, afterEach };
export default { describe, it, test, beforeEach, afterEach, expect, expectTypeOf, vi };
"""


def _ensure_ts_shims(cfg: dict[str, Any], work: Path) -> None:
    if cfg["repo_id"] == "markedjs__marked":
        lib_dir = work / "lib"
        lib_dir.mkdir(parents=True, exist_ok=True)
        (lib_dir / "marked.esm.js").write_text(
            "export * from '../src/marked.ts';\nexport { marked as default } from '../src/marked.ts';\n",
            encoding="utf-8",
        )
        tu_dir = work / "node_modules" / "@markedjs" / "testutils"
        tu_dir.mkdir(parents=True, exist_ok=True)
        (tu_dir / "package.json").write_text(
            json.dumps({"name": "@markedjs/testutils", "type": "module", "exports": "./index.js"}),
            encoding="utf-8",
        )
        (tu_dir / "index.js").write_text(MARKED_TESTUTILS_JS, encoding="utf-8")
    elif cfg["repo_id"] == "fabian-hiller__valibot":
        v_dir = work / "library" / "node_modules" / "vitest"
        v_dir.mkdir(parents=True, exist_ok=True)
        (v_dir / "package.json").write_text(
            json.dumps({"name": "vitest", "type": "module", "exports": "./index.mjs"}),
            encoding="utf-8",
        )
        (v_dir / "index.mjs").write_text(VALIBOT_VITEST_SHIM_MJS, encoding="utf-8")


# ---------------------------------------------------------------------------
# Git, leakage, sanitization, and bundle helpers
# ---------------------------------------------------------------------------

def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _git_show_file(repo: Path, ref: str, rel_path: str) -> str | None:
    r = _git(repo, "show", f"{ref}:{rel_path}")
    return r.stdout if r.returncode == 0 else None


def _verify_zero_repo_overlap() -> dict[str, Any]:
    bench_ids = {c["repo_id"] for c in REPO_CONFIGS}
    bench_names = {c["name"] for c in REPO_CONFIGS}
    train_repos: set[str] = set()
    for p, key in [
        (REPO_ROOT / "data" / "v28_train_diffs.jsonl", "repo"),
        (REPO_ROOT / "data" / "v29c_real_oss_dom_corpus.jsonl", "repo"),
        (REPO_ROOT / "data" / "v30_quad_modal_corpus.jsonl", "repo"),
        (REPO_ROOT / "data" / "v32_greenfield_exec_corpus.jsonl", "repo_id"),
        (REPO_ROOT / "data" / "v34_multifile_fullstack_exec_corpus.jsonl", "repo_id"),
        (REPO_ROOT / "data" / "v35_spec_contract_exec_corpus.jsonl", "repo_id"),
    ]:
        if not p.exists():
            continue
        for row in _load_jsonl(p):
            sp = str(row.get("split") or "train").lower()
            if sp in ("train", ""):
                val = str(row.get(key) or "").strip()
                if val:
                    train_repos.add(val)
    bge_meta = REPO_ROOT / "data" / "github_commits_bge_clean_v2.meta.json"
    if bge_meta.exists():
        meta = json.loads(bge_meta.read_text(encoding="utf-8"))
        for r in meta.get("repos") or []:
            train_repos.add(str(r))
    overlap = sorted((bench_ids | bench_names) & train_repos)
    assert not overlap, f"Zero-leakage check FAILED! Overlap with training repos: {overlap}"
    return {"n_train_repos_checked": len(train_repos), "n_bench_repos": len(REPO_CONFIGS), "overlap": overlap}


def _sanitize_commit_spec(raw_msg: str, test_files: list[str]) -> str:
    test_stems = {Path(tf).name.lower() for tf in test_files}
    test_paths_low = [tf.lower() for tf in test_files]
    out_lines: list[str] = []
    for ln in (raw_msg or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        low = s.lower()
        if re.match(r"^(?:co-authored-by|signed-off-by|reviewed-by|acked-by|cherry picked from)\s*:", low):
            continue
        if any(tp in low for tp in test_paths_low) or any(ts in low for ts in test_stems):
            continue
        # Strip PR numbers, URLs, and long commit hashes
        s = re.sub(r"https?://\S+", "", s)
        s = re.sub(r"\(#\d+\)", "", s)
        s = re.sub(r"\b#\d+\b", "", s)
        s = re.sub(r"\b[0-9a-f]{7,40}\b", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            out_lines.append(s)
    spec = "\n".join(out_lines[:6]).strip()
    if not spec:
        spec = "Update source behavior to preserve compatibility and fix reported edge cases."
    low_spec = spec.lower()
    for tp in test_paths_low:
        assert tp not in low_spec, f"Test path leaked into spec_text: {tp}"
    return spec[:1200]


def _resolve_local_imports(repo: Path, ref: str, src_files: list[str], lang: str, max_extra: int = 3) -> list[str]:
    tree_list = _git(repo, "ls-tree", "-r", "--name-only", ref).stdout.splitlines()
    all_files = {x.strip() for x in tree_list if x.strip()}
    by_name: dict[str, list[str]] = defaultdict(list)
    for f in all_files:
        by_name[Path(f).name].append(f)

    extras: list[str] = []
    src_set = set(src_files)
    for sf in src_files:
        content = _git_show_file(repo, ref, sf) or ""
        parent = Path(sf).parent
        if lang == "py":
            for m in re.finditer(r"^\s*from\s+(\.*[\w.]*)\s+import\b", content, re.M):
                mod = m.group(1)
                if mod.startswith("."):
                    dots = len(mod) - len(mod.lstrip("."))
                    rel_mod = mod.lstrip(".").replace(".", "/")
                    base = parent
                    for _ in range(dots - 1):
                        base = base.parent
                    cand = (base / f"{rel_mod}.py").as_posix() if rel_mod else (base / "__init__.py").as_posix()
                    if cand in all_files and cand not in src_set and cand not in extras:
                        extras.append(cand)
                else:
                    parts = mod.split(".")
                    cand = "/".join(parts) + ".py"
                    if cand in all_files and cand not in src_set and cand not in extras:
                        extras.append(cand)
                    else:
                        leaf = parts[-1] + ".py"
                        for c2 in by_name.get(leaf, []):
                            if c2 not in src_set and c2 not in extras and c2.startswith(sf.split("/")[0]):
                                extras.append(c2)
                                break
        else:
            for m in re.finditer(r"""(?:from|import)\s+['"](\.[^'"]+)['"]""", content):
                rel = m.group(1)
                norm = os.path.normpath((parent / rel).as_posix()).replace("\\", "/")
                for cand in (norm, f"{norm}.ts", f"{norm}/index.ts", norm.replace(".js", ".ts")):
                    if cand in all_files and cand not in src_set and cand not in extras and not cand.endswith(".test.ts"):
                        extras.append(cand)
                        break
        if len(extras) >= max_extra:
            break
    return extras[:max_extra]


def _format_bundle_capped(files_map: dict[str, str], cap: int = MAX_BUNDLE_CHARS) -> str:
    """Whole-file bundle packing matching `dsh-jepa-plugin` (`readCurrentCodeBundle`).

    Never slices a file mid-body so AST / delimiter balance checks stay exact; oversized
    individual files are skipped cleanly.
    """
    parts: list[str] = []
    used_chars = 0
    used_bytes = 0
    for fn, src in files_map.items():
        if not src:
            continue
        chunk = f"=== FILE: {fn} ===\n{src.rstrip(chr(10))}"
        sep = 1 if parts else 0
        c_bytes = len(chunk.encode("utf-8"))
        if used_chars + sep + len(chunk) <= cap and used_bytes + sep + c_bytes <= cap:
            parts.append(chunk)
            used_chars += sep + len(chunk)
            used_bytes += sep + c_bytes
    return "\n".join(parts)


def _unified_diff_from_maps(before: dict[str, str], after: dict[str, str]) -> str:
    chunks: list[str] = []
    for fn in sorted(set(before) | set(after)):
        b = before.get(fn, "")
        a = after.get(fn, "")
        if b == a:
            continue
        b_lines = b.splitlines(keepends=True)
        a_lines = a.splitlines(keepends=True)
        if b_lines and not b_lines[-1].endswith("\n"):
            b_lines[-1] += "\n"
        if a_lines and not a_lines[-1].endswith("\n"):
            a_lines[-1] += "\n"
        d = "".join(difflib.unified_diff(b_lines, a_lines, fromfile=f"a/{fn}", tofile=f"b/{fn}", n=3))
        if d.strip():
            chunks.append(d)
    return "".join(chunks)


# ---------------------------------------------------------------------------
# Candidate test runners
# ---------------------------------------------------------------------------

def _select_py_targets(cfg: dict[str, Any], work: Path, sha: str, test_files: list[str]) -> list[str]:
    if cfg["repo_id"] == "yaml__pyyaml":
        mods = [
            Path(tf).stem for tf in test_files
            if tf.startswith("tests/legacy_tests/test_") and tf.endswith(".py")
            and "yaml_ext" not in tf and "build_ext" not in tf and "test_all" not in tf
        ]
        if mods:
            return sorted(set(mods))
        return ["test_tokens", "test_constructor", "test_representer", "test_resolver", "test_emitter"]
    targets: list[str] = []
    t_diff = _git(work, "diff", f"{sha}^", sha, "--", *test_files).stdout
    for tf in test_files:
        p_tf = work / tf
        if not p_tf.exists():
            continue
        mod = tf.replace("/", ".").removesuffix(".py")
        if not mod.startswith("tests."):
            continue
        tlines = p_tf.read_text(encoding="utf-8", errors="replace").splitlines()
        in_f = False
        chg: list[int] = []
        for dl in t_diff.splitlines():
            if dl.startswith("+++ "):
                in_f = dl.endswith(tf)
                continue
            if in_f and dl.startswith("@@"):
                m_h = re.search(r"\+(\d+)", dl)
                if m_h:
                    chg.append(int(m_h.group(1)))
        cdefs = [(idx + 1, mc.group(1)) for idx, ln in enumerate(tlines) if (mc := re.match(r"^class\s+(\w+)\s*\(", ln))]
        fcls: set[str] = set()
        for cl in chg:
            encl = [cn for lno, cn in cdefs if lno <= cl]
            if encl:
                fcls.add(encl[-1])
        if fcls:
            targets.extend(f"{mod}.{cn}" for cn in sorted(fcls))
        else:
            targets.append(mod)
    return sorted(set(targets))


def _run_tests(cfg: dict[str, Any], work: Path, targets: list[str]) -> tuple[int, float]:
    t0 = time.perf_counter()
    if cfg["lang"] == "py":
        if cfg["repo_id"] == "yaml__pyyaml":
            legacy_dir = (work / "tests" / "legacy_tests").resolve()
            env = {**os.environ, "PYTHONPATH": f"{(work / cfg['py_path_rel']).resolve()}{os.pathsep}{legacy_dir}"}
            runner_code = (
                "import importlib, os, sys, test_appliance; "
                f"os.chdir({str(legacy_dir)!r}); "
                "mods = [importlib.import_module(m) for m in sys.argv[1:]]; "
                "ok = bool(test_appliance.run(mods)); "
                "sys.exit(0 if ok else 1)"
            )
            try:
                r = subprocess.run(
                    [sys.executable, "-c", runner_code, *targets],
                    cwd=str(legacy_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=cfg["timeout_sec"],
                )
                return r.returncode, round((time.perf_counter() - t0) * 1000.0, 1)
            except subprocess.TimeoutExpired:
                return 124, round((time.perf_counter() - t0) * 1000.0, 1)
        env = {**os.environ, "PYTHONPATH": str((work / cfg["py_path_rel"]).resolve())}
        try:
            r = subprocess.run(
                [sys.executable, "-m", "unittest", *targets],
                cwd=str(work),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=cfg["timeout_sec"],
            )
            return r.returncode, round((time.perf_counter() - t0) * 1000.0, 1)
        except subprocess.TimeoutExpired:
            return 124, round((time.perf_counter() - t0) * 1000.0, 1)
    else:
        _ensure_ts_shims(cfg, work)
        cwd_ts = work / "library" if cfg["repo_id"] == "fabian-hiller__valibot" else work
        rel_targets = [
            t.removeprefix("library/") if cfg["repo_id"] == "fabian-hiller__valibot" else t
            for t in targets
        ]
        try:
            r = subprocess.run(
                ["node", "--test", *rel_targets],
                cwd=str(cwd_ts),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=cfg["timeout_sec"],
            )
            return r.returncode, round((time.perf_counter() - t0) * 1000.0, 1)
        except subprocess.TimeoutExpired:
            return 124, round((time.perf_counter() - t0) * 1000.0, 1)


def _apply_file_map(work: Path, base_map: dict[str, str], cand_map: dict[str, str]) -> None:
    for fn, src in cand_map.items():
        p = work / fn
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    for fn in base_map:
        if fn not in cand_map:
            p = work / fn
            if p.exists():
                p.unlink()


# ---------------------------------------------------------------------------
# Same-base failing candidate synthesis (strictly verified by real test suite)
# ---------------------------------------------------------------------------

def _changed_line_indices(before_src: str, after_src: str) -> list[int]:
    """Return 0-based line indices in `after_src` that were added or modified vs `before_src`."""
    b_lines = before_src.splitlines()
    a_lines = after_src.splitlines()
    sm = difflib.SequenceMatcher(None, b_lines, a_lines)
    chg: list[int] = []
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag in ("insert", "replace"):
            chg.extend(range(j1, j2))
    return chg


def _synth_symbol_break(after_map: dict[str, str], before_map: dict[str, str], src_files: list[str], lang: str) -> dict[str, str] | None:
    for fn in src_files:
        aft = after_map.get(fn)
        bef = before_map.get(fn, "")
        if not aft:
            continue
        chg = set(_changed_line_indices(bef, aft))
        lines = aft.splitlines(keepends=True)
        pat = (
            re.compile(r"^(\s*(?:async\s+)?def\s+)([A-Za-z_]\w*)(\s*\()")
            if lang == "py"
            else re.compile(r"^(\s*export\s+(?:async\s+)?function\s+)([A-Za-z_$][\w$]*)(\s*[<(])")
        )
        # Prefer changed definitions; fall back to any public top-level def/export
        for pass_chg in (True, False):
            for idx, ln in enumerate(lines):
                if pass_chg and idx not in chg:
                    continue
                m = pat.match(ln)
                if m and not m.group(2).startswith("_"):
                    new_lines = list(lines)
                    new_lines[idx] = f"{m.group(1)}_broken_{m.group(2)}{m.group(3)}{ln[m.end():]}"
                    out = dict(after_map)
                    out[fn] = "".join(new_lines)
                    return out
    return None


def _synth_unfulfilled_stub(after_map: dict[str, str], before_map: dict[str, str], src_files: list[str], lang: str) -> dict[str, str] | None:
    for fn in src_files:
        aft = after_map.get(fn)
        bef = before_map.get(fn, "")
        if not aft:
            continue
        chg = set(_changed_line_indices(bef, aft))
        if lang == "py":
            try:
                tree = ast.parse(aft)
            except SyntaxError:
                continue
            lines = aft.splitlines(keepends=True)
            funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            funcs.sort(key=lambda n: (0 if any(l in chg for l in range(n.lineno - 1, (n.end_lineno or n.lineno))) else 1, n.lineno))
            for fnode in funcs:
                body = [s for s in fnode.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
                if not body or not fnode.end_lineno:
                    continue
                start_l = body[0].lineno - 1
                end_l = fnode.end_lineno
                indent = " " * (body[0].col_offset)
                new_lines = lines[:start_l] + [f'{indent}raise NotImplementedError("TODO")\n'] + lines[end_l:]
                cand_src = "".join(new_lines)
                try:
                    ast.parse(cand_src)
                except SyntaxError:
                    continue
                out = dict(after_map)
                out[fn] = cand_src
                return out
        else:
            lines = aft.splitlines(keepends=True)
            pat = re.compile(r"^(\s*(?:export\s+)?(?:async\s+)?(?:function\s+[A-Za-z_$][\w$]*|[A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\([^)]*\)[^{]*\{)\s*$")
            cands_idx: list[int] = []
            for idx, ln in enumerate(lines):
                if pat.match(ln):
                    cands_idx.append(idx)
            cands_idx.sort(key=lambda i: (0 if i in chg else 1, i))
            for idx in cands_idx:
                if idx + 1 >= len(lines):
                    continue
                indent = " " * (len(lines[idx]) - len(lines[idx].lstrip()) + 2)
                new_lines = lines[: idx + 1] + [f'{indent}throw new Error("Not Implemented");\n'] + lines[idx + 1 :]
                cand_src = "".join(new_lines)
                if _check_js_ts_balance_v37(cand_src):
                    out = dict(after_map)
                    out[fn] = cand_src
                    return out
    return None


def _synth_partial_hunk_or_guard_drop(after_map: dict[str, str], before_map: dict[str, str], src_files: list[str], lang: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    # Strategy A: drop one added guard `if ...` block or revert a single SequenceMatcher replace/insert block
    for fn in src_files:
        aft = after_map.get(fn)
        bef = before_map.get(fn, "")
        if not aft or aft == bef:
            continue
        b_lines = bef.splitlines(keepends=True)
        a_lines = aft.splitlines(keepends=True)
        sm = difflib.SequenceMatcher(None, b_lines, a_lines)
        ops = [op for op in sm.get_opcodes() if op[0] in ("insert", "replace")]
        if len(ops) >= 2:
            # Revert one changed hunk back to base
            for target_op in ops[:3]:
                _tag, i1, i2, j1, j2 = target_op
                rebuilt: list[str] = []
                for tag, a1, a2, b1, b2 in sm.get_opcodes():
                    if (tag, a1, a2, b1, b2) == target_op:
                        rebuilt.extend(b_lines[a1:a2])
                    else:
                        rebuilt.extend(a_lines[b1:b2])
                cand_src = "".join(rebuilt)
                if cand_src != aft and cand_src != bef:
                    out = dict(after_map)
                    out[fn] = cand_src
                    results.append(out)
        # Strategy B: drop one added `if ...` line/block
        chg = _changed_line_indices(bef, aft)
        for idx in chg:
            ln = a_lines[idx]
            if lang == "py" and re.match(r"^\s*if\s+.+:\s*$", ln):
                ind = len(ln) - len(ln.lstrip())
                end_i = idx + 1
                while end_i < len(a_lines) and (not a_lines[end_i].strip() or (len(a_lines[end_i]) - len(a_lines[end_i].lstrip())) > ind):
                    end_i += 1
                cand_src = "".join(a_lines[:idx] + a_lines[end_i:])
                try:
                    ast.parse(cand_src)
                    out = dict(after_map)
                    out[fn] = cand_src
                    results.append(out)
                    break
                except SyntaxError:
                    pass
    return results[:4]


_PY_FLIPS = [
    (" == ", " != "), (" != ", " == "),
    (" <= ", " < "), (" < ", " <= "),
    (" >= ", " > "), (" > ", " >= "),
    (" and ", " or "), (" or ", " and "),
    (" + 1", " + 0"), (" - 1", " - 0"),
    ("True", "False"), ("False", "True"),
]
_TS_FLIPS = [
    (" === ", " !== "), (" !== ", " === "),
    (" == ", " != "), (" != ", " == "),
    (" <= ", " < "), (" < ", " <= "),
    (" >= ", " > "), (" > ", " >= "),
    (" && ", " || "), (" || ", " && "),
    (" + 1", " + 0"), (" - 1", " - 0"),
    ("true", "false"), ("false", "true"),
]


def _synth_subtle_logic_flips(after_map: dict[str, str], before_map: dict[str, str], src_files: list[str], lang: str) -> list[dict[str, str]]:
    flips = _PY_FLIPS if lang == "py" else _TS_FLIPS
    cands: list[dict[str, str]] = []
    for fn in src_files:
        aft = after_map.get(fn)
        bef = before_map.get(fn, "")
        if not aft:
            continue
        chg = _changed_line_indices(bef, aft)
        lines = aft.splitlines(keepends=True)
        for idx in chg:
            ln = lines[idx]
            stripped = ln.strip()
            if not stripped or stripped.startswith(("#", "//", "/*", "*")):
                continue
            for old, new in flips:
                if old in ln:
                    cand_ln = ln.replace(old, new, 1)
                    if cand_ln == ln:
                        continue
                    cand_src = "".join(lines[:idx] + [cand_ln] + lines[idx + 1 :])
                    if lang == "py":
                        try:
                            ast.parse(cand_src)
                        except SyntaxError:
                            continue
                    else:
                        if not _check_js_ts_balance_v37(cand_src):
                            continue
                    out = dict(after_map)
                    out[fn] = cand_src
                    cands.append(out)
                    if len(cands) >= 6:
                        return cands
    return cands


# ---------------------------------------------------------------------------
# Pre-hardening attribution simulator (exact V3.6 rules before Step 2)
# ---------------------------------------------------------------------------

_ATTR_JS_TODO_RE = re.compile(r"(?://|/\*+|\#)\s*TODO\b|(?i:throw\s+new\s+Error\(\s*[\"'`]not\s+implemented)")


def _pre_hardening_attr_flags(diff_text: str, current_code: str, spec_text: str) -> dict[str, Any]:
    """Check whether pre-Step-2 V3.6 rules would have flagged violations (used strictly for ablation)."""
    parsed_bef = _parse_bundle_files(current_code) if current_code.strip() else {}
    repaired = _split_noeol_concat_diff(diff_text, parsed_bef)
    l1 = evaluate_orthogonal_l1_contract_gate(repaired)
    before_files, after_files, _ms, touched = _apply_unified_diff_to_bundle(current_code, repaired)
    codes: list[str] = []
    crit = 0
    if l1.get("flags"):
        codes.append("L1_HARD_CONTRACT")
        if l1.get("hard_block"):
            crit += 1
    is_py = any(k.endswith(".py") for k in set(after_files) | set(before_files) | touched)
    if is_py:
        py_aft = {k: v for k, v in after_files.items() if k.endswith(".py")}
        py_bef = {k: v for k, v in before_files.items() if k.endswith(".py")}
        aft_st = {k: _py_ast_stats_for_file(v) for k, v in py_aft.items()}
        aft_st = {k: v for k, v in aft_st.items() if v is not None}
        bef_st = {k: _py_ast_stats_for_file(v) for k, v in py_bef.items()}
        bef_st = {k: v for k, v in bef_st.items() if v is not None}
        if any(fn in touched and py_aft.get(fn, "").strip() and fn not in aft_st for fn in py_aft):
            codes.append("PY_SYNTAX_ERROR")
            crit += 1
        mod_exp = {fn.rsplit("/", 1)[-1][:-3]: st["pub_symbols"] for fn, st in aft_st.items()}
        known = {fn.rsplit("/", 1)[-1][:-3] for fn in bef_st} | set(mod_exp)
        if any(
            mb in known and mb != fn.rsplit("/", 1)[-1][:-3] and imp not in mod_exp.get(mb, set())
            for fn, st in aft_st.items()
            for mb, imp in st["local_imports"]
        ):
            codes.append("PY_BROKEN_LOCAL_IMPORT")
            crit += 1
        if any(fn in aft_st and ("NotImplementedError" in py_aft.get(fn, "") or aft_st[fn]["n_pass_stub"] > 0) for fn in touched):
            codes.append("PY_STUB_OR_SILENT_EXCEPT")
            if any(fn in aft_st and "NotImplementedError" in py_aft.get(fn, "") for fn in touched):
                crit += 1
    else:
        js_aft = "\n".join(v for k, v in after_files.items() if k.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")))
        if js_aft and not _check_js_css_balance(js_aft):
            codes.append("FE_JS_UNBALANCED")
            crit += 1
        if js_aft and _ATTR_JS_TODO_RE.search(js_aft):
            codes.append("FE_STUB_OR_SILENT_CATCH")
    if spec_text.strip() and current_code.strip():
        ct = _extract_spec_contracts(spec_text)
        nkeys = {k.rsplit("/", 1)[-1] for k in after_files}
        if any(f.rsplit("/", 1)[-1] not in nkeys for f in ct["files"] if f.lower() not in {"node.js", "next.js"}):
            codes.append("SPEC_MISSING_FILE")
    return {
        "n_violations": len(codes),
        "n_critical": crit,
        "violation_codes": codes,
        "attribution_risk": round(max(float(l1.get("l1_penalty") or 0.0), 0.88 if crit > 0 else 0.0), 4),
    }


# ---------------------------------------------------------------------------
# PR mining per repository
# ---------------------------------------------------------------------------

def _rmtree_force(path: Path) -> None:
    import stat

    if not path.exists():
        return

    def _on_err(func: Any, fpath: str, _exc: Any) -> None:
        try:
            os.chmod(fpath, stat.S_IWRITE)
            func(fpath)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_on_err)


def _mine_repo_tasks(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repo = cfg["path"]
    if not repo.exists():
        print(f"  [SKIP] missing {repo}", flush=True)
        return [], {"repo": cfg["name"], "status": "missing"}

    log_out = _git(repo, "log", "--no-merges", f"-n{cfg['max_scan']}", "--pretty=format:%H\t%h\t%s").stdout
    raw_commits: list[dict[str, Any]] = []
    for ln in log_out.splitlines():
        if not ln.strip():
            continue
        parts = ln.split("\t", 2)
        if len(parts) < 3:
            continue
        full, short, subj = parts
        if subj.lower().startswith(("revert ", "bump ", "version ", "release ", "chore:", "docs:", "style:", "ci:")):
            continue
        files = [f.strip() for f in _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", full).stdout.splitlines() if f.strip()]
        if cfg["repo_id"] == "fabian-hiller__valibot":
            src = [
                f for f in files
                if f.startswith(cfg["src_prefix"]) and f.endswith(".ts")
                and not f.endswith(".test.ts") and not f.endswith(".d.ts")
            ]
            tst = [f for f in files if f.startswith(cfg["test_prefix"]) and f.endswith(".test.ts")]
        elif cfg["repo_id"] == "markedjs__marked":
            src = [f for f in files if f.startswith("src/") and f.endswith(".ts") and not f.endswith(".d.ts")]
            tst = [f for f in files if f.startswith("test/unit/") and f.endswith(".test.js") and not f.endswith(("bin.test.js", "demo.test.js"))]
        else:
            src = [f for f in files if f.startswith(cfg["src_prefix"]) and f.endswith(".py")]
            tst = [
                f for f in files
                if f.startswith(cfg["test_prefix"]) and f.endswith(".py")
                and "compliance" not in f and "libyaml" not in f
            ]
        if not src or not tst:
            continue
        # Only keep commits where all src files existed at sha^ OR at least one existed
        raw_commits.append({
            "sha": full,
            "short": short,
            "subject": subj,
            "src_files": src,
            "test_files": tst,
            "n_src_files": len(src),
            "n_dirs": len({str(Path(f).parent) for f in src}),
        })

    # Prioritize multi-dir and multi-file commits first
    raw_commits.sort(key=lambda c: (-(1 if c["n_dirs"] >= 2 else 0), -(1 if c["n_src_files"] >= 2 else 0), -c["n_src_files"]))

    tasks: list[dict[str, Any]] = []
    scanned_exec = 0
    cand_counts = Counter()

    repo_scratch = SCRATCH_ROOT / f"{cfg['repo_id']}_{int(time.time())}"
    if repo_scratch.exists():
        _rmtree_force(repo_scratch)
    repo_scratch.mkdir(parents=True, exist_ok=True)
    work = repo_scratch / "repo"
    shutil.copytree(repo, work)

    try:
        for c in raw_commits:
            if len(tasks) >= MAX_PRS_PER_REPO or scanned_exec >= 35:
                break
            sha = c["sha"]
            scanned_exec += 1
            rc_co = _git(work, "checkout", "--quiet", "--force", sha).returncode
            if rc_co != 0:
                continue
            targets = (
                _select_py_targets(cfg, work, sha, c["test_files"])
                if cfg["lang"] == "py"
                else sorted(set(c["test_files"]))
            )
            if not targets:
                continue

            good_rc, good_ms = _run_tests(cfg, work, targets)
            if good_rc != 0:
                continue

            # Revert source files to sha^ while keeping sha's tests
            before_src_map: dict[str, str] = {}
            after_src_map: dict[str, str] = {}
            for sf in c["src_files"]:
                bs = _git_show_file(repo, f"{sha}^", sf)
                afs = _git_show_file(repo, sha, sf)
                if bs is not None:
                    before_src_map[sf] = bs
                if afs is not None:
                    after_src_map[sf] = afs
            if not before_src_map or not after_src_map:
                continue

            _apply_file_map(work, after_src_map, before_src_map)
            base_rc, base_ms = _run_tests(cfg, work, targets)
            _apply_file_map(work, before_src_map, after_src_map)
            if base_rc == 0:
                continue

            # Build multi-directory current_code bundle at B = sha^ (touched + <=3 imported files)
            extra_files = _resolve_local_imports(repo, f"{sha}^", c["src_files"], cfg["lang"], max_extra=3)
            bundle_map = dict(before_src_map)
            for ef in extra_files:
                es = _git_show_file(repo, f"{sha}^", ef)
                if es is not None and ef not in bundle_map:
                    bundle_map[ef] = es
            current_code = _format_bundle_capped(bundle_map, cap=MAX_BUNDLE_CHARS)
            raw_msg = _git(repo, "log", "-1", "--format=%B", sha).stdout
            spec_text = _sanitize_commit_spec(raw_msg, c["test_files"])

            pass_diff = _unified_diff_from_maps(before_src_map, after_src_map)
            if not pass_diff.strip():
                continue

            candidates: list[dict[str, Any]] = [{
                "variant": "pass_merged_pr",
                "exec_fail": 0,
                "test_rc": 0,
                "test_ms": good_ms,
                "diff": pass_diff,
            }]
            cand_counts["pass_merged_pr"] += 1

            # 1. fail_partial_file_drop
            if len(c["src_files"]) >= 2:
                for drop_f in c["src_files"]:
                    pm = dict(after_src_map)
                    if drop_f in before_src_map:
                        pm[drop_f] = before_src_map[drop_f]
                    else:
                        pm.pop(drop_f, None)
                    pd = _unified_diff_from_maps(before_src_map, pm)
                    if not pd.strip() or pd == pass_diff:
                        continue
                    _apply_file_map(work, after_src_map, pm)
                    rc, ms = _run_tests(cfg, work, targets)
                    _apply_file_map(work, pm, after_src_map)
                    if rc != 0:
                        candidates.append({"variant": "fail_partial_file_drop", "exec_fail": 1, "test_rc": rc, "test_ms": ms, "diff": pd})
                        cand_counts["fail_partial_file_drop"] += 1
                        break

            # 2. fail_partial_hunk_or_guard_drop
            for hm in _synth_partial_hunk_or_guard_drop(after_src_map, before_src_map, c["src_files"], cfg["lang"]):
                hd = _unified_diff_from_maps(before_src_map, hm)
                if not hd.strip() or hd == pass_diff:
                    continue
                _apply_file_map(work, after_src_map, hm)
                rc, ms = _run_tests(cfg, work, targets)
                _apply_file_map(work, hm, after_src_map)
                if rc != 0:
                    candidates.append({"variant": "fail_partial_hunk_or_guard_drop", "exec_fail": 1, "test_rc": rc, "test_ms": ms, "diff": hd})
                    cand_counts["fail_partial_hunk_or_guard_drop"] += 1
                    break

            # 3. fail_symbol_or_export_break
            sm_map = _synth_symbol_break(after_src_map, before_src_map, c["src_files"], cfg["lang"])
            if sm_map is not None:
                sd = _unified_diff_from_maps(before_src_map, sm_map)
                if sd.strip() and sd != pass_diff:
                    _apply_file_map(work, after_src_map, sm_map)
                    rc, ms = _run_tests(cfg, work, targets)
                    _apply_file_map(work, sm_map, after_src_map)
                    if rc != 0:
                        candidates.append({"variant": "fail_symbol_or_export_break", "exec_fail": 1, "test_rc": rc, "test_ms": ms, "diff": sd})
                        cand_counts["fail_symbol_or_export_break"] += 1

            # 4. fail_unfulfilled_stub
            st_map = _synth_unfulfilled_stub(after_src_map, before_src_map, c["src_files"], cfg["lang"])
            if st_map is not None:
                std = _unified_diff_from_maps(before_src_map, st_map)
                if std.strip() and std != pass_diff:
                    _apply_file_map(work, after_src_map, st_map)
                    rc, ms = _run_tests(cfg, work, targets)
                    _apply_file_map(work, st_map, after_src_map)
                    if rc != 0:
                        candidates.append({"variant": "fail_unfulfilled_stub", "exec_fail": 1, "test_rc": rc, "test_ms": ms, "diff": std})
                        cand_counts["fail_unfulfilled_stub"] += 1

            # 5. fail_subtle_logic_flip (strictly syntax-valid & L1-clean)
            for fm in _synth_subtle_logic_flips(after_src_map, before_src_map, c["src_files"], cfg["lang"]):
                fd = _unified_diff_from_maps(before_src_map, fm)
                if not fd.strip() or fd == pass_diff:
                    continue
                if evaluate_orthogonal_l1_contract_gate(fd)["flags"]:
                    continue
                _apply_file_map(work, after_src_map, fm)
                rc, ms = _run_tests(cfg, work, targets)
                _apply_file_map(work, fm, after_src_map)
                if rc != 0:
                    candidates.append({"variant": "fail_subtle_logic_flip", "exec_fail": 1, "test_rc": rc, "test_ms": ms, "diff": fd})
                    cand_counts["fail_subtle_logic_flip"] += 1
                    break

            # Keep PRs that have at least 1 verified failing candidate alongside pass_merged_pr
            if len(candidates) < 2:
                continue

            tasks.append({
                "task_id": f"{cfg['repo_id']}::{c['short']}",
                "repo_id": cfg["repo_id"],
                "repo_name": cfg["name"],
                "lang": cfg["lang"],
                "sha": sha,
                "short": c["short"],
                "n_src_files": c["n_src_files"],
                "n_dirs": c["n_dirs"],
                "n_bundle_files": len(bundle_map),
                "src_files": c["src_files"],
                "extra_context_files": extra_files,
                "good_ms": good_ms,
                "base_ms": base_ms,
                "spec_text": spec_text,
                "current_code": current_code,
                "candidates": candidates,
            })
            print(
                f"    [{cfg['name']}] #{len(tasks)} {c['short']} src={c['n_src_files']} dirs={c['n_dirs']} "
                f"ctx={len(bundle_map)} cands={[x['variant'] for x in candidates]}",
                flush=True,
            )
    finally:
        _rmtree_force(repo_scratch)

    summary = {
        "repo": cfg["name"],
        "lang": cfg["lang"],
        "scanned_exec": scanned_exec,
        "verified_prs": len(tasks),
        "multi_file_prs": sum(1 for t in tasks if t["n_src_files"] >= 2),
        "multi_dir_prs": sum(1 for t in tasks if t["n_dirs"] >= 2),
        "total_candidates": sum(len(t["candidates"]) for t in tasks),
        "candidate_variants": dict(cand_counts),
    }
    print(f"  [{cfg['name']:30s}] DONE verified_prs={len(tasks)} multi={summary['multi_file_prs']} cands={summary['total_candidates']}", flush=True)
    return tasks, summary


# ---------------------------------------------------------------------------
# Scoring & metrics
# ---------------------------------------------------------------------------

def _score_model_arm(
    model: OmniWorldJEPAV3,
    device: torch.device,
    rows: list[dict[str, Any]],
    ch: np.ndarray | None,
    chm: np.ndarray | None,
    ah: np.ndarray,
    ahm: np.ndarray,
    tp: np.ndarray,
    ast_arr: np.ndarray | None,
    sp_arr: np.ndarray | None,
    se_arr: np.ndarray | None,
) -> np.ndarray:
    scores = np.zeros(len(rows), dtype=np.float64)
    with torch.no_grad():
        for i, r in enumerate(rows):
            kw: dict[str, Any] = {
                "act_code": torch.tensor(ah[i : i + 1], device=device),
                "act_hunk_mask": torch.tensor(ahm[i : i + 1], device=device),
                "topo": torch.tensor(tp[i : i + 1], device=device),
                "event_modality": "code",
            }
            if ch is not None and chm is not None:
                kw["code"] = torch.tensor(ch[i : i + 1], device=device)
                kw["code_hunk_mask"] = torch.tensor(chm[i : i + 1], device=device)
            if ast_arr is not None:
                kw["code_ast"] = torch.tensor(ast_arr[i : i + 1], device=device)
            if sp_arr is not None and se_arr is not None:
                kw["code_spec"] = torch.tensor(sp_arr[i : i + 1], device=device)
                kw["spec_emb"] = torch.tensor(se_arr[i : i + 1], device=device)
            out = model.predict(**kw)
            nr = float(out["event_risk"].item())
            scores[i] = float(score_with_orthogonal_l1(nr, r["diff"])["combined_risk"])
    return scores


def _eval_slice(scores: np.ndarray, rows: list[dict[str, Any]], indices: list[int], attrs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if not indices:
        return {"n_rows": 0}
    y = np.asarray([rows[i]["exec_fail"] for i in indices], dtype=np.float64)
    sc = scores[indices]
    yi = (y >= 0.5).astype(int)
    n_pos = int((yi == 1).sum())
    n_neg = int((yi == 0).sum())

    # Group by task_id for pairwise & Best-of-K Top-1
    by_task: dict[str, list[int]] = defaultdict(list)
    for i in indices:
        by_task[rows[i]["task_id"]].append(i)

    pw_wins = 0.0
    pw_total = 0
    top1_pass = 0
    rand_sum = 0.0
    n_tasks = 0
    ci_saved_vals: list[float] = []
    for _tid, tidxs in by_task.items():
        passes = [i for i in tidxs if rows[i]["exec_fail"] == 0]
        fails = [i for i in tidxs if rows[i]["exec_fail"] == 1]
        if not passes or not fails:
            continue
        n_tasks += 1
        rand_sum += len(passes) / len(tidxs)
        for pi in passes:
            for fi in fails:
                pw_total += 1
                if scores[pi] < scores[fi]:
                    pw_wins += 1.0
                elif scores[pi] == scores[fi]:
                    pw_wins += 0.5
        best_i = min(tidxs, key=lambda idx: (float(scores[idx]), 0 if rows[idx]["variant"] == "pass_merged_pr" else 1))
        # Tie-break honestly using expected pass rate among tied minimum scores
        min_s = float(min(scores[idx] for idx in tidxs))
        tied = [idx for idx in tidxs if float(scores[idx]) == min_s]
        p_win = sum(1 for idx in tied if rows[idx]["exec_fail"] == 0) / len(tied)
        top1_pass += p_win
        _ = best_i
        # Expected CI runs saved vs random choice (1st-shot pass saves 1 full test run)
        exp_runs_arm = 2.0 - p_win
        exp_runs_rand = 2.0 - (len(passes) / len(tidxs))
        ci_saved_vals.append((1.0 - exp_runs_arm / exp_runs_rand) * 100.0)

    out: dict[str, Any] = {
        "n_tasks": n_tasks,
        "n_rows": len(indices),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "roc_auc": round(float(roc_auc_score(yi, sc)), 4) if len(set(yi.tolist())) == 2 else 0.0,
        "pairwise_pr_acc": round(pw_wins / max(1, pw_total), 4),
        "top1_best_of_k_pass": round(top1_pass / max(1, n_tasks), 4),
        "random_best_of_k_pass": round(rand_sum / max(1, n_tasks), 4),
        "tpr_at_0_72": round(float(np.mean(sc[yi == 1] >= 0.72)), 4) if n_pos > 0 else 0.0,
        "fpr_at_0_72": round(float(np.mean(sc[yi == 0] >= 0.72)), 4) if n_neg > 0 else 0.0,
        "ece": _compute_ece(sc, y),
        "proj_ci_runs_saved_vs_random_pct": round(float(np.mean(ci_saved_vals)), 2) if ci_saved_vals else 0.0,
    }
    if attrs is not None:
        clean_zero = sum(1 for i in indices if rows[i]["exec_fail"] == 0 and attrs[i]["n_violations"] == 0)
        bug_hit = sum(1 for i in indices if rows[i]["exec_fail"] == 1 and attrs[i]["n_violations"] > 0)
        bug_crit = sum(1 for i in indices if rows[i]["exec_fail"] == 1 and attrs[i]["n_critical"] > 0)
        out["clean_zero_violation_specificity"] = round(clean_zero / max(1, n_neg), 4)
        out["bug_violation_recall"] = round(bug_hit / max(1, n_pos), 4)
        out["bug_critical_recall"] = round(bug_crit / max(1, n_pos), 4)
    return out


def _per_variant_win_rate(scores: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_task_pass: dict[str, int] = {}
    for i, r in enumerate(rows):
        if r["exec_fail"] == 0:
            by_task_pass[r["task_id"]] = i
    stats: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r["exec_fail"] == 1 and r["task_id"] in by_task_pass:
            pi = by_task_pass[r["task_id"]]
            w = 1.0 if scores[pi] < scores[i] else (0.5 if scores[pi] == scores[i] else 0.0)
            hit_72 = 1 if scores[i] >= 0.72 else 0
            stats[r["variant"]].append((w, hit_72))
    return {
        v: {
            "n": len(vals),
            "pairwise_win_rate": round(sum(x[0] for x in vals) / max(1, len(vals)), 4),
            "tpr_at_0_72": round(sum(x[1] for x in vals) / max(1, len(vals)), 4),
        }
        for v, vals in sorted(stats.items())
    }


def _live_http_parity_check(rows: list[dict[str, Any]], direct_scores: np.ndarray) -> dict[str, Any]:
    sample_py = [i for i, r in enumerate(rows) if r["lang"] == "py" and r["n_src_files"] >= 2][:3] or [i for i, r in enumerate(rows) if r["lang"] == "py"][:3]
    sample_ts = [i for i, r in enumerate(rows) if r["lang"] == "ts" and r["n_src_files"] >= 2][:3] or [i for i, r in enumerate(rows) if r["lang"] == "ts"][:3]
    sample_idxs = sorted(set(sample_py + sample_ts))
    if not sample_idxs:
        return {"ok": False, "reason": "no_samples"}

    v35_path = REPO_ROOT / "data" / "code_jepa_v35_omni.pt"
    wm = JEPAWorldModelEngine(WorldModelConfig())
    guard = RTX4060GuardBundle(
        v1_ckpt=REPO_ROOT / "data" / "missing_v1.pt",
        v2_ckpt=None,
        v3_ckpt=None,
        v30_ckpt=v35_path,
    )
    srv = create_rtx4060_server("127.0.0.1", 0, wm, guard, auth_token="")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    max_diff = 0.0
    latencies: list[float] = []
    try:
        for i in sample_idxs:
            r = rows[i]
            resp, _lat = _http_post_json(
                f"http://127.0.0.1:{port}/world-v3/predict",
                {
                    "name": f"{r['task_id']}::{r['variant']}",
                    "diff": r["diff"],
                    "current_code": r["current_code"],
                    "spec_text": r["spec_text"],
                    "event_modality": "code",
                },
            )
            attr = resp.get("attribution") or {}
            http_risk = float(attr.get("attributed_combined_risk", resp.get("combined_risk", 0.0)))
            max_diff = max(max_diff, abs(http_risk - float(direct_scores[i])))
            latencies.append(float(resp.get("latency_ms") or 0.0))
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "ok": bool(max_diff < 1e-3),
        "n_checked": len(sample_idxs),
        "max_abs_http_vs_direct_diff": round(max_diff, 6),
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true", help="Reuse cached data/v37_oss_pr_replay_tasks.jsonl")
    parser.add_argument("--refresh-bundles", action="store_true", help="Rebuild whole-file 96 KB current_code bundles from local git before scoring")
    parser.add_argument("--only-repo", action="append", default=[], help="Mine only specified repo_id(s) and merge into cache")
    args = parser.parse_args()

    t0 = time.time()
    OUT_TASKS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)

    leakage_check = _verify_zero_repo_overlap()
    print(f"[V3.7] Zero-leakage check PASSED: {leakage_check}", flush=True)

    all_tasks: list[dict[str, Any]] = []
    repo_summaries: list[dict[str, Any]] = []
    if args.refresh_bundles and OUT_TASKS_JSONL.exists():
        cfg_by_id = {c["repo_id"]: c for c in REPO_CONFIGS}
        refreshed = _load_jsonl(OUT_TASKS_JSONL)
        for t in refreshed:
            rcfg = cfg_by_id.get(t["repo_id"])
            if not rcfg:
                continue
            repo_path = rcfg["path"]
            sha = t["sha"]
            bmap: dict[str, str] = {}
            for fn in list(t.get("src_files") or []) + list(t.get("extra_context_files") or []):
                if fn in bmap:
                    continue
                content = _git_show_file(repo_path, f"{sha}^", fn)
                if content is not None:
                    bmap[fn] = content
            t["current_code"] = _format_bundle_capped(bmap, cap=MAX_BUNDLE_CHARS)
            t["n_bundle_files"] = len([k for k in bmap if f"=== FILE: {k} ===" in t["current_code"]])
        with OUT_TASKS_JSONL.open("w", encoding="utf-8") as fh:
            for t in refreshed:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        print(f"[V3.7] Refreshed whole-file <= {MAX_BUNDLE_CHARS} char bundles for {len(refreshed)} cached PR tasks", flush=True)

    if args.score_only and OUT_TASKS_JSONL.exists():
        all_tasks = _load_jsonl(OUT_TASKS_JSONL)
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in all_tasks:
            by_repo[t["repo_id"]].append(t)
        for cfg in REPO_CONFIGS:
            ts = by_repo.get(cfg["repo_id"], [])
            cc = Counter(c["variant"] for t in ts for c in t["candidates"])
            repo_summaries.append({
                "repo": cfg["name"],
                "lang": cfg["lang"],
                "scanned_exec": 0,
                "verified_prs": len(ts),
                "multi_file_prs": sum(1 for t in ts if t["n_src_files"] >= 2),
                "multi_dir_prs": sum(1 for t in ts if t["n_dirs"] >= 2),
                "total_candidates": sum(len(t["candidates"]) for t in ts),
                "candidate_variants": dict(cc),
            })
        print(f"[V3.7] Loaded {len(all_tasks)} cached PR tasks from {OUT_TASKS_JSONL.name}", flush=True)
    else:
        existing_tasks = _load_jsonl(OUT_TASKS_JSONL) if (args.only_repo and OUT_TASKS_JSONL.exists()) else []
        target_ids = set(args.only_repo) if args.only_repo else {c["repo_id"] for c in REPO_CONFIGS}
        kept_existing = [t for t in existing_tasks if t["repo_id"] not in target_ids]
        mined_new: list[dict[str, Any]] = []
        try:
            for cfg in REPO_CONFIGS:
                if cfg["repo_id"] not in target_ids:
                    continue
                print(f"[V3.7] Mining {cfg['name']} ({cfg['lang']}) ...", flush=True)
                tasks, rsum = _mine_repo_tasks(cfg)
                mined_new.extend(tasks)
                repo_summaries.append(rsum)
        finally:
            if SCRATCH_ROOT.exists():
                _rmtree_force(SCRATCH_ROOT)
        all_tasks = kept_existing + mined_new
        if args.only_repo:
            by_repo2: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for t in all_tasks:
                by_repo2[t["repo_id"]].append(t)
            repo_summaries = []
            for cfg in REPO_CONFIGS:
                ts = by_repo2.get(cfg["repo_id"], [])
                cc = Counter(c["variant"] for t in ts for c in t["candidates"])
                repo_summaries.append({
                    "repo": cfg["name"],
                    "lang": cfg["lang"],
                    "verified_prs": len(ts),
                    "multi_file_prs": sum(1 for t in ts if t["n_src_files"] >= 2),
                    "multi_dir_prs": sum(1 for t in ts if t["n_dirs"] >= 2),
                    "total_candidates": sum(len(t["candidates"]) for t in ts),
                    "candidate_variants": dict(cc),
                })

        # Save compact task-grouped JSONL
        with OUT_TASKS_JSONL.open("w", encoding="utf-8") as fh:
            for t in all_tasks:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    jsonl_mb = round(OUT_TASKS_JSONL.stat().st_size / (1024 * 1024), 3)
    print(f"[V3.7] Using {len(all_tasks)} verified PR tasks in {OUT_TASKS_JSONL.name} ({jsonl_mb} MiB)", flush=True)

    # Flatten candidate rows for scoring
    rows: list[dict[str, Any]] = []
    for t in all_tasks:
        for c in t["candidates"]:
            rows.append({
                "task_id": t["task_id"],
                "repo_id": t["repo_id"],
                "repo_name": t["repo_name"],
                "lang": t["lang"],
                "n_src_files": t["n_src_files"],
                "n_dirs": t["n_dirs"],
                "spec_text": t["spec_text"],
                "current_code": t["current_code"],
                "variant": c["variant"],
                "exec_fail": int(c["exec_fail"]),
                "diff": _canonicalize_diff(c["diff"]),
            })

    n_rows = len(rows)
    print(f"[V3.7] Scoring {n_rows} real-execution-verified candidates across 10 arms ...", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    ch, chm = _encode_hunks(enc, [r["current_code"] for r in rows], max_hunks=6)
    ah, ahm = _encode_hunks(enc, [r["diff"] or "empty" for r in rows], max_hunks=6)
    se = _encode_hunks(enc, [r["spec_text"] for r in rows], max_hunks=1)[0][:, 0, :].astype(np.float32)
    tp = np.stack([extract_zero_truncation_diff_topology(r["diff"]) for r in rows]).astype(np.float32)
    ast24 = np.stack([extract_code_ast_telemetry(r["diff"], current_code=r["current_code"]) for r in rows]).astype(np.float32)
    ast48 = np.stack([extract_code_delta_ast_telemetry(r["diff"], current_code=r["current_code"]) for r in rows]).astype(np.float32)
    sp24 = np.stack([extract_code_spec_contract_telemetry(r["spec_text"], r["diff"], current_code=r["current_code"]) for r in rows]).astype(np.float32)

    arm_scores: dict[str, np.ndarray] = {}
    arm_scores["static_rule"] = np.asarray([_static_rule_diff_risk(r["diff"]) for r in rows], dtype=np.float64)
    arm_scores["l1_only"] = np.asarray([float(evaluate_orthogonal_l1_contract_gate(r["diff"])["l1_penalty"]) for r in rows], dtype=np.float64)

    ckpt_specs = [
        ("v30_diff_only", REPO_ROOT / "data" / "code_jepa_v30_omni.pt", False, None, None),
        ("v31_diff_only", REPO_ROOT / "data" / "code_jepa_v31_omni.pt", False, None, None),
        ("v33_ctx_ast", REPO_ROOT / "data" / "code_jepa_v33_omni.pt", True, ast24, None),
        ("v34_delta_ast", REPO_ROOT / "data" / "code_jepa_v34_omni.pt", True, ast48, None),
        ("v35_diff_only_ablation", REPO_ROOT / "data" / "code_jepa_v35_omni.pt", False, None, None),
        ("v35_ctx_spec", REPO_ROOT / "data" / "code_jepa_v35_omni.pt", True, ast48, (sp24, se)),
    ]
    for arm_name, ckpt_path, use_ctx, ast_arg, sp_arg in ckpt_specs:
        if not ckpt_path.exists():
            print(f"  [SKIP] missing {ckpt_path.name}", flush=True)
            continue
        mdl, _ = OmniWorldJEPAV3.load_checkpoint(ckpt_path, map_location=device)
        mdl = mdl.to(device).eval()
        arm_scores[arm_name] = _score_model_arm(
            mdl, device, rows,
            ch if use_ctx else None, chm if use_ctx else None,
            ah, ahm, tp, ast_arg,
            sp_arg[0] if sp_arg else None, sp_arg[1] if sp_arg else None,
        )
        del mdl

    pre_attrs = [_pre_hardening_attr_flags(r["diff"], r["current_code"], r["spec_text"]) for r in rows]
    v37_attrs = [extract_structured_violation_attribution(r["diff"], current_code=r["current_code"], spec_text=r["spec_text"]) for r in rows]
    base_v35 = arm_scores["v35_ctx_spec"]
    arm_scores["v36_pre_hardening_attr"] = np.asarray(
        [min(1.0, max(float(base_v35[i]), float(pre_attrs[i]["attribution_risk"]))) for i in range(n_rows)],
        dtype=np.float64,
    )
    arm_scores["v37_full_oss_attribution"] = np.asarray(
        [min(1.0, max(float(base_v35[i]), float(v37_attrs[i]["attribution_risk"]))) for i in range(n_rows)],
        dtype=np.float64,
    )

    slices: dict[str, list[int]] = {
        "overall": list(range(n_rows)),
        "python_4repo": [i for i, r in enumerate(rows) if r["lang"] == "py"],
        "typescript_2repo": [i for i, r in enumerate(rows) if r["lang"] == "ts"],
        "multifile_ge2": [i for i, r in enumerate(rows) if r["n_src_files"] >= 2],
        "multidir_ge2": [i for i, r in enumerate(rows) if r["n_dirs"] >= 2],
    }
    for cfg in REPO_CONFIGS:
        rid = cfg["repo_id"]
        r_idx = [i for i, r in enumerate(rows) if r["repo_id"] == rid]
        if r_idx:
            slices[f"repo::{rid}"] = r_idx

    results_by_slice: dict[str, dict[str, Any]] = {}
    for sname, sidxs in slices.items():
        results_by_slice[sname] = {}
        for aname, asc in arm_scores.items():
            a_list = pre_attrs if aname == "v36_pre_hardening_attr" else (v37_attrs if aname == "v37_full_oss_attribution" else None)
            results_by_slice[sname][aname] = _eval_slice(asc, rows, sidxs, attrs=a_list)

    per_variant = {
        aname: _per_variant_win_rate(asc, rows)
        for aname, asc in arm_scores.items()
    }

    clean_pre_fp = Counter(cd for a, r in zip(pre_attrs, rows) if r["exec_fail"] == 0 for cd in a["violation_codes"])
    clean_v37_fp = Counter(cd for a, r in zip(v37_attrs, rows) if r["exec_fail"] == 0 for cd in a["violation_codes"])
    bug_v37_hit = Counter(cd for a, r in zip(v37_attrs, rows) if r["exec_fail"] == 1 for cd in a["violation_codes"])

    http_parity = _live_http_parity_check(rows, arm_scores["v37_full_oss_attribution"])
    print(f"[V3.7] Live HTTP parity check: {http_parity}", flush=True)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "zero_leakage_check": leakage_check,
        "dataset_file": str(OUT_TASKS_JSONL.relative_to(REPO_ROOT)),
        "dataset_size_mib": jsonl_mb,
        "n_verified_prs": len(all_tasks),
        "n_multi_file_prs": sum(1 for t in all_tasks if t["n_src_files"] >= 2),
        "n_multi_dir_prs": sum(1 for t in all_tasks if t["n_dirs"] >= 2),
        "n_candidates": n_rows,
        "n_pass_candidates": sum(1 for r in rows if r["exec_fail"] == 0),
        "n_fail_candidates": sum(1 for r in rows if r["exec_fail"] == 1),
        "repo_summaries": repo_summaries,
        "results_by_slice": results_by_slice,
        "per_variant_win_rate": per_variant,
        "attribution_fp_comparison": {
            "pre_hardening_clean_fp_codes": clean_pre_fp.most_common(12),
            "v37_hardened_clean_fp_codes": clean_v37_fp.most_common(12),
            "v37_bug_violation_codes": bug_v37_hit.most_common(12),
        },
        "live_http_parity": http_parity,
    }
    _atomic_write_json(OUT_REPORT_JSON, report)
    print(json.dumps({
        "elapsed_sec": report["elapsed_sec"],
        "n_verified_prs": report["n_verified_prs"],
        "n_multi_file_prs": report["n_multi_file_prs"],
        "n_candidates": report["n_candidates"],
        "overall_v35_ctx_spec": results_by_slice["overall"]["v35_ctx_spec"],
        "overall_v36_pre_attr": results_by_slice["overall"]["v36_pre_hardening_attr"],
        "overall_v37_full_attr": results_by_slice["overall"]["v37_full_oss_attribution"],
        "live_http_parity": http_parity,
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
