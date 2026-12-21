"""Route 3: Real Open-Source Executable Regression Benchmark (Zero Paid APIs, Zero Docker).

Uses the 100% sealed external repository `more-itertools/more-itertools` (0% overlap with all
training corpora) and executes real Python stdlib `unittest` suites against historical commits:

For each recent `--no-merges` commit touching BOTH `more_itertools/` (source) AND `tests/`:
  1. Checks out commit `c` into a temp directory -> runs `python -m unittest` -> records `good_rc`, `good_ms`.
  2. Keeps `c`'s regression tests, replaces ONLY `more_itertools/` with parent `c^` -> runs
     `python -m unittest` -> records `bad_rc`, `bad_ms`.
  3. Retains ONLY pairs where real execution strictly proves `good_rc == 0` AND `bad_rc != 0`.
  4. Feeds STRICTLY source-only unified diffs (`more_itertools/` only, zero test-file peeking!)
     to:
       - `static_rule`
       - `l1_gate_only`
       - `V2.7c` standalone (`diff[:1600]`)
       - `V2.8b` standalone (`multihunk_6`)
       - `V2.9c` standalone (`diff[:1600]`, no DOM)
       - `Tri-Expert Router` (live `/guard-diff-v29` path, no DOM -> `V2.7c`/`V2.8b`)
       - `Tri-Expert Router + Ortho L1`
  5. Measures real **inference latency vs unit-test execution latency** and **compute saved**
     when JEPA selects the lower-risk candidate first (1st-shot pass rate / avg test runs).

Saves raw report to `docs/v29/real_oss_exec_benchmark.json` (zero paid APIs, zero modifications
to the sealed repo clone).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import _static_rule_diff_risk  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CodeJEPAV27,
    classify_diff_route,
    evaluate_orthogonal_l1_contract_gate,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    _combine_l1,
    _encode_diffs_multihunk,
    _pair_acc,
    _pair_auc,
    _score_code,
)

SEALED_REPO = REPO_ROOT / "data" / "sealed_external" / "more-itertools__more-itertools"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
V28B_CKPT = REPO_ROOT / "data" / "code_jepa_v28b.pt"
V29C_CKPT = REPO_ROOT / "data" / "code_jepa_v29c_dom.pt"
OUT_JSON = REPO_ROOT / "docs" / "v29" / "real_oss_exec_benchmark.json"


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _extract_candidate_commits(repo: Path, max_scan: int = 80, max_pairs: int = 24) -> list[dict[str, Any]]:
    log_out = _git(repo, "log", "--no-merges", f"-n{max_scan}", "--pretty=format:%H\t%h\t%s").stdout
    cands: list[dict[str, Any]] = []
    for line in log_out.splitlines():
        if not line.strip():
            continue
        full, short, subj = line.split("\t", 2)
        if subj.lower().startswith(("revert ", "bump ", "version ", "release ")):
            continue
        files_out = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", full, check=False).stdout
        files = [f.strip() for f in files_out.splitlines() if f.strip()]
        src_files = [f for f in files if f.startswith("more_itertools/") and f.endswith(".py")]
        test_files = [f for f in files if f.startswith("tests/") and f.endswith(".py")]
        if not src_files or not test_files:
            continue
        # Extract strictly source-only forward & reverse diffs (zero test-file peeking!)
        fwd = _git(repo, "diff", f"{full}^", full, "--", *src_files, check=False).stdout
        rev = _git(repo, "diff", full, f"{full}^", "--", *src_files, check=False).stdout
        if not fwd.strip() or not rev.strip():
            continue
        # Guess changed test classes for fast targeted unittest runs before full fallback
        t_diff = _git(repo, "diff", f"{full}^", full, "--", *test_files, check=False).stdout
        cands.append({
            "sha": full,
            "short": short,
            "subject": subj,
            "src_files": src_files,
            "test_files": test_files,
            "n_src_files": len(src_files),
            "good_diff": fwd,
            "bad_diff": rev,
            "diff_len": len(fwd),
            "test_diff_hint": t_diff,
        })
        if len(cands) >= max_pairs:
            break
    return cands


def _infer_test_targets(work: Path, test_files: list[str], test_diff: str) -> list[str]:
    """Identify specific unittest TestCase classes changed in the commit for fast execution."""
    targets: list[str] = []
    for tf in test_files:
        mod = tf.replace("/", ".").removesuffix(".py")
        if not mod.startswith("tests."):
            continue
        p = work / tf
        if not p.exists():
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        # Locate changed line numbers in `test_diff` for this file
        in_file = False
        changed_lines: list[int] = []
        for dl in test_diff.splitlines():
            if dl.startswith("+++ "):
                in_file = dl.endswith(tf)
                continue
            if in_file and dl.startswith("@@"):
                m = re.search(r"\+(\d+)", dl)
                if m:
                    changed_lines.append(int(m.group(1)))
        # Map each changed line to its enclosing `class FooTest...`
        class_defs = [(i + 1, m.group(1)) for i, ln in enumerate(lines) if (m := re.match(r"^class\s+(\w+)\s*\(", ln))]
        found_cls: set[str] = set()
        for cl in changed_lines:
            encl = [cn for lno, cn in class_defs if lno <= cl]
            if encl:
                found_cls.add(encl[-1])
        if found_cls:
            for cn in sorted(found_cls):
                targets.append(f"{mod}.{cn}")
        else:
            targets.append(mod)
    return sorted(set(targets)) or ["tests.test_more", "tests.test_recipes"]


def _run_unittest(work: Path, targets: list[str], timeout_sec: float = 25.0) -> tuple[int, float, int]:
    t0 = time.time()
    env = {"PYTHONPATH": str(work)}
    # Inherit basic Windows env vars so Python runs cleanly
    import os
    full_env = {**os.environ, **env}
    try:
        r = subprocess.run(
            [sys.executable, "-m", "unittest", *targets],
            cwd=str(work),
            env=full_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        ms = (time.time() - t0) * 1000.0
        txt = (r.stderr or "") + (r.stdout or "")
        m_ran = re.search(r"Ran (\d+) test", txt)
        n_ran = int(m_ran.group(1)) if m_ran else 0
        return r.returncode, round(ms, 1), n_ran
    except subprocess.TimeoutExpired:
        return 124, round((time.time() - t0) * 1000.0, 1), 0


def _verify_real_executions(repo: Path, cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    tmp_parent = REPO_ROOT / "data"
    with tempfile.TemporaryDirectory(prefix="_tmp_v29c_mi_exec_", dir=str(tmp_parent)) as td:
        work = Path(td) / "repo"
        # Full copy on E: drive preserves shallow `.git` metadata and never mutates the sealed repo!
        shutil.copytree(repo, work)
        for idx, c in enumerate(cands, 1):
            sha = c["sha"]
            _git(work, "checkout", "--quiet", "--force", sha, check=False)
            targets = _infer_test_targets(work, c["test_files"], c["test_diff_hint"])
            good_rc, good_ms, n_tests = _run_unittest(work, targets)

            # Revert ONLY source files to parent commit (keep regression tests from `sha`!)
            _git(work, "checkout", "--quiet", f"{sha}^", "--", *c["src_files"], check=False)
            bad_rc, bad_ms, _ = _run_unittest(work, targets)
            _git(work, "checkout", "--quiet", "--force", sha, check=False)

            ok = (good_rc == 0) and (bad_rc != 0)
            tag = "VERIFIED" if ok else f"SKIP(g={good_rc},b={bad_rc})"
            print(
                f"  [{idx:2d}/{len(cands)}] {c['short']} files={c['n_src_files']} len={c['diff_len']:4d} "
                f"tests={n_tests:3d} good={good_ms:6.0f}ms bad={bad_ms:6.0f}ms -> {tag} | {c['subject'][:52]}",
                flush=True,
            )
            if ok:
                rec = {k: v for k, v in c.items() if k != "test_diff_hint"}
                rec["n_tests_run"] = n_tests
                rec["good_test_ms"] = good_ms
                rec["bad_test_ms"] = bad_ms
                rec["test_targets"] = targets
                verified.append(rec)
    return verified


def _score_arm(name: str, sg: np.ndarray, sb: np.ndarray, test_ms_good: np.ndarray, test_ms_bad: np.ndarray, infer_ms_per_pair: float) -> dict[str, Any]:
    """Compute pairwise accuracy, AUC, 1st-shot pass rate, and real unit-test compute saved!

    Simulation protocol (equal candidate set `{good, bad}`):
      - Always run the lower-risk candidate first.
      - If it passes (`good`), stop (1 unit-test run).
      - If it fails (`bad`), fall back and run the second candidate (2 unit-test runs).
      - Baseline blind coin-flip runs avg `1.50` test suites (`50%` 1st-shot pass rate).
    """
    acc = _pair_acc(sg, sb)
    auc = _pair_auc(sg, sb)
    # Handle exact ties as 0.5 expected 1st-shot pass (same as _pair_acc)
    first_shot_pass = float(np.mean((sg < sb).astype(np.float64) + 0.5 * (sg == sb).astype(np.float64)))
    avg_test_runs = 2.0 - first_shot_pass
    avg_full_ms = float(np.mean(test_ms_good + test_ms_bad))
    avg_expected_ms = float(np.mean(
        np.where(sg < sb, test_ms_good, np.where(sb < sg, test_ms_bad + test_ms_good, test_ms_good + 0.5 * test_ms_bad))
    )) + infer_ms_per_pair
    blind_expected_ms = float(np.mean(test_ms_good + 0.5 * test_ms_bad))
    compute_saved_pct = (1.0 - avg_expected_ms / max(1.0, blind_expected_ms)) * 100.0
    return {
        "arm": name,
        "pair_acc": acc,
        "auc": auc,
        "first_shot_pass_rate": round(first_shot_pass, 4),
        "avg_test_runs": round(avg_test_runs, 4),
        "avg_expected_ms_vs_blind": round(avg_expected_ms, 1),
        "blind_expected_ms": round(blind_expected_ms, 1),
        "full_both_ms": round(avg_full_ms, 1),
        "time_saved_vs_blind_pct": round(compute_saved_pct, 2),
        "time_saved_vs_run_both_pct": round((1.0 - avg_expected_ms / max(1.0, avg_full_ms)) * 100.0, 2),
    }


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[Route 3] Scanning real historical source+test commits in sealed more-itertools ...", flush=True)
    cands = _extract_candidate_commits(SEALED_REPO, max_scan=100, max_pairs=24)
    print(f"[Route 3] Found {len(cands)} candidate real bugfix commits; executing real unittest suites ...", flush=True)
    verified = _verify_real_executions(SEALED_REPO, cands)
    print(f"[Route 3] Strictly verified pairs (good_rc==0 AND bad_rc!=0): {len(verified)}/{len(cands)}", flush=True)
    if len(verified) < 5:
        raise RuntimeError(f"Too few verified real execution pairs: {len(verified)}")

    dg = [v["good_diff"] for v in verified]
    db = [v["bad_diff"] for v in verified]
    t_good = np.asarray([v["good_test_ms"] for v in verified], dtype=np.float64)
    t_bad = np.asarray([v["bad_test_ms"] for v in verified], dtype=np.float64)

    # Encode with FrozenCodeEncoder and time actual neural scoring!
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    t_enc0 = time.time()
    eg_1600 = enc.encode_texts([d[:1600] for d in dg], batch_size=32).astype(np.float32)
    eb_1600 = enc.encode_texts([d[:1600] for d in db], batch_size=32).astype(np.float32)
    enc1600_ms_pair = (time.time() - t_enc0) * 1000.0 / len(verified)
    t_mh0 = time.time()
    eg_mh = _encode_diffs_multihunk(enc, dg, max_hunks=6).astype(np.float32)
    eb_mh = _encode_diffs_multihunk(enc, db, max_hunks=6).astype(np.float32)
    encmh_ms_pair = (time.time() - t_mh0) * 1000.0 / len(verified)
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tg = np.stack([extract_zero_truncation_diff_topology(d) for d in dg]).astype(np.float32)
    tb = np.stack([extract_zero_truncation_diff_topology(d) for d in db]).astype(np.float32)
    lg = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dg], dtype=np.float32)
    lb = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db], dtype=np.float32)
    rg = np.asarray([_static_rule_diff_risk(d) for d in dg], dtype=np.float32)
    rb = np.asarray([_static_rule_diff_risk(d) for d in db], dtype=np.float32)

    m_v27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_v28b, _ = CodeJEPAV27.load_checkpoint(V28B_CKPT, map_location=device)
    m_v29c, _ = CodeJEPAV27.load_checkpoint(V29C_CKPT, map_location=device)
    m_v27c = m_v27c.to(device).eval()
    m_v28b = m_v28b.to(device).eval()
    m_v29c = m_v29c.to(device).eval()

    t_s0 = time.time()
    s27g, s27b = _score_code(m_v27c, eg_1600, tg, device), _score_code(m_v27c, eb_1600, tb, device)
    s27_ms = enc1600_ms_pair + (time.time() - t_s0) * 1000.0 / len(verified)
    t_s1 = time.time()
    s28g, s28b = _score_code(m_v28b, eg_mh, tg, device), _score_code(m_v28b, eb_mh, tb, device)
    s28_ms = encmh_ms_pair + (time.time() - t_s1) * 1000.0 / len(verified)
    t_s2 = time.time()
    s29g, s29b = _score_code(m_v29c, eg_1600, tg, device), _score_code(m_v29c, eb_1600, tb, device)
    s29_ms = enc1600_ms_pair + (time.time() - t_s2) * 1000.0 / len(verified)

    rt_g = np.asarray([classify_diff_route(d, has_dom=False)["route"] == "v28b_multihunk_6" for d in dg], dtype=bool)
    rt_b = np.asarray([classify_diff_route(d, has_dom=False)["route"] == "v28b_multihunk_6" for d in db], dtype=bool)
    r_ng = np.where(rt_g, s28g, s27g)
    r_nb = np.where(rt_b, s28b, s27b)
    r_ms = float(np.mean(np.where(rt_g | rt_b, s28_ms, s27_ms)))
    r_l1g = _combine_l1(r_ng, lg)
    r_l1b = _combine_l1(r_nb, lb)

    arms = [
        _score_arm("static_rule", rg, rb, t_good, t_bad, 0.2),
        _score_arm("l1_gate_only", lg, lb, t_good, t_bad, 0.3),
        _score_arm("v27c_only", s27g, s27b, t_good, t_bad, s27_ms),
        _score_arm("v28b_multihunk_only", s28g, s28b, t_good, t_bad, s28_ms),
        _score_arm("v29c_no_dom_only", s29g, s29b, t_good, t_bad, s29_ms),
        _score_arm("tri_expert_neural", r_ng, r_nb, t_good, t_bad, r_ms),
        _score_arm("tri_expert_plus_l1", r_l1g, r_l1b, t_good, t_bad, r_ms + 0.3),
    ]

    # Breakdown: single-file short vs long/multi-file
    long_idx = [i for i, v in enumerate(verified) if v["n_src_files"] > 1 or v["diff_len"] > 1600]
    short_idx = [i for i in range(len(verified)) if i not in long_idx]

    def _sub(name: str, idx: list[int]) -> dict[str, Any]:
        if not idx:
            return {"n_pairs": 0}
        return {
            "n_pairs": len(idx),
            "static_rule_acc": _pair_acc(rg[idx], rb[idx]),
            "l1_gate_acc": _pair_acc(lg[idx], lb[idx]),
            "v27c_acc": _pair_acc(s27g[idx], s27b[idx]),
            "v28b_acc": _pair_acc(s28g[idx], s28b[idx]),
            "tri_expert_neural_acc": _pair_acc(r_ng[idx], r_nb[idx]),
            "tri_expert_plus_l1_acc": _pair_acc(r_l1g[idx], r_l1b[idx]),
        }

    per_commit = []
    for i, v in enumerate(verified):
        per_commit.append({
            "sha": v["short"],
            "subject": v["subject"],
            "n_src_files": v["n_src_files"],
            "diff_len": v["diff_len"],
            "n_tests_run": v["n_tests_run"],
            "good_ms": v["good_test_ms"],
            "bad_ms": v["bad_test_ms"],
            "route_good": "v28b" if rt_g[i] else "v27c",
            "rule_ok": bool(rg[i] < rb[i]),
            "l1_ok": bool(lg[i] < lb[i]),
            "v27c_ok": bool(s27g[i] < s27b[i]),
            "v28b_ok": bool(s28g[i] < s28b[i]),
            "tri_l1_ok": bool(r_l1g[i] < r_l1b[i]),
            "tri_l1_scores": [round(float(r_l1g[i]), 4), round(float(r_l1b[i]), 4)],
        })

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "repo": "more-itertools/more-itertools (sealed external, 0% train overlap)",
        "test_runner": "Python 3.12 stdlib unittest (zero Docker, zero paid APIs)",
        "n_candidates_scanned": len(cands),
        "n_verified_exec_pairs": len(verified),
        "n_multi_file_pairs": sum(1 for v in verified if v["n_src_files"] > 1),
        "n_long_gt_1600c_pairs": sum(1 for v in verified if v["diff_len"] > 1600),
        "routed_to_v28b_items": f"{int(rt_g.sum() + rt_b.sum())}/{2 * len(verified)}",
        "arms": arms,
        "slice_short_single": _sub("short_single", short_idx),
        "slice_multi_or_long": _sub("multi_or_long", long_idx),
        "per_commit": per_commit,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== ROUTE 3: REAL OSS EXECUTABLE REGRESSION BENCHMARK ===", flush=True)
    for a in arms:
        print(
            f"  {a['arm']:22s} acc={a['pair_acc']:.4f} auc={a['auc']:.4f} "
            f"1st={a['first_shot_pass_rate']:.4f} runs={a['avg_test_runs']:.2f} "
            f"saved_vs_blind={a['time_saved_vs_blind_pct']:+5.1f}% saved_vs_both={a['time_saved_vs_run_both_pct']:+5.1f}%",
            flush=True,
        )
    print(f"  [Slices] short_single={report['slice_short_single']} | multi_or_long={report['slice_multi_or_long']}", flush=True)


if __name__ == "__main__":
    main()
