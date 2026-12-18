"""Sprint 3: Zero-Shot Executable Multi-File Sandbox Patch Ranking Benchmark (RTX 4060 Code-JEPA).

Tests the 21M UniXcoder Code-JEPA world model (`code_jepa_unixcoder_21M_best.pt`, trained ONLY on
GitHub open-source commits) ZERO-SHOT on completely unseen local multi-file Python repositories
(`FRONTIER_TASKS` + `FRONTIER_ULTRA_TASKS`), verifying EVERY candidate patch against real `unittest`
public & hidden test suites!

For each repository, builds real executable candidate patches:
  1. `golden_fix`: full reference fix (verified PASS on BOTH `tests/` and `hidden_tests/`)
  2. `partial_mirage`: applies only half of changed files/hunks (verified FAIL on `hidden_tests/`)
  3. `guard_ablation_bug`: drops an edge-case guard/check on top of the fix (verified FAIL on `hidden_tests/`)
  4. `reverse_regression`: reverts the reference fix back to buggy baseline (verified FAIL on `hidden_tests/`)

Compares 10-ms Zero-Shot Code-JEPA ranking (ZERO test execution!) vs Random & Diff-Size heuristics.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "packages" / "world-model" / "src"
for _p in (str(BENCH_DIR), str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_tasks import (  # noqa: E402
    FRONTIER_TASKS,
    FrontierTask,
    inject_hidden_tests,
    materialize_public_task,
    run_unittest_dir,
)
from frontier_ultra_tasks import FRONTIER_ULTRA_TASKS  # noqa: E402
from jepa_patch_guard import CodeJEPAPatchGuard  # noqa: E402


def _make_unified_diff(before_files: dict[str, str], after_files: dict[str, str]) -> str:
    chunks: list[str] = []
    for rel in sorted(set(before_files.keys()) | set(after_files.keys())):
        b = before_files.get(rel, "")
        a = after_files.get(rel, "")
        if b == a:
            continue
        diff = difflib.unified_diff(
            b.splitlines(keepends=True),
            a.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            n=1,
        )
        chunks.append("".join(diff))
    return "\n".join(chunks).strip()


def _verify_candidate_in_sandbox(task: FrontierTask, overlay: dict[str, str]) -> tuple[bool, bool, float]:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        materialize_public_task(task, repo)
        for rel, content in overlay.items():
            target = repo / rel.replace("\\", "/").lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        pub_ok, _, _, _ = run_unittest_dir(repo, "tests", timeout_sec=12.0)
        inject_hidden_tests(task, repo)
        hid_ok, _, _, _ = run_unittest_dir(repo, "hidden_tests", timeout_sec=15.0)
    return pub_ok, hid_ok, round((time.time() - t0) * 1000.0, 1)


def _flip_operator_same_size(src: str) -> str:
    """Create a ZERO-line-count-bias semantic bug (exact same added==deleted line count!)."""
    lines = src.splitlines(keepends=True)
    swaps = (("<=", "<"), (">=", ">"), ("==", "!="), (" + 1", " - 1"), (" and ", " or "))
    for old, new in swaps:
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("#"):
                continue
            if old in ln:
                lines[i] = ln.replace(old, new, 1)
                return "".join(lines)
    return src


def _ablate_guard_line(src: str) -> str:
    """Create a realistic subtle bug by removing or weakening one guard/comparison in source code."""
    lines = src.splitlines(keepends=True)
    # Strategy 1: drop an `if ... raise ...` or early `return` guard
    for i in range(len(lines) - 1):
        ln = lines[i]
        nxt = lines[i + 1]
        if re.match(r"^\s+if\s+.+:\s*$", ln) and re.match(r"^\s+(raise|return|continue|break)\b", nxt):
            return "".join(lines[:i] + lines[i + 2 :])
    # Strategy 2: flip a boundary operator (`<=` <-> `<`, `>=` <-> `>`, `==` <-> `!=`)
    for i, ln in enumerate(lines):
        if "<=" in ln:
            lines[i] = ln.replace("<=", "<", 1)
            return "".join(lines)
        if ">=" in ln:
            lines[i] = ln.replace(">=", ">", 1)
            return "".join(lines)
    return src


def build_task_candidates(task: FrontierTask) -> list[dict[str, Any]]:
    changed_rels = [
        rel
        for rel, ref_c in sorted(task.reference_solution.items())
        if task.public_files.get(rel, "") != ref_c
    ]
    if not changed_rels:
        return []

    base_changed = {rel: task.public_files.get(rel, "") for rel in changed_rels}
    ref_changed = {rel: task.reference_solution[rel] for rel in changed_rels}

    cands: list[dict[str, Any]] = []

    # 1. Golden full fix (base -> ref)
    diff_gold = _make_unified_diff(base_changed, ref_changed)
    pub_g, hid_g, ms_g = _verify_candidate_in_sandbox(task, ref_changed)
    cands.append({
        "kind": "golden_fix",
        "diff": diff_gold,
        "pub_ok": pub_g,
        "hid_ok": hid_g,
        "test_ms": ms_g,
    })

    # 2. Reverse regression (ref -> base): real human-designed bug re-injection
    diff_rev = _make_unified_diff(ref_changed, base_changed)
    pub_r, hid_r, ms_r = _verify_candidate_in_sandbox(task, base_changed)
    cands.append({
        "kind": "reverse_regression",
        "diff": diff_rev,
        "pub_ok": pub_r,
        "hid_ok": hid_r,
        "test_ms": ms_r,
    })

    # 3. Guard ablation bug applied on top of reference (ref -> ablated_ref)
    ab_changed = dict(ref_changed)
    mutated = False
    for rel in changed_rels:
        ab = _ablate_guard_line(ref_changed[rel])
        if ab != ref_changed[rel]:
            ab_changed[rel] = ab
            mutated = True
            break
    if mutated:
        diff_ab = _make_unified_diff(ref_changed, ab_changed)
        pub_a, hid_a, ms_a = _verify_candidate_in_sandbox(task, ab_changed)
        if not hid_a:
            cands.append({
                "kind": "guard_ablation_mirage" if pub_a else "guard_ablation_bug",
                "diff": diff_ab,
                "pub_ok": pub_a,
                "hid_ok": hid_a,
                "test_ms": ms_a,
            })

    # 3b. Size-controlled semantic bug on top of base->ref (exact same net lines as golden_fix, defeats SizeBaseline!)
    sem_bug_changed = dict(ref_changed)
    sem_mut = False
    for rel in changed_rels:
        sb = _flip_operator_same_size(ref_changed[rel])
        if sb != ref_changed[rel]:
            sem_bug_changed[rel] = sb
            sem_mut = True
            break
    if sem_mut:
        # Both golden_fix (base->ref) and sem_bug_fix (base->sem_bug_changed) have IDENTICAL added/deleted counts!
        diff_sem = _make_unified_diff(base_changed, sem_bug_changed)
        pub_s, hid_s, ms_s = _verify_candidate_in_sandbox(task, sem_bug_changed)
        if not hid_s and diff_sem != diff_gold:
            cands.append({
                "kind": "same_size_semantic_mirage" if pub_s else "same_size_semantic_bug",
                "diff": diff_sem,
                "pub_ok": pub_s,
                "hid_ok": hid_s,
                "test_ms": ms_s,
            })

    # 4. Partial fix (only fix first half of changed files -> real incomplete fix)
    if len(changed_rels) >= 2:
        half = changed_rels[: len(changed_rels) // 2]
        part_overlay = {rel: (ref_changed[rel] if rel in half else base_changed[rel]) for rel in changed_rels}
        diff_part = _make_unified_diff(ref_changed, part_overlay)
        pub_p, hid_p, ms_p = _verify_candidate_in_sandbox(task, part_overlay)
        if not hid_p and diff_part:
            cands.append({
                "kind": "partial_regression_mirage" if pub_p else "partial_regression",
                "diff": diff_part,
                "pub_ok": pub_p,
                "hid_ok": hid_p,
                "test_ms": ms_p,
            })

    return cands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sprint 3: Zero-Shot Executable Sandbox Patch Ranking.")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "data" / "code_jepa_unixcoder_21M_best.pt")
    parser.add_argument("--encoder", type=str, default="microsoft/unixcoder-base")
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "data" / "last_sprint3_sandbox_ranking.json")
    args = parser.parse_args(argv)

    all_tasks = list(FRONTIER_TASKS) + list(FRONTIER_ULTRA_TASKS)
    print(f"Sprint 3: Evaluating ZERO-SHOT 21M UniXcoder Code-JEPA on {len(all_tasks)} unseen executable repos ...", flush=True)
    guard = CodeJEPAPatchGuard(ckpt_path=args.ckpt, encoder_name=args.encoder)

    task_reports: list[dict[str, Any]] = []
    all_y_fail: list[int] = []
    all_jepa_risk: list[float] = []
    all_size_risk: list[float] = []
    top1_jepa = 0
    mrr_jepa = 0.0
    top1_rand_exp = 0.0
    jepa_ms_list: list[float] = []
    test_ms_list: list[float] = []
    mirage_caught = 0
    mirage_total = 0

    for idx, task in enumerate(all_tasks, 1):
        cands = build_task_candidates(task)
        if len(cands) < 2 or not any(c["hid_ok"] for c in cands):
            continue

        scored: list[dict[str, Any]] = []
        for c in cands:
            s = guard.score_diff(c["diff"], name=c["kind"])
            jepa_ms_list.append(float(s["latency_ms"]))
            test_ms_list.append(float(c["test_ms"]))
            y_fail = 0 if c["hid_ok"] else 1
            all_y_fail.append(y_fail)
            all_jepa_risk.append(float(s["regression_risk"]))
            all_size_risk.append(float(s["deleted"] - s["added"]))
            scored.append({**c, "jepa_risk": float(s["regression_risk"]), "latency_ms": float(s["latency_ms"]), "flags": s["structural_flags"]})

        # Rank safest (lowest risk) first
        scored.sort(key=lambda x: x["jepa_risk"])
        gold_rank = next(i + 1 for i, x in enumerate(scored) if x["hid_ok"])
        gold_risk = next(x["jepa_risk"] for x in scored if x["hid_ok"])
        if gold_rank == 1:
            top1_jepa += 1
        mrr_jepa += 1.0 / gold_rank
        top1_rand_exp += 1.0 / len(scored)

        for x in scored:
            if x["pub_ok"] and not x["hid_ok"]:
                mirage_total += 1
                if x["jepa_risk"] > gold_risk:
                    mirage_caught += 1

        task_reports.append({
            "task": task.name,
            "category": task.category,
            "n_candidates": len(scored),
            "golden_rank": gold_rank,
            "candidates": [
                {
                    "kind": x["kind"],
                    "pub_ok": x["pub_ok"],
                    "hid_ok": x["hid_ok"],
                    "jepa_risk": x["jepa_risk"],
                    "latency_ms": x["latency_ms"],
                    "test_ms": x["test_ms"],
                }
                for x in scored
            ],
        })
        print(
            f"  [{idx:02d}/{len(all_tasks)}] {task.name:28s} | cands={len(scored)} | "
            f"GoldenRank=#{gold_rank} | risks={[(x['kind'][:10], round(x['jepa_risk'],3), 'OK' if x['hid_ok'] else 'FAIL') for x in scored]}",
            flush=True,
        )

    n_eval = max(1, len(task_reports))
    auc_jepa = float(roc_auc_score(all_y_fail, all_jepa_risk)) if len(set(all_y_fail)) > 1 else 0.5
    auc_size = float(roc_auc_score(all_y_fail, all_size_risk)) if len(set(all_y_fail)) > 1 else 0.5
    mean_jepa_ms = float(np.mean(jepa_ms_list)) if jepa_ms_list else 0.0
    mean_test_ms = float(np.mean(test_ms_list)) if test_ms_list else 0.0

    summary = {
        "tasks_evaluated": len(task_reports),
        "total_executable_patches": len(all_y_fail),
        "zero_shot_top1_acc": round(top1_jepa / n_eval, 4),
        "random_expected_top1": round(top1_rand_exp / n_eval, 4),
        "zero_shot_mrr": round(mrr_jepa / n_eval, 4),
        "hidden_failure_auc_jepa": round(auc_jepa, 4),
        "hidden_failure_auc_diffsize_baseline": round(auc_size, 4),
        "public_mirages_detected": mirage_caught,
        "public_mirages_total": mirage_total,
        "mean_jepa_latency_ms": round(mean_jepa_ms, 2),
        "mean_sandbox_test_ms": round(mean_test_ms, 1),
        "speedup_vs_test_execution": round(mean_test_ms / max(mean_jepa_ms, 0.1), 1),
        "task_reports": task_reports,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SPRINT 3 ZERO-SHOT EXECUTABLE SANDBOX SUMMARY ===")
    print(
        f"  Repos={summary['tasks_evaluated']} Patches={summary['total_executable_patches']} | "
        f"Top-1={summary['zero_shot_top1_acc']:.4f} (Random={summary['random_expected_top1']:.4f}) | "
        f"MRR={summary['zero_shot_mrr']:.4f} | HiddenFail-AUC={summary['hidden_failure_auc_jepa']:.4f} "
        f"(SizeBaseline={summary['hidden_failure_auc_diffsize_baseline']:.4f}) | "
        f"PublicMirages={mirage_caught}/{mirage_total} | "
        f"Latency={summary['mean_jepa_latency_ms']}ms vs Test={summary['mean_sandbox_test_ms']}ms ({summary['speedup_vs_test_execution']}x faster)"
    )
    print(f"DONE -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
