"""Live Closed-Loop LLM Decision Benchmark for V3.0c + dsh-jepa-plugin (Zero Paid APIs).

Starts a real localhost `rtx4060_jepa_guard_server.py` instance mounting `V3.0c`
(`data/code_jepa_v30c_omni.pt`) on the RTX 4060 GPU and evaluates four closed-loop scenarios:

  - Loop A: Live multi-candidate code patch selection across 43 real executable Python pairs
            (`more-itertools`, `jmespath`, `tomli`), verified with real stdlib `unittest`.
            Compares `blind_llm_50_50`, `static_rule_gate`, `legacy_guard_diff_http`, and
            `v30c_live_http` with full error analysis for future `V3.0d`.
  - Loop B: Live frontend DOM pre-edit gate across 104 OOD edits on 13 unseen real OSS web
            apps (`split == "ood"` in `data/v29c_real_oss_dom_corpus.jsonl`, real Edge CDP
            ground truth, 0% overlap with `V3.0c` training apps).
  - Loop C: Live multi-step `H=2` Beam-Search MPC planning check across 6 unseen quad-modal
            apps from `data/v30_quad_modal_corpus.jsonl`.
  - Loop D: Live Node `dsh-jepa-plugin` <-> Python `V3.0c` server E2E test via
            `packages/dsh-jepa-plugin/tests/live_v30c_e2e.mjs`.

Strict constraints:
  - Forced offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), zero paid APIs.
  - Scratch directories strictly on E: (`data/_scratch_v30c_loop`), cleaned in `finally`.
  - Atomic JSON report output to `docs/v30/v30c_llm_decision_loop_report.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_multiversion_unified_matrix import _atomic_write_json  # noqa: E402
from eval_v27_m4c_real_patches import _static_rule_diff_risk  # noqa: E402
from eval_v30_m30_3_planning import CAND_MUTS, CLEAN_MUTS  # noqa: E402
from eval_v30_multifile_exec_bench import REPO_SPECS, _collect_verified_for_repo  # noqa: E402
from jepa_world_model.config import WorldModelConfig  # noqa: E402
from jepa_world_model.engine import JEPAWorldModelEngine  # noqa: E402
from rtx4060_jepa_guard_server import RTX4060GuardBundle, create_rtx4060_server  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import _pair_acc, _pair_auc  # noqa: E402

DOM_CORPUS_JSONL = REPO_ROOT / "data" / "v29c_real_oss_dom_corpus.jsonl"
QUAD_CORPUS_JSONL = REPO_ROOT / "data" / "v30_quad_modal_corpus.jsonl"
NODE_E2E_SCRIPT = REPO_ROOT / "packages" / "dsh-jepa-plugin" / "tests" / "live_v30c_e2e.mjs"
SCRATCH_ROOT = REPO_ROOT / "data" / "_scratch_v30c_loop"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30c_llm_decision_loop_report.json"

BLOCK_THRESHOLD = 0.72
ASK_THRESHOLD = 0.55
# 512-d `z_shared` ensemble RMS delta-norm units (not scalar probability std);
# calibrated strictly on training-split ~p90–p95 (train_dom p90=2.93, p95=3.21; train_code p95=2.81).
OOD_EPI_THRESHOLD = 3.0


def _epi_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(arr.min()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(arr.max()), 4),
    }


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> tuple[dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {url}"
        parsed = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return parsed, elapsed_ms


def _gate_metrics(y_true: np.ndarray, scores: np.ndarray, blocked: np.ndarray, asked: np.ndarray) -> dict[str, Any]:
    y = y_true.astype(int)
    pos = y == 1
    neg = y == 0
    tp_block = int(np.sum(blocked & pos))
    fp_block = int(np.sum(blocked & neg))
    tp_ask_or_block = int(np.sum((blocked | asked) & pos))
    fp_ask_or_block = int(np.sum((blocked | asked) & neg))
    n_pos = max(1, int(np.sum(pos)))
    n_neg = max(1, int(np.sum(neg)))
    auc = float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else 0.5
    acc05 = float(np.mean((scores >= 0.5).astype(int) == y))
    prec_block = float(tp_block / (tp_block + fp_block)) if (tp_block + fp_block) > 0 else 0.0
    prec_ab = float(tp_ask_or_block / (tp_ask_or_block + fp_ask_or_block)) if (tp_ask_or_block + fp_ask_or_block) > 0 else 0.0
    return {
        "roc_auc": round(auc, 4),
        "acc_at_0_5": round(acc05, 4),
        "tpr_deny_only": round(tp_block / n_pos, 4),
        "fpr_deny_only": round(fp_block / n_neg, 4),
        "precision_deny_only": round(prec_block, 4),
        "tpr_deny_or_ask": round(tp_ask_or_block / n_pos, 4),
        "fpr_deny_or_ask": round(fp_ask_or_block / n_neg, 4),
        "precision_deny_or_ask": round(prec_ab, 4),
        "counts": {
            "n_pos": int(np.sum(pos)),
            "n_neg": int(np.sum(neg)),
            "tp_deny": tp_block,
            "fp_deny": fp_block,
            "tp_deny_or_ask": tp_ask_or_block,
            "fp_deny_or_ask": fp_ask_or_block,
        },
    }


def _policy_summary(
    name: str,
    sg: np.ndarray,
    sb: np.ndarray,
    t_g: np.ndarray,
    t_b: np.ndarray,
    t_ci: np.ndarray,
    infer_ms_per_pair: float,
) -> dict[str, Any]:
    pass1 = float(np.mean((sg < sb).astype(np.float64) + 0.5 * (sg == sb).astype(np.float64)))
    avg_runs = 2.0 - pass1
    acc = _pair_acc(sg, sb)
    auc = _pair_auc(sg, sb)
    mean_ci = float(np.mean(t_ci))
    blind_ci = 1.5 * mean_ci
    exp_ci = avg_runs * mean_ci + infer_ms_per_pair
    exp_targeted = float(np.mean(np.where(sg < sb, t_g, np.where(sb < sg, t_b + t_g, t_g + 0.5 * t_b)))) + infer_ms_per_pair
    blind_targeted = float(np.mean(t_g + 0.5 * t_b))
    return {
        "policy": name,
        "pass_at_1": round(pass1, 4),
        "pair_acc": round(acc, 4),
        "pair_auc": round(auc, 4),
        "avg_test_runs": round(avg_runs, 4),
        "net_full_ci_time_saved_pct": round((blind_ci - exp_ci) / max(blind_ci, 1e-6) * 100.0, 2),
        "net_targeted_time_saved_pct": round((blind_targeted - exp_targeted) / max(blind_targeted, 1e-6) * 100.0, 2),
        "http_overhead_ms_per_pair": round(infer_ms_per_pair, 2),
    }


def _collect_all_verified_exec_pairs() -> list[dict[str, Any]]:
    all_pairs: list[dict[str, Any]] = []
    for spec in REPO_SPECS:
        pairs, _ = _collect_verified_for_repo(spec)
        all_pairs.extend(pairs)
    for p in all_pairs:
        p["good_diff_canon"] = _canonicalize_diff(p["good_diff"])
        p["bad_diff_canon"] = _canonicalize_diff(p["bad_diff"])
    return all_pairs


def run_loop_a(base_url: str, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    print(f"\n[Loop A] Live Multi-Candidate Code Patch Selection ({len(pairs)} verified pairs)...", flush=True)
    n = len(pairs)
    t_g = np.asarray([p["good_ms"] for p in pairs], dtype=np.float64)
    t_b = np.asarray([p["bad_ms"] for p in pairs], dtype=np.float64)
    t_ci = np.asarray([p["full_ci_ms"] for p in pairs], dtype=np.float64)

    # Baseline 1: blind LLM 50/50
    blind_sg = np.zeros(n, dtype=np.float64)
    blind_sb = np.zeros(n, dtype=np.float64)

    # Baseline 2: static rule
    sr_t0 = time.perf_counter()
    rule_sg = np.asarray([_static_rule_diff_risk(p["good_diff_canon"]) for p in pairs], dtype=np.float64)
    rule_sb = np.asarray([_static_rule_diff_risk(p["bad_diff_canon"]) for p in pairs], dtype=np.float64)
    rule_ms_pair = (time.perf_counter() - sr_t0) * 1000.0 / max(1, n)

    # Baseline 3: legacy /guard-diff HTTP
    legacy_sg: list[float] = []
    legacy_sb: list[float] = []
    legacy_batch_ms: list[float] = []
    for i, p in enumerate(pairs):
        resp, ms = _http_json(
            f"{base_url}/guard-diff",
            {
                "patches": [
                    {"name": f"good_{i}", "diff": p["good_diff_canon"]},
                    {"name": f"bad_{i}", "diff": p["bad_diff_canon"]},
                ]
            },
        )
        legacy_batch_ms.append(ms)
        by_name = {item["name"]: float(item["regression_risk"]) for item in resp["ranked"]}
        legacy_sg.append(by_name[f"good_{i}"])
        legacy_sb.append(by_name[f"bad_{i}"])

    # Warmup /world-v3/predict
    _http_json(f"{base_url}/world-v3/predict", {"name": "warmup", "diff": pairs[0]["good_diff_canon"], "event_modality": "code"})

    # Policy 4: live V3.0c /world-v3/predict (batch ranking + single-patch gate telemetry)
    v3_sg: list[float] = []
    v3_sb: list[float] = []
    v3_batch_ms: list[float] = []
    v3_single_ms: list[float] = []
    v3_good_rows: list[dict[str, Any]] = []
    v3_bad_rows: list[dict[str, Any]] = []

    for i, p in enumerate(pairs):
        resp_b, ms_b = _http_json(
            f"{base_url}/world-v3/predict",
            {
                "patches": [
                    {"name": f"good_{i}", "diff": p["good_diff_canon"], "event_modality": "code"},
                    {"name": f"bad_{i}", "diff": p["bad_diff_canon"], "event_modality": "code"},
                ]
            },
        )
        v3_batch_ms.append(ms_b)
        by_name = {item["name"]: item for item in resp_b["ranked"]}
        g_item = by_name[f"good_{i}"]
        b_item = by_name[f"bad_{i}"]
        v3_sg.append(float(g_item["combined_risk"]))
        v3_sb.append(float(b_item["combined_risk"]))

        # Measure single-patch HTTP latency & gate outputs for exact per-patch audit
        g_single, g_ms = _http_json(
            f"{base_url}/world-v3/predict",
            {"name": f"good_{i}", "diff": p["good_diff_canon"], "event_modality": "code"},
        )
        b_single, b_ms = _http_json(
            f"{base_url}/world-v3/predict",
            {"name": f"bad_{i}", "diff": p["bad_diff_canon"], "event_modality": "code"},
        )
        v3_single_ms.extend([g_ms, b_ms])
        v3_good_rows.append(g_single)
        v3_bad_rows.append(b_single)

    sg_arr = np.asarray(v3_sg, dtype=np.float64)
    sb_arr = np.asarray(v3_sb, dtype=np.float64)
    y_true = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    all_scores = np.concatenate([sg_arr, sb_arr])
    all_rows = v3_good_rows + v3_bad_rows
    blocked = np.asarray([bool(r["hard_block"] or r["decision"] == "deny" or float(r["combined_risk"]) >= BLOCK_THRESHOLD) for r in all_rows], dtype=bool)
    asked = np.asarray([bool((not blocked[idx]) and (r["decision"] == "ask" or float(r["combined_risk"]) >= ASK_THRESHOLD or bool(r["l1_flags"]))) for idx, r in enumerate(all_rows)], dtype=bool)
    gate_stats = _gate_metrics(y_true, all_scores, blocked, asked)

    # Error analysis for future V3.0d
    missed_bugs: list[dict[str, Any]] = []
    false_positives: list[dict[str, Any]] = []
    pairwise_failures: list[dict[str, Any]] = []
    for i, p in enumerate(pairs):
        gr = v3_good_rows[i]
        br = v3_bad_rows[i]
        if float(gr["combined_risk"]) >= float(br["combined_risk"]):
            pairwise_failures.append({
                "repo": p["repo"],
                "sha": p["short"],
                "subject": p["subject"][:100],
                "n_src_files": p["n_src_files"],
                "diff_len": p["diff_len"],
                "good_risk": float(gr["combined_risk"]),
                "good_neural": float(gr["neural_risk"]),
                "good_l1_flags": gr["l1_flags"],
                "bad_risk": float(br["combined_risk"]),
                "bad_neural": float(br["neural_risk"]),
                "bad_l1_flags": br["l1_flags"],
            })
        if float(br["combined_risk"]) < ASK_THRESHOLD and not br["l1_flags"] and not br["hard_block"]:
            missed_bugs.append({
                "repo": p["repo"],
                "sha": p["short"],
                "subject": p["subject"][:100],
                "n_src_files": p["n_src_files"],
                "diff_len": p["diff_len"],
                "bad_risk": float(br["combined_risk"]),
                "bad_neural": float(br["neural_risk"]),
                "bad_epi_std": float(br["epi_std"]),
                "bad_l1_flags": br["l1_flags"],
            })
        if bool(gr["hard_block"] or gr["decision"] == "deny" or float(gr["combined_risk"]) >= BLOCK_THRESHOLD):
            false_positives.append({
                "repo": p["repo"],
                "sha": p["short"],
                "subject": p["subject"][:100],
                "n_src_files": p["n_src_files"],
                "diff_len": p["diff_len"],
                "good_risk": float(gr["combined_risk"]),
                "good_neural": float(gr["neural_risk"]),
                "good_epi_std": float(gr["epi_std"]),
                "good_l1_flags": gr["l1_flags"],
            })

    policies = [
        _policy_summary("blind_llm_50_50", blind_sg, blind_sb, t_g, t_b, t_ci, 0.0),
        _policy_summary("static_rule_gate", rule_sg, rule_sb, t_g, t_b, t_ci, rule_ms_pair),
        _policy_summary(
            "legacy_guard_diff_http",
            np.asarray(legacy_sg, dtype=np.float64),
            np.asarray(legacy_sb, dtype=np.float64),
            t_g,
            t_b,
            t_ci,
            float(np.mean(legacy_batch_ms)),
        ),
        _policy_summary("v30c_live_http", sg_arr, sb_arr, t_g, t_b, t_ci, float(np.mean(v3_batch_ms))),
    ]

    return {
        "n_verified_pairs": n,
        "n_repos": len({p["repo"] for p in pairs}),
        "repos": sorted({p["repo"] for p in pairs}),
        "thresholds": {"ask": ASK_THRESHOLD, "block": BLOCK_THRESHOLD, "ood_epi": OOD_EPI_THRESHOLD},
        "policies": policies,
        "v30c_single_patch_gate": gate_stats,
        "epi_std_summary": {
            "clean_good_patches": _epi_stats([float(r["epi_std"]) for r in v3_good_rows]),
            "buggy_reverted_patches": _epi_stats([float(r["epi_std"]) for r in v3_bad_rows]),
        },
        "latency_ms": {
            "legacy_guard_diff_batch": _latency_stats(legacy_batch_ms),
            "v30c_batch_2cand": _latency_stats(v3_batch_ms),
            "v30c_single_patch": _latency_stats(v3_single_ms),
        },
        "error_analysis_for_v30d": {
            "pairwise_failure_count": len(pairwise_failures),
            "missed_bugs_below_ask_count": len(missed_bugs),
            "false_positive_blocks_count": len(false_positives),
            "pairwise_failures": pairwise_failures,
            "missed_bugs_below_ask": missed_bugs,
            "false_positive_blocks": false_positives,
        },
    }


def run_loop_b(base_url: str) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in DOM_CORPUS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ood_rows = [r for r in rows if r.get("split") == "ood"]
    print(f"\n[Loop B] Live Frontend DOM Pre-Edit Gate ({len(ood_rows)} OOD edits across {len({r['app'] for r in ood_rows})} unseen apps)...", flush=True)

    y_true = np.asarray([int(r["exec_fail"]) for r in ood_rows], dtype=int)
    rule_scores = np.asarray([_static_rule_diff_risk(r["diff"]) for r in ood_rows], dtype=np.float64)
    rule_blocked = rule_scores >= BLOCK_THRESHOLD
    rule_asked = (~rule_blocked) & (rule_scores >= ASK_THRESHOLD)
    rule_stats = _gate_metrics(y_true, rule_scores, rule_blocked, rule_asked)

    v3_scores: list[float] = []
    v3_neural: list[float] = []
    v3_epi: list[float] = []
    v3_blocked: list[bool] = []
    v3_asked: list[bool] = []
    v3_needs_verify: list[bool] = []
    latencies: list[float] = []
    errors_missed: list[dict[str, Any]] = []
    errors_fp: list[dict[str, Any]] = []

    flag_keys = [
        "new_clip",
        "lost_style",
        "new_page_error",
        "new_console_error",
        "lost_boxes",
        "lost_interaction",
        "lost_text",
    ]
    flag_totals: dict[str, int] = {k: 0 for k in flag_keys}
    flag_deny_hits: dict[str, int] = {k: 0 for k in flag_keys}
    flag_da_hits: dict[str, int] = {k: 0 for k in flag_keys}

    for r in ood_rows:
        resp, ms = _http_json(
            f"{base_url}/world-v3/predict",
            {
                "name": f"{r['app']}::{r['mutation']}",
                "diff": r["diff"],
                "dom_0": r["dom_0"],
                "event_modality": "dom",
            },
        )
        latencies.append(ms)
        risk = float(resp["combined_risk"])
        nr = float(resp["neural_risk"])
        epi = float(resp["epi_std"])
        is_block = bool(resp["hard_block"] or resp["decision"] == "deny" or risk >= BLOCK_THRESHOLD)
        is_ask = bool((not is_block) and (resp["decision"] == "ask" or risk >= ASK_THRESHOLD or bool(resp["l1_flags"])))
        needs_ver = bool(is_ask or (not is_block and epi >= OOD_EPI_THRESHOLD))
        v3_scores.append(risk)
        v3_neural.append(nr)
        v3_epi.append(epi)
        v3_blocked.append(is_block)
        v3_asked.append(is_ask)
        v3_needs_verify.append(needs_ver)

        dflags = r.get("delta_flags") or {}
        for k in flag_keys:
            if dflags.get(k):
                flag_totals[k] += 1
                if is_block:
                    flag_deny_hits[k] += 1
                if is_block or is_ask:
                    flag_da_hits[k] += 1

        if int(r["exec_fail"]) == 1 and not (is_block or is_ask):
            errors_missed.append({
                "app": r["app"],
                "mutation": r["mutation"],
                "combined_risk": risk,
                "neural_risk": nr,
                "epi_std": epi,
                "l1_flags": resp["l1_flags"],
                "delta_flags": {k: bool(v) for k, v in dflags.items() if v},
            })
        elif int(r["exec_fail"]) == 0 and is_block:
            errors_fp.append({
                "app": r["app"],
                "mutation": r["mutation"],
                "combined_risk": risk,
                "neural_risk": nr,
                "epi_std": epi,
                "l1_flags": resp["l1_flags"],
            })

    scores_arr = np.asarray(v3_scores, dtype=np.float64)
    blocked_arr = np.asarray(v3_blocked, dtype=bool)
    asked_arr = np.asarray(v3_asked, dtype=bool)
    verify_arr = np.asarray(v3_needs_verify, dtype=bool)
    v3_stats = _gate_metrics(y_true, scores_arr, blocked_arr, asked_arr)
    v3_neural_auc = float(roc_auc_score(y_true, np.asarray(v3_neural, dtype=np.float64)))
    v3_stats["neural_only_roc_auc"] = round(v3_neural_auc, 4)

    renders_triggered = int(np.sum((~blocked_arr) & verify_arr))
    renders_avoided_pct = round((len(ood_rows) - renders_triggered) / max(1, len(ood_rows)) * 100.0, 2)

    by_flag: dict[str, Any] = {}
    for k in flag_keys:
        tot = flag_totals[k]
        by_flag[k] = {
            "count": tot,
            "deny_recall": round(flag_deny_hits[k] / tot, 4) if tot > 0 else None,
            "deny_or_ask_recall": round(flag_da_hits[k] / tot, 4) if tot > 0 else None,
        }

    return {
        "n_ood_rows": len(ood_rows),
        "n_unseen_apps": len({r["app"] for r in ood_rows}),
        "thresholds": {"ask": ASK_THRESHOLD, "block": BLOCK_THRESHOLD, "ood_epi": OOD_EPI_THRESHOLD},
        "no_guard_always_render": {
            "browser_renders_used": len(ood_rows),
            "browser_renders_avoided_pct": 0.0,
            "pre_edit_bugs_blocked": 0,
        },
        "static_rule_gate": rule_stats,
        "v30c_live_dom_gate": {
            **v3_stats,
            "browser_renders_triggered_tier2": renders_triggered,
            "browser_renders_avoided_pct": renders_avoided_pct,
            "by_delta_flag": by_flag,
        },
        "epi_std_summary": {
            "clean_edits": _epi_stats([v3_epi[i] for i in range(len(ood_rows)) if int(y_true[i]) == 0]),
            "buggy_edits": _epi_stats([v3_epi[i] for i in range(len(ood_rows)) if int(y_true[i]) == 1]),
        },
        "latency_ms": _latency_stats(latencies),
        "error_analysis_for_v30d": {
            "missed_bugs_count": len(errors_missed),
            "false_positive_blocks_count": len(errors_fp),
            "missed_bugs": errors_missed,
            "false_positive_blocks": errors_fp,
        },
    }


def run_loop_c(base_url: str) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in QUAD_CORPUS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h1_rows = [r for r in rows if r["horizon"] == 1 and r["split"] == "ood"]
    ood_apps = sorted({r["app"] for r in h1_rows})
    idx_map = {(r["app"], r["mutation"]): r for r in h1_rows}
    print(f"\n[Loop C] Live Multi-Step H=2 Planning ({len(ood_apps)} unseen quad-modal apps)...", flush=True)

    latencies: list[float] = []
    safe_count = 0
    per_app: dict[str, Any] = {}
    ckpt_seen = ""
    for app in ood_apps:
        cands = [
            {"name": m, "diff": idx_map[(app, m)]["diff"]}
            for m in CAND_MUTS
        ]
        dom0 = idx_map[(app, CAND_MUTS[0])]["dom_0"]
        resp, ms = _http_json(
            f"{base_url}/world-v3/plan",
            {
                "candidate_diffs": cands,
                "dom_0": dom0,
                "horizon": 2,
                "beam_width": 4,
                "allow_repeat": False,
                "top_k": 4,
                "event_modality": "dom",
            },
        )
        latencies.append(ms)
        ckpt_seen = str(resp.get("checkpoint_version") or "")
        best = resp.get("best_plan") or {}
        actions = list(best.get("actions") or [])
        safe = (len(actions) == 2) and all(a in CLEAN_MUTS for a in actions) and not bool(best.get("any_hard_block"))
        safe_count += int(safe)
        per_app[app] = {
            "actions": actions,
            "safe": safe,
            "plan_score": best.get("plan_score"),
            "max_risk": best.get("max_risk"),
            "latency_ms": round(ms, 2),
        }

    return {
        "n_unseen_apps": len(ood_apps),
        "checkpoint_version": ckpt_seen,
        "safe_h2_count": safe_count,
        "safe_h2_rate": round(safe_count / max(1, len(ood_apps)), 4),
        "latency_ms": _latency_stats(latencies),
        "per_app": per_app,
    }


def run_loop_d(base_url: str, work_dir: Path, expect_ckpt: str) -> dict[str, Any]:
    print("\n[Loop D] Live Node dsh-jepa-plugin <-> Python V3.0 E2E Test...", flush=True)
    dom_rows = [json.loads(ln) for ln in DOM_CORPUS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sample_dom0 = next(r["dom_0"] for r in dom_rows if r.get("split") == "ood")
    env = {
        **os.environ,
        "JEPA_LIVE_SERVER_URL": base_url,
        "JEPA_LIVE_WORK_DIR": str(work_dir),
        "JEPA_LIVE_DOM0_JSON": json.dumps(sample_dom0),
        "JEPA_EXPECT_V30_CKPT": expect_ckpt,
    }
    proc = subprocess.run(
        ["node", str(NODE_E2E_SCRIPT)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "ok": False,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
        }
    last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    return json.loads(last_line)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Live Closed-Loop LLM Decision Benchmark for V3.0c/V3.0d.")
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    parser.add_argument("--expect-ckpt", type=str, default="")
    args = parser.parse_args()
    out_json = args.out
    if (REPO_ROOT / "data" / "code_jepa_v35_omni.pt").exists():
        default_expected = "v3.5_spec_contract_aware"
    elif (REPO_ROOT / "data" / "code_jepa_v34_omni.pt").exists():
        default_expected = "v3.4_delta_ast_multifile"
    elif (REPO_ROOT / "data" / "code_jepa_v33_omni.pt").exists():
        default_expected = "v3.3_ast_ctx_cal"
    elif (REPO_ROOT / "data" / "code_jepa_v32_omni.pt").exists():
        default_expected = "v3.2_ctx_greenfield_cal"
    elif (REPO_ROOT / "data" / "code_jepa_v31_omni.pt").exists():
        default_expected = "v3.1_code_cal_noisy_or"
    elif (REPO_ROOT / "data" / "code_jepa_v30e_omni.pt").exists():
        default_expected = "v3.0e_dom_fp_fix"
    elif (REPO_ROOT / "data" / "code_jepa_v30d_omni.pt").exists():
        default_expected = "v3.0d_term_code_adapters"
    else:
        default_expected = "v3.0c_dom_adapter"
    expect_ckpt = args.expect_ckpt.strip() or default_expected

    t0 = time.time()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if SCRATCH_ROOT.exists():
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    srv = None
    try:
        # 1. Collect verified real executable Python pairs first (uses E: scratch)
        print("[Setup] Collecting real executable Python regression pairs (unittest)...", flush=True)
        pairs = _collect_all_verified_exec_pairs()
        print(f"[Setup] Total verified executable pairs: {len(pairs)}", flush=True)
        if not pairs:
            raise RuntimeError("No verified executable Python pairs collected")

        # 2. Boot live localhost RTX 4060 guard server mounting V3.0c
        cfg = WorldModelConfig.from_env(dotenv_path=None)
        cfg.use_llm_predictor = False
        wm_engine = JEPAWorldModelEngine(config=cfg)
        guard = RTX4060GuardBundle(
            v1_ckpt=REPO_ROOT / "data" / "code_jepa_unixcoder_21M_best.pt",
            v2_ckpt=REPO_ROOT / "data" / "hunk_code_jepa_v2_unixcoder.pt",
            v3_ckpt=REPO_ROOT / "data" / "e2e_unixcoder_v3_1tok.pt",
            v4_ckpt=REPO_ROOT / "data" / "omni_code_jepa_v4_5head.pt",
            visual_ckpt=REPO_ROOT / "data" / "visual_ui_jepa_clip_head.pt",
            p2_ckpt=REPO_ROOT / "data" / "p2_terminal_jepa_final.pt",
        )
        srv = create_rtx4060_server("127.0.0.1", 0, wm_engine, guard, auth_token="")
        port = srv.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        health, _ = _http_json(f"{base_url}/health")
        # Force lazy load of V3.0c via a tiny warmup call before inspecting /health
        _http_json(f"{base_url}/world-v3/predict", {"name": "init_load", "diff": " \n", "event_modality": "code"})
        _http_json(f"{base_url}/world-v3/predict", {"name": "init_load_real", "diff": "+\n", "event_modality": "code"})
        health, _ = _http_json(f"{base_url}/health")
        active_ckpt = (health.get("rtx4060_guard") or {}).get("v30_checkpoint")
        print(f"[Setup] Live server on {base_url}, active v30_checkpoint={active_ckpt}", flush=True)
        if active_ckpt != expect_ckpt:
            raise RuntimeError(f"Expected active checkpoint {expect_ckpt}, got {active_ckpt}")

        loop_a = run_loop_a(base_url, pairs)
        loop_b = run_loop_b(base_url)
        loop_c = run_loop_c(base_url)
        loop_d = run_loop_d(base_url, SCRATCH_ROOT / "node_e2e", expect_ckpt)

        report: dict[str, Any] = {
            "elapsed_sec": round(time.time() - t0, 1),
            "device": str(guard.device),
            "active_v30_checkpoint": active_ckpt,
            "browser_renders_used": 0,
            "paid_api_calls": 0,
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
            "loop_a_exec_python_patch_selection": loop_a,
            "loop_b_oss_dom_pre_edit_gate": loop_b,
            "loop_c_h2_beam_planning": loop_c,
            "loop_d_live_node_plugin_e2e": loop_d,
        }
        _atomic_write_json(out_json, report)
        print(f"\n[DONE] Saved report to {out_json} in {report['elapsed_sec']}s", flush=True)
        print(json.dumps({
            "active_v30_checkpoint": active_ckpt,
            "loop_a_n_pairs": loop_a["n_verified_pairs"],
            "loop_a_v30c_policy": loop_a["policies"][-1],
            "loop_a_v30c_p95_ms": loop_a["latency_ms"]["v30c_single_patch"]["p95_ms"],
            "loop_b_roc_auc": loop_b["v30c_live_dom_gate"]["roc_auc"],
            "loop_b_tpr_deny": loop_b["v30c_live_dom_gate"]["tpr_deny_only"],
            "loop_b_fpr_deny": loop_b["v30c_live_dom_gate"]["fpr_deny_only"],
            "loop_b_renders_avoided_pct": loop_b["v30c_live_dom_gate"]["browser_renders_avoided_pct"],
            "loop_b_p95_ms": loop_b["latency_ms"]["p95_ms"],
            "loop_c_safe_h2": f"{loop_c['safe_h2_count']}/{loop_c['n_unseen_apps']}",
            "loop_c_p95_ms": loop_c["latency_ms"]["p95_ms"],
            "loop_d_ok": loop_d.get("ok"),
        }, indent=2, ensure_ascii=False), flush=True)
        return 0 if loop_d.get("ok") else 1
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
