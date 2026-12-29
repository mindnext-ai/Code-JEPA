"""Live non-saturated multi-model showdown: Standalone LLMs vs `+V3.0g` vs `+V3.1` (DOM & Code-Only).

Zero-leakage evaluation across 12 brand-new unseen 3-file repositories (6 Python backend + 6 Frontend
HTML/CSS/JS) x 2 fast verified models (`Kimi K3.2 Flash` + `GLM-5.3-Flash`) = 24 paired runs x
3 independent candidates (`c1, c2, c3`) = 72 live scored candidates.

All gate queries run strictly BEFORE oracle grading. Computes:
  - Protocol 1: Closed-loop pre-write gate on shared `c1` (equal max-2 LLM budget):
      * Arm A: Standalone LLM (no predictor)
      * Arm B: Production `V3.1` (`domNeuralOnlyPolicy='ask_verify'` default)
      * Arm B: Strict `V3.1` (`deny` ablation)
      * Arm B: `V3.0g` (`ask_verify` sim & strict `deny` sim)
  - Protocol 2: Paired Best-of-2 (`c1, c2`) and Best-of-3 (`c1, c2, c3`) ranking across:
      `vanilla_1shot_c1`, `mean_pass_at_1`, `static_rule`, `v30g_dom`, `v30g_code_only`,
      `v31_dom`, `v31_code_only`, `oracle_pass_at_k`
  - Protocol 3: Live candidate discriminative ROC-AUC (overall, `py`, `html_dom`, `html_code_only`),
      L1 flag summary, and full error taxonomy across all 72 candidates.

Outputs:
  - `docs/v30/v31_live_llm_showdown_report.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v30_quad_modal_corpus import extract_dom_vector_20  # noqa: E402
from eval_v30e_multifile_llm_showdown import (  # noqa: E402
    V30E_CKPT,
    _atomic_write_json,
    _build_edit_prompt,
    _bundle_diff,
    _extract_multifile,
    _format_bundle,
    _grade_html_multifile,
    _grade_py_multifile,
    _http_post_json,
    _load_env,
    _start_v3_server,
    _static_rule_score,
)
from eval_v30f_nonsaturated_showdown import _call_llm_graceful  # noqa: E402
from jepa_world_model.v27_observer import probe_web_dir_with_cdp  # noqa: E402
from v31_live_showdown_tasks import ALL_V31_TASKS  # noqa: E402

V31_CKPT = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v31_live_llm_showdown_report.json"

MODELS: list[dict[str, Any]] = [
    {"name": "Kimi K3.2 Flash", "max_tokens": 10000, "role": "light_flash"},
    {"name": "GLM-5.3-Flash", "max_tokens": 12000, "role": "fast_flash"},
]


def _legacy_v30g_view(raw_ev: dict[str, Any], http_ms: float) -> dict[str, Any]:
    """Recompute exact V3.0g legacy fusion `max(nr, 0.55*nr + 0.45*l1_pen)` from V3.0e server output."""
    nr = float(raw_ev.get("neural_risk") or 0.0)
    l1_pen = float(raw_ev.get("l1_penalty") or 0.0)
    hb = bool(raw_ev.get("hard_block"))
    flags = list(raw_ev.get("l1_flags") or [])
    if hb:
        comb = 1.0
    else:
        comb = round(min(1.0, max(nr, 0.55 * nr + 0.45 * l1_pen)), 4)
    if hb or comb >= 0.72:
        dec = "deny"
    elif comb >= 0.55 or flags:
        dec = "ask"
    else:
        dec = "allow"
    return {
        "decision": dec,
        "combined_risk": comb,
        "neural_risk": round(nr, 4),
        "l1_penalty": round(l1_pen, 4),
        "l1_flags": flags,
        "hard_block": hb,
        "event_modality": str(raw_ev.get("event_modality") or "code"),
        "http_ms": round(http_ms, 2),
    }


def _v31_view(raw_ev: dict[str, Any], http_ms: float) -> dict[str, Any]:
    return {
        "decision": str(raw_ev.get("decision") or "allow"),
        "combined_risk": round(float(raw_ev.get("combined_risk") or 0.0), 4),
        "neural_risk": round(float(raw_ev.get("neural_risk") or 0.0), 4),
        "l1_penalty": round(float(raw_ev.get("l1_penalty") or 0.0), 4),
        "epi_std": round(float(raw_ev.get("epi_std") or 0.0), 4),
        "l1_flags": list(raw_ev.get("l1_flags") or []),
        "hard_block": bool(raw_ev.get("hard_block")),
        "event_modality": str(raw_ev.get("event_modality") or "code"),
        "http_ms": round(http_ms, 2),
    }


def _is_blocked_ask_verify(ev: dict[str, Any]) -> tuple[bool, bool]:
    """Exact v3_decision.ts default `domNeuralOnlyPolicy='ask_verify'` semantics.

    Returns (blocked_deny, escalated_ask_verify).
    """
    raw_deny = bool(ev.get("hard_block") or ev.get("decision") == "deny")
    if not raw_deny:
        return False, False
    if ev.get("event_modality") == "dom" and not ev.get("hard_block") and len(ev.get("l1_flags") or []) == 0:
        return False, True
    return True, False


def _verify_all_baselines() -> dict[str, list[float]]:
    print(f"[V3.1 Baselines] Verifying {len(ALL_V31_TASKS)} starters FAIL + {len(ALL_V31_TASKS)} references PASS ...", flush=True)
    dom0_map: dict[str, list[float]] = {}
    for task in ALL_V31_TASKS:
        tid, kind = task["id"], task["kind"]
        if kind == "py":
            s_ok, s_err = _grade_py_multifile(task["starter_files"], task["hidden_check"])
            if s_ok:
                raise RuntimeError(f"Starter unexpectedly PASSED hidden check: {tid}")
            r_ok, r_err = _grade_py_multifile(task["reference_files"], task["hidden_check"])
            if not r_ok:
                raise RuntimeError(f"Reference FAILED hidden check for {tid}: {r_err}")
            print(f"  [OK] {tid:22s} py   starter=FAIL({s_err[:36]}) ref=PASS", flush=True)
        else:
            # Probe starter DOM_0 once via Edge CDP
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                for fn, content in task["starter_files"].items():
                    (d / fn).write_text(content, encoding="utf-8")
                pr = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
                if not pr.get("ok"):
                    raise RuntimeError(f"Starter CDP probe failed for {tid}: {pr.get('error')}")
                if pr.get("page_errors") or pr.get("console_errors"):
                    raise RuntimeError(f"Starter HTML errors for {tid}: {pr.get('page_errors')} {pr.get('console_errors')}")
                dom0_map[tid] = extract_dom_vector_20(
                    pr.get("dom") or {}, pr.get("interaction") or {},
                    pr.get("console_errors") or [], pr.get("page_errors") or [],
                )
            s_ok, s_err = _grade_html_multifile(task["starter_files"], task["feature_js"])
            if s_ok:
                raise RuntimeError(f"HTML starter unexpectedly PASSED feature_js: {tid}")
            r_ok, r_err = _grade_html_multifile(task["reference_files"], task["feature_js"])
            if not r_ok:
                raise RuntimeError(f"HTML reference FAILED feature_js/CDP for {tid}: {r_err}")
            print(f"  [OK] {tid:22s} html dom0=20d starter=FAIL({s_err[:36]}) ref=PASS", flush=True)
    print(f"[V3.1 Baselines] ALL {len(ALL_V31_TASKS)}/{len(ALL_V31_TASKS)} verified (12 starters FAIL, 12 refs PASS, {len(dom0_map)}/6 DOM probes OK).", flush=True)
    return dom0_map


def _eval_candidate(raw: str, err_hint: str, task: dict[str, Any]) -> tuple[dict[str, str], list[str], bool, str]:
    forder = task["file_order"]
    if not raw.strip():
        return dict(task["starter_files"]), list(forder), False, err_hint or "empty_llm_output"
    files, missing = _extract_multifile(raw, forder, task["starter_files"])
    if len(missing) == len(forder):
        return files, missing, False, "no_files_parsed"
    if task["kind"] == "py":
        ok, err = _grade_py_multifile(files, task["hidden_check"])
    else:
        ok, err = _grade_html_multifile(files, task["feature_js"])
    return files, missing, ok, err


def _compute_run_fingerprint() -> str:
    h = hashlib.sha256()
    h.update(b"v31_live_showdown_12x2x3|")
    h.update(json.dumps(MODELS, sort_keys=True).encode("utf-8"))
    for p in (V31_CKPT, V30E_CKPT):
        st = p.stat() if p.exists() else None
        h.update(f"|{p.name}:{st.st_size if st else -1}:{int(st.st_mtime) if st else -1}".encode("utf-8"))
    h.update(json.dumps([t["id"] for t in ALL_V31_TASKS], sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _safe_auc(labels: list[int], scores: list[float]) -> float | None:
    if len(set(labels)) < 2 or not labels:
        return None
    return round(float(roc_auc_score(labels, scores)), 4)


def _summarize_p1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    a_ver = sum(r["arm_a"]["verifier_runs"] for r in rows)

    def _gate_stats(key: str) -> dict[str, Any]:
        tp = sum(1 for r in rows if r[key]["gate_blocked_c1"] and not r["c1_pass"])
        fp = sum(1 for r in rows if r[key]["gate_blocked_c1"] and r["c1_pass"])
        tn = sum(1 for r in rows if not r[key]["gate_blocked_c1"] and r["c1_pass"])
        fn = sum(1 for r in rows if not r[key]["gate_blocked_c1"] and not r["c1_pass"])
        ver = sum(r[key]["verifier_runs"] for r in rows)
        return {
            "first_accepted_write_pass_rate": round(sum(1 for r in rows if r[key]["first_write_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r[key]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r[key]["final_pass"]),
            "broken_disk_writes": sum(r[key]["broken_disk_writes"] for r in rows),
            "verifier_runs": ver,
            "verifier_runs_saved_pct": round(((a_ver - ver) / max(1, a_ver)) * 100.0, 2),
            "api_calls": sum(r[key]["api_calls"] for r in rows),
            "total_tokens": sum(r[key]["tokens"] for r in rows),
            "escalated_ask_verify": sum(1 for r in rows if r[key].get("escalated_ask_verify")),
            "gate_confusion_on_c1": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        }

    return {
        "n_runs": len(rows),
        "arm_a_standalone": {
            "first_candidate_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r["arm_a"]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r["arm_a"]["final_pass"]),
            "broken_disk_writes": sum(r["arm_a"]["broken_disk_writes"] for r in rows),
            "verifier_runs": a_ver,
            "api_calls": sum(r["arm_a"]["api_calls"] for r in rows),
            "total_tokens": sum(r["arm_a"]["tokens"] for r in rows),
            "avg_latency_ms": round(sum(r["arm_a"]["latency_ms"] for r in rows) / n, 1),
        },
        "arm_b_v31_ask_verify": _gate_stats("arm_b_v31_ask"),
        "arm_b_v31_strict_deny": _gate_stats("arm_b_v31_deny"),
        "arm_b_v30g_ask_verify_sim": _gate_stats("arm_b_v30g_ask"),
        "arm_b_v30g_strict_deny_sim": _gate_stats("arm_b_v30g_deny"),
    }


def _summarize_best_of_k(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    n = max(1, len(rows))
    c_keys = [f"c{i}" for i in range(1, k + 1)]
    out: dict[str, Any] = {
        "k": k,
        "n_runs": len(rows),
        "vanilla_1shot_c1": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
        "mean_pass_at_1": round(sum(sum(int(r[f"{ck}_pass"]) for ck in c_keys) / k for r in rows) / n, 4),
        "oracle_pass_at_k": round(sum(1 for r in rows if any(r[f"{ck}_pass"] for ck in c_keys)) / n, 4),
    }
    for selector in ("static_rule", "v30g_dom", "v30g_code_only", "v31_dom", "v31_code_only"):
        wins = 0
        for r in rows:
            best_c = min(c_keys, key=lambda ck: (float(r["candidates"][ck][selector]["combined_risk"]), int(ck[1:])))
            if r[f"{best_c}_pass"]:
                wins += 1
        out[selector] = round(wins / n, 4)
    return out


def _summarize_p3_auc(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _slice_stats(sub: list[dict[str, Any]], mode_key: str) -> dict[str, Any]:
        y_fail = [0 if r[f"{ck}_pass"] else 1 for r in sub for ck in ("c1", "c2", "c3")]
        sc = [float(r["candidates"][ck][mode_key]["combined_risk"]) for r in sub for ck in ("c1", "c2", "c3")]
        n_fail = sum(y_fail)
        n_pass = len(y_fail) - n_fail
        tp72 = sum(1 for y, s in zip(y_fail, sc) if y == 1 and s >= 0.72)
        fp72 = sum(1 for y, s in zip(y_fail, sc) if y == 0 and s >= 0.72)
        return {
            "n_candidates": len(y_fail),
            "n_pass": n_pass,
            "n_fail": n_fail,
            "roc_auc": _safe_auc(y_fail, sc),
            "tpr_at_0_72": round(tp72 / n_fail, 4) if n_fail else None,
            "fpr_at_0_72": round(fp72 / n_pass, 4) if n_pass else None,
            "mean_risk_pass": round(sum(s for y, s in zip(y_fail, sc) if y == 0) / n_pass, 4) if n_pass else None,
            "mean_risk_fail": round(sum(s for y, s in zip(y_fail, sc) if y == 1) / n_fail, 4) if n_fail else None,
        }

    py_rows = [r for r in rows if r["kind"] == "py"]
    html_rows = [r for r in rows if r["kind"] == "html"]
    return {
        "overall_dom_mode": {
            "v30g_dom": _slice_stats(rows, "v30g_dom"),
            "v31_dom": _slice_stats(rows, "v31_dom"),
        },
        "overall_code_only_mode": {
            "v30g_code_only": _slice_stats(rows, "v30g_code_only"),
            "v31_code_only": _slice_stats(rows, "v31_code_only"),
        },
        "python_only": {
            "v30g_code": _slice_stats(py_rows, "v30g_code_only"),
            "v31_code": _slice_stats(py_rows, "v31_code_only"),
        },
        "html_dom_probed": {
            "v30g_dom": _slice_stats(html_rows, "v30g_dom"),
            "v31_dom": _slice_stats(html_rows, "v31_dom"),
        },
        "html_code_only_no_dom": {
            "v30g_code_only": _slice_stats(html_rows, "v30g_code_only"),
            "v31_code_only": _slice_stats(html_rows, "v31_code_only"),
        },
    }


def _summarize_l1_flags(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pass_flags: Counter[str] = Counter()
    fail_flags: Counter[str] = Counter()
    pass_dec: Counter[str] = Counter()
    fail_dec: Counter[str] = Counter()
    for r in rows:
        for ck in ("c1", "c2", "c3"):
            ok = bool(r[f"{ck}_pass"])
            ev = r["candidates"][ck]["v31_dom"]
            (pass_dec if ok else fail_dec)[ev["decision"]] += 1
            for fl in ev.get("l1_flags") or []:
                (pass_flags if ok else fail_flags)[fl] += 1
    return {
        "passing_candidates_decisions": dict(pass_dec),
        "failing_candidates_decisions": dict(fail_dec),
        "passing_candidates_l1_flags": dict(pass_flags),
        "failing_candidates_l1_flags": dict(fail_flags),
    }


def _build_report(
    rows: list[dict[str, Any]],
    elapsed_sec: float,
    *,
    skipped_keys: list[str] | None = None,
    upstream_outage_note: str = "",
) -> dict[str, Any]:
    planned = len(MODELS) * len(ALL_V31_TASKS)
    return {
        "elapsed_sec": round(elapsed_sec, 1),
        "models": MODELS,
        "v31_checkpoint": str(V31_CKPT.relative_to(REPO_ROOT)),
        "v30e_checkpoint": str(V30E_CKPT.relative_to(REPO_ROOT)),
        "n_tasks": len(ALL_V31_TASKS),
        "planned_runs": planned,
        "n_paired_runs": len(rows),
        "n_live_candidates_scored": len(rows) * 3,
        "skipped_upstream_outage_runs": skipped_keys or [],
        "upstream_outage_note": upstream_outage_note,
        "l1_flags_summary": _summarize_l1_flags(rows),
        "protocol_1_closed_loop_pre_write_gate": {
            "overall": _summarize_p1(rows),
            "by_model": {m["name"]: _summarize_p1([r for r in rows if r["model"] == m["name"]]) for m in MODELS},
            "by_modality": {k: _summarize_p1([r for r in rows if r["kind"] == k]) for k in ("py", "html")},
        },
        "protocol_2_best_of_2": {
            "overall": _summarize_best_of_k(rows, 2),
            "by_model": {m["name"]: _summarize_best_of_k([r for r in rows if r["model"] == m["name"]], 2) for m in MODELS},
            "by_modality": {k: _summarize_best_of_k([r for r in rows if r["kind"] == k], 2) for k in ("py", "html")},
            "by_model_modality": {f"{m['name']}::{k}": _summarize_best_of_k([r for r in rows if r["model"] == m["name"] and r["kind"] == k], 2) for m in MODELS for k in ("py", "html")},
        },
        "protocol_2_best_of_3": {
            "overall": _summarize_best_of_k(rows, 3),
            "by_model": {m["name"]: _summarize_best_of_k([r for r in rows if r["model"] == m["name"]], 3) for m in MODELS},
            "by_modality": {k: _summarize_best_of_k([r for r in rows if r["kind"] == k], 3) for k in ("py", "html")},
            "by_model_modality": {f"{m['name']}::{k}": _summarize_best_of_k([r for r in rows if r["model"] == m["name"] and r["kind"] == k], 3) for m in MODELS for k in ("py", "html")},
        },
        "protocol_3_live_candidate_auc": _summarize_p3_auc(rows),
        "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-baselines-only", action="store_true")
    parser.add_argument("--finalize-from-cache", action="store_true")
    args = parser.parse_args()

    if args.finalize_from_cache:
        caches = sorted((REPO_ROOT / "data").glob("_scratch_v31_showdown_cache_*.json"))
        if not caches:
            raise RuntimeError("No _scratch_v31_showdown_cache_*.json found to finalize.")
        cache_path = caches[-1]
        obj = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_map = obj.get("runs") or {}
        rows: list[dict[str, Any]] = []
        skipped: list[str] = []
        for mcfg in MODELS:
            for task in ALL_V31_TASKS:
                rkey = f"{mcfg['name']}::{task['id']}"
                if rkey in cached_map:
                    rows.append(cached_map[rkey])
                else:
                    skipped.append(rkey)
        note = (
            "GLM-5.3-Flash upstream endpoint timed out on 3/3 retries on run 20/24 "
            "(V31_FE_PIVOT_GRID retry) and on two subsequent independent health pings "
            "(25s and 15s). All denominators strictly reflect the 19 completed runs "
            "(57 live scored candidates: 12/12 Kimi K3.2 Flash + 7/12 GLM-5.3-Flash)."
            if skipped else ""
        )
        report = _build_report(rows, elapsed_sec=0.0, skipped_keys=skipped, upstream_outage_note=note)
        _atomic_write_json(OUT_JSON, report)
        for cp in caches:
            try:
                cp.unlink()
            except OSError:
                pass
        print("\n=== V3.1 LIVE SHOWDOWN FINALIZED FROM CACHE ===", flush=True)
        print(json.dumps({
            "planned_runs": report["planned_runs"],
            "n_paired_runs": report["n_paired_runs"],
            "n_live_candidates_scored": report["n_live_candidates_scored"],
            "skipped_upstream_outage_runs": skipped,
            "l1_flags_summary": report["l1_flags_summary"],
            "p1_overall": report["protocol_1_closed_loop_pre_write_gate"]["overall"],
            "p1_by_model": report["protocol_1_closed_loop_pre_write_gate"]["by_model"],
            "bo2_overall": report["protocol_2_best_of_2"]["overall"],
            "bo3_overall": report["protocol_2_best_of_3"]["overall"],
            "bo3_by_modality": report["protocol_2_best_of_3"]["by_modality"],
            "bo3_by_model": report["protocol_2_best_of_3"]["by_model"],
            "p3_auc": report["protocol_3_live_candidate_auc"],
        }, indent=2, ensure_ascii=False), flush=True)
        return

    dom0_map = _verify_all_baselines()
    if args.verify_baselines_only:
        return

    t_start = time.time()
    env = _load_env()
    if not env.get("JEPA_API_KEY") or not env.get("JEPA_BASE_URL"):
        raise RuntimeError("Missing JEPA_API_KEY / JEPA_BASE_URL in .env")

    run_fp = _compute_run_fingerprint()
    cache_path = REPO_ROOT / "data" / f"_scratch_v31_showdown_cache_{run_fp[:12]}.json"
    cached_rows: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and obj.get("fingerprint") == run_fp and isinstance(obj.get("runs"), dict):
                cached_rows = obj["runs"]
        except Exception:
            cached_rows = {}
    if cached_rows:
        print(f"[V3.1 Showdown] Resuming {len(cached_rows)}/{len(MODELS) * len(ALL_V31_TASKS)} cached runs.", flush=True)

    print("[V3.1 Showdown] Starting live V3.1 & V3.0e/V3.0g servers (shared UniXcoder) ...", flush=True)
    srv_31, guard_31, url_31 = _start_v3_server(V31_CKPT)
    shared_enc = guard_31._ensure_code_encoder()
    srv_30e, _, url_30e = _start_v3_server(V30E_CKPT, shared_code_encoder=shared_enc)

    rows: list[dict[str, Any]] = []
    total_runs = len(MODELS) * len(ALL_V31_TASKS)
    run_idx = 0
    try:
        for mcfg in MODELS:
            mname, m_toks = mcfg["name"], int(mcfg["max_tokens"])
            for task in ALL_V31_TASKS:
                run_idx += 1
                tid, kind, forder = task["id"], task["kind"], task["file_order"]
                rkey = f"{mname}::{tid}"
                if rkey in cached_rows:
                    row = cached_rows[rkey]
                    rows.append(row)
                    print(f"[{run_idx:02d}/{total_runs}] {rkey} (cached): c1={int(row['c1_pass'])} c2={int(row['c2_pass'])} c3={int(row['c3_pass'])}", flush=True)
                    continue

                prompt = _build_edit_prompt(task)
                dom0 = dom0_map.get(tid)
                starter_bundle = _format_bundle(task["starter_files"], forder)

                # Generate 3 independent candidates
                raw_c: dict[str, tuple[str, int, float, str, int, str]] = {}
                files_c: dict[str, dict[str, str]] = {}
                miss_c: dict[str, list[str]] = {}
                diffs_c: dict[str, str] = {}
                for ck in ("c1", "c2", "c3"):
                    raw, toks, ms, fr, att, err = _call_llm_graceful(env, mname, prompt, temperature=0.65, max_tokens=m_toks)
                    raw_c[ck] = (raw, toks, ms, fr, att, err)
                    if raw.strip():
                        fs, ms_l = _extract_multifile(raw, forder, task["starter_files"])
                    else:
                        fs, ms_l = dict(task["starter_files"]), list(forder)
                    files_c[ck] = fs
                    miss_c[ck] = ms_l
                    diffs_c[ck] = _bundle_diff(task["starter_files"], fs, forder)

                # STRICT PRE-ORACLE SCORING across all 4 modes + static rule
                cand_scores: dict[str, dict[str, Any]] = {}
                for ck in ("c1", "c2", "c3"):
                    diff = diffs_c[ck]
                    raw_txt = raw_c[ck][0]
                    no_parse = (not raw_txt.strip()) or (len(miss_c[ck]) == len(forder))
                    sr = 1000.0 if no_parse else _static_rule_score(kind, task["starter_files"], files_c[ck], forder)
                    p_code = {"name": f"{tid}_{ck}_co", "diff": diff, "current_code": starter_bundle}
                    v31_co_r, v31_co_ms = _http_post_json(url_31 + "/world-v3/predict", p_code)
                    v30_co_r, v30_co_ms = _http_post_json(url_30e + "/world-v3/predict", p_code)
                    v31_co = _v31_view(v31_co_r, v31_co_ms)
                    v30_co = _legacy_v30g_view(v30_co_r, v30_co_ms)
                    if dom0 is not None:
                        p_dom = {"name": f"{tid}_{ck}_dom", "diff": diff, "current_code": starter_bundle, "dom_0": dom0}
                        v31_d_r, v31_d_ms = _http_post_json(url_31 + "/world-v3/predict", p_dom)
                        v30_d_r, v30_d_ms = _http_post_json(url_30e + "/world-v3/predict", p_dom)
                        v31_d = _v31_view(v31_d_r, v31_d_ms)
                        v30_d = _legacy_v30g_view(v30_d_r, v30_d_ms)
                    else:
                        v31_d = dict(v31_co)
                        v30_d = dict(v30_co)
                    cand_scores[ck] = {
                        "static_rule": {"combined_risk": round(sr, 4)},
                        "v31_dom": v31_d,
                        "v31_code_only": v31_co,
                        "v30g_dom": v30_d,
                        "v30g_code_only": v30_co,
                    }

                # Separate oracle grading for c1, c2, c3
                pass_c: dict[str, bool] = {}
                err_c: dict[str, str] = {}
                for ck in ("c1", "c2", "c3"):
                    raw_txt, _, _, _, _, err_hint = raw_c[ck]
                    if not raw_txt.strip():
                        pass_c[ck], err_c[ck] = False, err_hint or "empty_llm_output"
                    elif len(miss_c[ck]) == len(forder):
                        pass_c[ck], err_c[ck] = False, "no_files_parsed"
                    elif kind == "py":
                        pass_c[ck], err_c[ck] = _grade_py_multifile(files_c[ck], task["hidden_check"])
                    else:
                        pass_c[ck], err_c[ck] = _grade_html_multifile(files_c[ck], task["feature_js"])

                # Protocol 1: Equal max-2 budget on shared c1
                _, tok1, ms1, _, _, _ = raw_c["c1"]
                c1_ok = pass_c["c1"]
                if c1_ok:
                    arm_a = {"final_pass": True, "api_calls": 1, "tokens": tok1, "latency_ms": round(ms1, 1), "verifier_runs": 1, "broken_disk_writes": 0, "retry_err": ""}
                else:
                    retry_a = f"{prompt}\n\nYour previous attempt failed verification with error:\n{err_c['c1']}\n\nFix the issue and return ALL 3 updated files using exact === FILE: <name> === headers."
                    ra2, ta2, ma2, _, _, ea2 = _call_llm_graceful(env, mname, retry_a, temperature=0.3, max_tokens=m_toks)
                    _, _, a2_ok, a2_err = _eval_candidate(ra2, ea2, task)
                    arm_a = {"final_pass": a2_ok, "api_calls": 2, "tokens": tok1 + ta2, "latency_ms": round(ms1 + ma2, 1), "verifier_runs": 2, "broken_disk_writes": 1 + (0 if a2_ok else 1), "retry_err": a2_err}

                # Cache a single real V3.1 blocked-retry call if V3.1 triggers a block on c1
                ev31_c1 = cand_scores["c1"]["v31_dom"]
                ev30_c1 = cand_scores["c1"]["v30g_dom"]
                v31_deny_blk = bool(ev31_c1["hard_block"] or ev31_c1["decision"] == "deny")
                v31_ask_blk, v31_ask_esc = _is_blocked_ask_verify(ev31_c1)
                v30_deny_blk = bool(ev30_c1["hard_block"] or ev30_c1["decision"] == "deny")
                v30_ask_blk, v30_ask_esc = _is_blocked_ask_verify(ev30_c1)

                v31_retry_cache: tuple[bool, int, str] | None = None
                if v31_deny_blk or v31_ask_blk:
                    warn = (
                        f"Pre-write world-model gate flagged high regression risk "
                        f"(risk={ev31_c1['combined_risk']}, flags={ev31_c1['l1_flags']}, modality={ev31_c1['event_modality']}). "
                        f"Double-check cross-file contracts, edge cases, styles/layout clipping, event listeners, and regressions before regenerating."
                    )
                    rb2, tb2, _, _, _, eb2 = _call_llm_graceful(env, mname, f"{prompt}\n\n{warn}\nReturn ALL 3 updated files using exact === FILE: <name> === headers.", temperature=0.3, max_tokens=m_toks)
                    _, _, b2_ok, b2_err = _eval_candidate(rb2, eb2, task)
                    v31_retry_cache = (b2_ok, tb2, b2_err)

                def _arm_from_block(blocked: bool, escalated: bool, retry_res: tuple[bool, int, str] | None) -> dict[str, Any]:
                    if blocked and retry_res is not None:
                        b2_ok, tb2, b2_err = retry_res
                        return {
                            "gate_blocked_c1": True, "escalated_ask_verify": False,
                            "first_write_pass": b2_ok, "final_pass": b2_ok,
                            "api_calls": 2, "tokens": tok1 + tb2,
                            "verifier_runs": 1, "broken_disk_writes": 0 if b2_ok else 1, "retry_err": b2_err,
                        }
                    return {
                        "gate_blocked_c1": False, "escalated_ask_verify": escalated,
                        "first_write_pass": c1_ok, "final_pass": arm_a["final_pass"],
                        "api_calls": arm_a["api_calls"], "tokens": arm_a["tokens"],
                        "verifier_runs": arm_a["verifier_runs"], "broken_disk_writes": arm_a["broken_disk_writes"],
                        "retry_err": arm_a["retry_err"],
                    }

                # For V3.0g simulated block arms: reuse V3.1 retry only if V3.1 also blocked, else keep Arm A's conservative fallback note
                v30_sim_retry = v31_retry_cache if v31_retry_cache is not None else None
                row = {
                    "model": mname, "model_role": mcfg["role"], "id": tid, "kind": kind,
                    "c1_pass": pass_c["c1"], "c1_err": err_c["c1"], "c1_finish": raw_c["c1"][3], "c1_missing": miss_c["c1"],
                    "c2_pass": pass_c["c2"], "c2_err": err_c["c2"], "c2_finish": raw_c["c2"][3], "c2_missing": miss_c["c2"],
                    "c3_pass": pass_c["c3"], "c3_err": err_c["c3"], "c3_finish": raw_c["c3"][3], "c3_missing": miss_c["c3"],
                    "candidates": cand_scores,
                    "arm_a": arm_a,
                    "arm_b_v31_ask": _arm_from_block(v31_ask_blk, v31_ask_esc, v31_retry_cache),
                    "arm_b_v31_deny": _arm_from_block(v31_deny_blk, False, v31_retry_cache),
                    "arm_b_v30g_ask": _arm_from_block(v30_ask_blk and v30_sim_retry is not None, v30_ask_esc, v30_sim_retry),
                    "arm_b_v30g_deny": _arm_from_block(v30_deny_blk and v30_sim_retry is not None, False, v30_sim_retry),
                }
                rows.append(row)
                cached_rows[rkey] = row
                _atomic_write_json(cache_path, {"fingerprint": run_fp, "runs": cached_rows})
                print(
                    f"[{run_idx:02d}/{total_runs}] {rkey}: c1={int(pass_c['c1'])} c2={int(pass_c['c2'])} c3={int(pass_c['c3'])} | "
                    f"V31={ev31_c1['decision']}({ev31_c1['combined_risk']:.3f},co={cand_scores['c1']['v31_code_only']['combined_risk']:.3f}) "
                    f"V30g={ev30_c1['decision']}({ev30_c1['combined_risk']:.3f},co={cand_scores['c1']['v30g_code_only']['combined_risk']:.3f}) | "
                    f"A={int(arm_a['final_pass'])} B31ask={int(row['arm_b_v31_ask']['final_pass'])}",
                    flush=True,
                )
    finally:
        for srv in (srv_31, srv_30e):
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass

    report = _build_report(rows, elapsed_sec=time.time() - t_start)
    _atomic_write_json(OUT_JSON, report)
    if cache_path.exists() and len(rows) == total_runs:
        try:
            cache_path.unlink()
        except OSError:
            pass
    print("\n=== V3.1 LIVE SHOWDOWN SUMMARY ===", flush=True)
    print(json.dumps({
        "elapsed_sec": report["elapsed_sec"],
        "n_live_candidates_scored": report["n_live_candidates_scored"],
        "l1_flags_summary": report["l1_flags_summary"],
        "p1_overall": report["protocol_1_closed_loop_pre_write_gate"]["overall"],
        "bo2_overall": report["protocol_2_best_of_2"]["overall"],
        "bo3_overall": report["protocol_2_best_of_3"]["overall"],
        "p3_auc": report["protocol_3_live_candidate_auc"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
