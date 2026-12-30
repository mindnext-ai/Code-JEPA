"""V3.6 Structured Contract/AST Violation Attribution Audit & Live Closed-Loop Guided Repair.

Two integrated zero-oracle-leakage evaluation suites (using frozen `data/code_jepa_v35_omni.pt`):
  - Suite 1 (Offline, 0 paid APIs):
      * Attribution clean specificity (`n_violations == 0`) & bug recall across
        `Train (n=296)`, `V3.2 OOD (n=44)`, `V3.4 OOD (n=42)`, and `Live72 (n=72)`.
      * Side-by-side ROC-AUC / Acc@0.5 / TPR@0.72 / FPR@0.72 / ECE comparing
        `V3.5 with_spec` vs `V3.6 (V3.5 + Attribution Gate)` (`attributed_combined_risk`).
      * Offline `Best-of-2` and `Best-of-3` candidate ranking on `Live72` archived runs.
  - Suite 2 (Live Multi-Turn Closed-Loop Repair on 24 unseen 3-file runs):
      * Reuses exact archived Turn-1 `c1` (`ck == 0`) from `data/v33_live_showdown_candidates.jsonl`
        across `12` unseen `ALL_V31_TASKS` x `2` models (`Kimi K3.2 Flash`, `GLM-5.3-Flash`).
      * Compares:
          - Arm 1: `1-shot Standalone` (commit `c1`)
          - Arm 2: `+V3.5 Gate + Blind Retry` (max 2 turns using archived `c2`, 0 diagnosis)
          - Arm 3: `+V3.6 Attribution Offline Best-of-2 / Best-of-3` (`0` new LLM calls)
          - Arm 4: `+V3.6 Attribution-Guided Live Closed-Loop Repair` (max 3 turns `c1 -> r1 -> [r2]`)
      * ALL `/world-v3/predict` calls, violation attributions, repair prompts, and final selection
        execute STRICTLY BEFORE oracle grading. The LLM never receives test assertions or tracebacks.

Outputs:
  - `data/v36_live_repair_candidates.jsonl` (incremental, resumable)
  - `docs/v30/v36_violation_attribution_repair_report.json`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v30_quad_modal_corpus import extract_dom_vector_20  # noqa: E402
from eval_v30e_multifile_llm_showdown import (  # noqa: E402
    _atomic_write_json,
    _bundle_diff,
    _extract_multifile,
    _format_bundle,
    _grade_html_multifile,
    _grade_py_multifile,
    _http_post_json,
    _load_env,
)
from eval_v30f_nonsaturated_showdown import _call_llm_graceful  # noqa: E402
from jepa_world_model.config import WorldModelConfig  # noqa: E402
from jepa_world_model.engine import JEPAWorldModelEngine  # noqa: E402
from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    extract_code_delta_ast_telemetry,
    extract_code_spec_contract_telemetry,
    extract_structured_violation_attribution,
    extract_zero_truncation_diff_topology,
)
from jepa_world_model.v27_observer import probe_web_dir_with_cdp  # noqa: E402
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3, score_with_orthogonal_l1  # noqa: E402
from rtx4060_jepa_guard_server import RTX4060GuardBundle, create_rtx4060_server  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v28_broad_fullstack import _load_jsonl  # noqa: E402
from train_v30b_oss_dom_continual import _compute_ece, _encode_hunks  # noqa: E402
from v31_live_showdown_tasks import ALL_V31_TASKS  # noqa: E402

V35_CKPT = REPO_ROOT / "data" / "code_jepa_v35_omni.pt"
SC_JSONL = REPO_ROOT / "data" / "v35_spec_contract_exec_corpus.jsonl"
LIVE72_JSONL = REPO_ROOT / "data" / "v33_live_showdown_candidates.jsonl"
OUT_REPAIR_JSONL = REPO_ROOT / "data" / "v36_live_repair_candidates.jsonl"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v36_violation_attribution_repair_report.json"

MODEL_MAX_TOKENS: dict[str, int] = {
    "Kimi K3.2 Flash": 10000,
    "GLM-5.3-Flash": 12000,
}


def _ck_ord(ck: Any) -> int:
    s = str(ck)
    if s.isdigit():
        return int(s)
    if s.startswith("c") and s[1:].isdigit():
        return int(s[1:]) - 1
    return 0


def _rank_key_v36(entry: dict[str, Any]) -> tuple[int, int, float]:
    attr = entry.get("attribution") or {}
    return (
        int(attr.get("n_critical") or 0),
        int(attr.get("n_violations") or 0),
        float(attr.get("attributed_combined_risk") if attr.get("attributed_combined_risk") is not None else entry.get("combined_risk") or 0.0),
    )


def _metrics(scores: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    yi = (y >= 0.5).astype(int)
    return {
        "n_rows": int(len(y)),
        "n_pos": int((yi == 1).sum()),
        "n_neg": int((yi == 0).sum()),
        "roc_auc": round(float(roc_auc_score(yi, scores)), 4) if len(set(yi.tolist())) == 2 else 0.0,
        "acc_at_0_5": round(float(np.mean((scores >= 0.5) == (yi == 1))), 4),
        "tpr_at_0_72": round(float(np.mean(scores[yi == 1] >= 0.72)), 4),
        "fpr_at_0_72": round(float(np.mean(scores[yi == 0] >= 0.72)), 4),
        "ece": _compute_ece(scores, y),
    }


def _attr_summary(attrs: list[dict[str, Any]], y_fail: np.ndarray) -> dict[str, Any]:
    yi = (y_fail >= 0.5).astype(int)
    n_clean = int((yi == 0).sum())
    n_bug = int((yi == 1).sum())
    clean_zero = sum(1 for a, l in zip(attrs, yi) if l == 0 and a["n_violations"] == 0)
    bug_hit = sum(1 for a, l in zip(attrs, yi) if l == 1 and a["n_violations"] > 0)
    bug_crit = sum(1 for a, l in zip(attrs, yi) if l == 1 and a["n_critical"] > 0)
    cnt_bug = Counter(cd for a, l in zip(attrs, yi) if l == 1 for cd in a["violation_codes"])
    cnt_fp = Counter(cd for a, l in zip(attrs, yi) if l == 0 for cd in a["violation_codes"])
    return {
        "n_rows": int(len(yi)),
        "n_clean": n_clean,
        "n_bug": n_bug,
        "clean_zero_violation_count": clean_zero,
        "clean_specificity": round(clean_zero / max(1, n_clean), 4),
        "bug_violation_recall": round(bug_hit / max(1, n_bug), 4),
        "bug_critical_recall": round(bug_crit / max(1, n_bug), 4),
        "top_bug_violation_codes": cnt_bug.most_common(12),
        "top_clean_fp_codes": cnt_fp.most_common(8),
    }


def run_offline_audit() -> tuple[dict[str, Any], dict[tuple[str, str, int], dict[str, Any]]]:
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device)
    model, _ = OmniWorldJEPAV3.load_checkpoint(V35_CKPT, map_location=device)
    model = model.to(device).eval()

    sc_all = _load_jsonl(SC_JSONL)
    tr_rows = [r for r in sc_all if r["split"] == "train"]
    v32_oo = [r for r in sc_all if r["split"] == "ood" and r["source"] == "v32_greenfield_exec_corpus.jsonl"]
    v34_oo = [r for r in sc_all if r["split"] == "ood" and r["source"] == "v34_multifile_fullstack_exec_corpus.jsonl"]
    task_prompts = {t["id"]: t["prompt"] for t in ALL_V31_TASKS}
    live_rows = _load_jsonl(LIVE72_JSONL)

    def _score_rows(rs: list[dict[str, Any]], *, is_live: bool = False) -> dict[str, Any]:
        ctx_key = "starter_bundle" if is_live else "starter_code"
        ch, chm = _encode_hunks(enc, [r[ctx_key] for r in rs], max_hunks=4)
        ah, ahm = _encode_hunks(enc, [r["diff"] or "empty" for r in rs], max_hunks=6)
        specs_txt = [task_prompts[r["id"]] if is_live else r["spec_text"] for r in rs]
        se = _encode_hunks(enc, specs_txt, max_hunks=1)[0][:, 0, :].astype(np.float32)
        tp = np.stack([extract_zero_truncation_diff_topology(r["diff"]) for r in rs]).astype(np.float32)
        ast_v = np.stack([extract_code_delta_ast_telemetry(r["diff"], current_code=r[ctx_key]) for r in rs]).astype(np.float32)
        sp_v = np.stack([extract_code_spec_contract_telemetry(st, r["diff"], current_code=r[ctx_key]) for st, r in zip(specs_txt, rs)]).astype(np.float32)
        y = np.asarray([(0.0 if r["pass"] else 1.0) if is_live else float(r["exec_fail"]) for r in rs], dtype=np.float32)
        is_py = np.asarray([r["kind"] == "py" for r in rs], dtype=bool)
        attrs = [
            extract_structured_violation_attribution(r["diff"], current_code=r[ctx_key], spec_text=st)
            for st, r in zip(specs_txt, rs)
        ]
        attr_risks = np.asarray([float(a["attribution_risk"]) for a in attrs], dtype=np.float64)

        co_v35 = np.zeros(len(rs), dtype=np.float64)
        dom_v35 = np.zeros(len(rs), dtype=np.float64)
        with torch.no_grad():
            for i, r in enumerate(rs):
                o_co = model.predict(
                    code=torch.tensor(ch[i : i + 1], device=device),
                    code_hunk_mask=torch.tensor(chm[i : i + 1], device=device),
                    act_code=torch.tensor(ah[i : i + 1], device=device),
                    act_hunk_mask=torch.tensor(ahm[i : i + 1], device=device),
                    topo=torch.tensor(tp[i : i + 1], device=device),
                    code_ast=torch.tensor(ast_v[i : i + 1], device=device),
                    code_spec=torch.tensor(sp_v[i : i + 1], device=device),
                    spec_emb=torch.tensor(se[i : i + 1], device=device),
                    event_modality="code",
                )
                r_co = float(o_co["event_risk"].item())
                co_v35[i] = float(score_with_orthogonal_l1(r_co, r["diff"])["combined_risk"]) if is_live else r_co
                if is_live and r.get("dom_0") is not None:
                    o_d = model.predict(
                        code=torch.tensor(ch[i : i + 1], device=device),
                        code_hunk_mask=torch.tensor(chm[i : i + 1], device=device),
                        dom=torch.tensor(np.asarray(r["dom_0"], dtype=np.float32)[None, :], device=device),
                        act_code=torch.tensor(ah[i : i + 1], device=device),
                        act_hunk_mask=torch.tensor(ahm[i : i + 1], device=device),
                        topo=torch.tensor(tp[i : i + 1], device=device),
                        code_ast=torch.tensor(ast_v[i : i + 1], device=device),
                        code_spec=torch.tensor(sp_v[i : i + 1], device=device),
                        spec_emb=torch.tensor(se[i : i + 1], device=device),
                        event_modality="dom",
                    )
                    dom_v35[i] = float(score_with_orthogonal_l1(float(o_d["event_risk"].item()), r["diff"])["combined_risk"])
                else:
                    dom_v35[i] = co_v35[i]

        co_v36 = np.minimum(1.0, np.maximum(co_v35, attr_risks))
        dom_v36 = np.minimum(1.0, np.maximum(dom_v35, attr_risks))
        return {
            "y": y, "is_py": is_py, "attrs": attrs,
            "co_v35": co_v35, "co_v36": co_v36,
            "dom_v35": dom_v35, "dom_v36": dom_v36,
        }

    tr_res = _score_rows(tr_rows)
    v32_res = _score_rows(v32_oo)
    v34_res = _score_rows(v34_oo)
    l72_res = _score_rows(live_rows, is_live=True)

    del enc, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _pack_slice(res: dict[str, Any], *, dom_mode: bool = False) -> dict[str, Any]:
        s35 = res["dom_v35"] if dom_mode else res["co_v35"]
        s36 = res["dom_v36"] if dom_mode else res["co_v36"]
        py_m = res["is_py"]
        return {
            "v35_with_spec": {"all": _metrics(s35, res["y"]), "py": _metrics(s35[py_m], res["y"][py_m]), "fe_js": _metrics(s35[~py_m], res["y"][~py_m])},
            "v36_with_attr": {"all": _metrics(s36, res["y"]), "py": _metrics(s36[py_m], res["y"][py_m]), "fe_js": _metrics(s36[~py_m], res["y"][~py_m])},
        }

    live_lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for i, r in enumerate(live_rows):
        key = (str(r["model"]), str(r["id"]), _ck_ord(r["ck"]))
        a = dict(l72_res["attrs"][i])
        a["attributed_combined_risk"] = round(float(l72_res["dom_v36"][i]), 4)
        a["attributed_co_risk"] = round(float(l72_res["co_v36"][i]), 4)
        live_lookup[key] = {
            "row": r,
            "v35_dom_risk": round(float(l72_res["dom_v35"][i]), 4),
            "v35_co_risk": round(float(l72_res["co_v35"][i]), 4),
            "attribution": a,
        }

    # Offline Best-of-2 / Best-of-3 across archived 24 paired runs
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for v in live_lookup.values():
        r = v["row"]
        groups.setdefault((str(r["model"]), str(r["id"])), []).append(v)

    def _bo_rate(k: int, key_fn: Any) -> float:
        wins = 0
        for items in groups.values():
            sub = sorted(items, key=lambda x: _ck_ord(x["row"]["ck"]))[:k]
            pick = min(sub, key=key_fn)
            if bool(pick["row"]["pass"]):
                wins += 1
        return round(wins / max(1, len(groups)), 4)

    audit = {
        "attribution_stats": {
            "train_296": _attr_summary(tr_res["attrs"], tr_res["y"]),
            "v32_ood_44": _attr_summary(v32_res["attrs"], v32_res["y"]),
            "v34_ood_42": _attr_summary(v34_res["attrs"], v34_res["y"]),
            "live72": _attr_summary(l72_res["attrs"], l72_res["y"]),
        },
        "v32_ood": _pack_slice(v32_res),
        "v34_ood": _pack_slice(v34_res),
        "combined_8repo_ood": {
            "v35_macro_all_auc": round(0.5 * (_metrics(v32_res["co_v35"], v32_res["y"])["roc_auc"] + _metrics(v34_res["co_v35"], v34_res["y"])["roc_auc"]), 4),
            "v36_macro_all_auc": round(0.5 * (_metrics(v32_res["co_v36"], v32_res["y"])["roc_auc"] + _metrics(v34_res["co_v36"], v34_res["y"])["roc_auc"]), 4),
            "v35_combined_fpr_at_0_72": round((_metrics(v32_res["co_v35"], v32_res["y"])["fpr_at_0_72"] * 12 + _metrics(v34_res["co_v35"], v34_res["y"])["fpr_at_0_72"] * 12) / 24.0, 4),
            "v36_combined_fpr_at_0_72": round((_metrics(v32_res["co_v36"], v32_res["y"])["fpr_at_0_72"] * 12 + _metrics(v34_res["co_v36"], v34_res["y"])["fpr_at_0_72"] * 12) / 24.0, 4),
        },
        "live72_dom_mode": _pack_slice(l72_res, dom_mode=True),
        "live72_code_only_mode": _pack_slice(l72_res, dom_mode=False),
        "live72_offline_ranking": {
            "n_runs": len(groups),
            "oneshot_c1": _bo_rate(1, lambda x: _ck_ord(x["row"]["ck"])),
            "oracle_pass_at_2": round(sum(1 for items in groups.values() if any(x["row"]["pass"] for x in sorted(items, key=lambda z: _ck_ord(z["row"]["ck"]))[:2])) / max(1, len(groups)), 4),
            "oracle_pass_at_3": round(sum(1 for items in groups.values() if any(x["row"]["pass"] for x in items)) / max(1, len(groups)), 4),
            "v35_dom_bo2": _bo_rate(2, lambda x: (x["v35_dom_risk"], _ck_ord(x["row"]["ck"]))),
            "v35_dom_bo3": _bo_rate(3, lambda x: (x["v35_dom_risk"], _ck_ord(x["row"]["ck"]))),
            "v36_attr_dom_bo2": _bo_rate(2, lambda x: (x["attribution"]["n_critical"], x["attribution"]["attributed_combined_risk"], x["attribution"]["n_violations"], _ck_ord(x["row"]["ck"]))),
            "v36_attr_dom_bo3": _bo_rate(3, lambda x: (x["attribution"]["n_critical"], x["attribution"]["attributed_combined_risk"], x["attribution"]["n_violations"], _ck_ord(x["row"]["ck"]))),
            "v36_attr_co_bo2": _bo_rate(2, lambda x: (x["attribution"]["n_critical"], x["attribution"]["attributed_co_risk"], x["attribution"]["n_violations"], _ck_ord(x["row"]["ck"]))),
            "v36_attr_co_bo3": _bo_rate(3, lambda x: (x["attribution"]["n_critical"], x["attribution"]["attributed_co_risk"], x["attribution"]["n_violations"], _ck_ord(x["row"]["ck"]))),
        },
    }
    return audit, live_lookup


def _build_repair_prompt(task: dict[str, Any], prev_files: dict[str, str], attr: dict[str, Any]) -> str:
    file_order = list(task["file_order"])
    expected = ", ".join(file_order)
    blocks = []
    for fn in file_order:
        ext = Path(fn).suffix.lstrip(".")
        lang = {"py": "python", "js": "js", "css": "css", "html": "html"}.get(ext, ext)
        blocks.append(f"=== FILE: {fn} ===\n```{lang}\n{prev_files[fn]}```")
    if attr.get("repair_prompt"):
        diag_block = f"Automated pre-execution contract/AST checks detected these concrete issues:\n{attr['repair_prompt']}\n"
    else:
        diag_block = (
            "Automated pre-execution world-model risk scoring flagged elevated regression risk "
            "(no single AST rule fired). Re-verify every edge case, error guard, DOM selector/event wiring, "
            "and cross-file import/export against the specification.\n"
        )
    return (
        "You are repairing a multi-file repository edit before it is written to disk.\n"
        "You do NOT have test assertions; use ONLY the specification and the pre-execution diagnostic below.\n\n"
        f"Specification:\n{task['prompt']}\n\n"
        f"Pre-execution JEPA V3.6 Diagnostic:\n{diag_block}\n"
        f"Current Candidate Files ({expected}):\n\n" + "\n\n".join(blocks) + "\n\n"
        f"Output ALL files ({expected}) with complete, corrected contents using EXACTLY this format "
        "(each file in its own fenced code block):\n"
        "=== FILE: <filename> ===\n```<lang>\n<full file content>\n```\n"
        "No prose outside file blocks. Do NOT omit unchanged files."
    )


def _apply_diff_to_files_dict(starter_files: dict[str, str], diff_text: str) -> dict[str, str]:
    from jepa_world_model.spatial_true_jepa import _apply_unified_diff_to_bundle, _split_noeol_concat_diff
    bundle = _format_bundle(starter_files, list(starter_files.keys()))
    _, after_files, _, _ = _apply_unified_diff_to_bundle(bundle, _split_noeol_concat_diff(diff_text, starter_files))
    out = dict(starter_files)
    for k in starter_files:
        if k in after_files:
            out[k] = after_files[k]
    return out


def _probe_html_dom0() -> dict[str, list[float]]:
    dom0_map: dict[str, list[float]] = {}
    for task in ALL_V31_TASKS:
        if task["kind"] != "html":
            continue
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for fn, content in task["starter_files"].items():
                (d / fn).write_text(content, encoding="utf-8")
            pr = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
            if not pr.get("ok"):
                raise RuntimeError(f"CDP probe failed for {task['id']}: {pr.get('error')}")
            dom0_map[task["id"]] = extract_dom_vector_20(
                pr.get("dom") or {}, pr.get("interaction") or {},
                pr.get("console_errors") or [], pr.get("page_errors") or [],
            )
    return dom0_map


def _grade_task_files(task: dict[str, Any], files: dict[str, str]) -> tuple[bool, str]:
    if task["kind"] == "py":
        return _grade_py_multifile(files, task["hidden_check"])
    return _grade_html_multifile(files, task["feature_js"])


def _start_live_v35_server() -> tuple[Any, str]:
    cfg = WorldModelConfig.from_env(dotenv_path=None)
    cfg.use_llm_predictor = False
    engine = JEPAWorldModelEngine(config=cfg)
    guard = RTX4060GuardBundle(
        v1_ckpt=REPO_ROOT / "data" / "missing_v1.pt",
        v2_ckpt=None, v3_ckpt=None, v30_ckpt=V35_CKPT,
        patch_block_threshold=0.72, patch_ask_threshold=0.55,
    )
    guard._ensure_v30()
    srv = create_rtx4060_server("127.0.0.1", 0, engine, guard, auth_token="")
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def run_live_repair(live_lookup: dict[tuple[str, str, int], dict[str, Any]], *, max_repair_turns: int = 2) -> dict[str, Any]:
    env = _load_env()
    dom0_map = _probe_html_dom0()
    tasks_by_id = {t["id"]: t for t in ALL_V31_TASKS}
    srv, base_url = _start_live_v35_server()

    # Load resumable checkpoint if present
    done_records: dict[tuple[str, str], dict[str, Any]] = {}
    if OUT_REPAIR_JSONL.exists():
        for rec in _load_jsonl(OUT_REPAIR_JSONL):
            done_records[(str(rec["model"]), str(rec["task_id"]))] = rec

    run_keys = sorted({(m, tid) for (m, tid, ck) in live_lookup if ck == 0})
    print(f"[V3.6 Live Repair] {len(run_keys)} runs (already cached={len(done_records)}), max_repair_turns={max_repair_turns}", flush=True)

    try:
        for idx, (model_name, task_id) in enumerate(run_keys, 1):
            if (model_name, task_id) in done_records:
                continue
            task = tasks_by_id[task_id]
            starter_files = dict(task["starter_files"])
            file_order = list(starter_files.keys())
            starter_bundle = _format_bundle(starter_files, file_order)
            dom0 = dom0_map.get(task_id)

            c1_entry = live_lookup[(model_name, task_id, 0)]
            c2_entry = live_lookup.get((model_name, task_id, 1))
            c1_diff = str(c1_entry["row"]["diff"] or "")
            c1_files = _apply_diff_to_files_dict(starter_files, c1_diff)

            # Live HTTP score of c1 strictly before any repair or oracle grading
            c1_pred, _ = _http_post_json(f"{base_url}/world-v3/predict", {
                "name": f"{task_id}_c1",
                "diff": c1_diff,
                "current_code": starter_bundle,
                "spec_text": task["prompt"],
                **({"dom_0": dom0} if dom0 is not None else {}),
                "event_modality": "dom" if dom0 is not None else "code",
            })
            c1_attr = dict(c1_pred.get("attribution") or {})
            c1_comb = float(c1_pred.get("combined_risk") or 0.0)
            c1_acomb = float(c1_attr.get("attributed_combined_risk") or c1_comb)
            c1_nv = int(c1_attr.get("n_violations") or 0)

            candidates: list[dict[str, Any]] = [{
                "turn": 0,
                "label": "c1",
                "files": c1_files,
                "diff": c1_diff,
                "combined_risk": round(c1_comb, 4),
                "attributed_combined_risk": round(c1_acomb, 4),
                "n_violations": c1_nv,
                "n_critical": int(c1_attr.get("n_critical") or 0),
                "violation_codes": list(c1_attr.get("violation_codes") or []),
                "repair_directives": list(c1_attr.get("repair_directives") or []),
                "tokens": 0,
                "latency_ms": 0.0,
            }]

            extra_llm_calls = 0
            total_repair_tokens = 0
            c1_nc = int(c1_attr.get("n_critical") or 0)
            need_repair = (c1_nc > 0) or (c1_acomb >= 0.55) or (c1_nv > 0 and c1_acomb >= 0.35)
            cur_cand = candidates[0]
            cur_attr = c1_attr
            for rt in range(1, max_repair_turns + 1):
                if not need_repair:
                    break
                prompt = _build_repair_prompt(task, cur_cand["files"], cur_attr)
                max_toks = MODEL_MAX_TOKENS.get(model_name, 10000)
                try:
                    raw_txt, toks, lat_ms, fr, _att, _err = _call_llm_graceful(
                        env, model_name, prompt, temperature=0.3, max_tokens=max_toks,
                    )
                except Exception as exc:
                    print(f"  [WARN] {model_name}::{task_id} r{rt} LLM error: {type(exc).__name__}: {str(exc)[:80]}", flush=True)
                    break
                extra_llm_calls += 1
                total_repair_tokens += int(toks or 0)
                parsed, missing_files = _extract_multifile(raw_txt, file_order, cur_cand["files"])
                if len(missing_files) == len(file_order):
                    print(f"  [WARN] {model_name}::{task_id} r{rt} unparseable (fr={fr}, toks={toks}, missing={missing_files})", flush=True)
                    break
                r_diff = _bundle_diff(starter_files, parsed, file_order)
                r_pred, _ = _http_post_json(f"{base_url}/world-v3/predict", {
                    "name": f"{task_id}_r{rt}",
                    "diff": r_diff,
                    "current_code": starter_bundle,
                    "spec_text": task["prompt"],
                    **({"dom_0": dom0} if dom0 is not None else {}),
                    "event_modality": "dom" if dom0 is not None else "code",
                })
                r_attr = dict(r_pred.get("attribution") or {})
                r_comb = float(r_pred.get("combined_risk") or 0.0)
                r_acomb = float(r_attr.get("attributed_combined_risk") or r_comb)
                r_nv = int(r_attr.get("n_violations") or 0)
                r_entry = {
                    "turn": rt,
                    "label": f"r{rt}",
                    "files": parsed,
                    "diff": r_diff,
                    "combined_risk": round(r_comb, 4),
                    "attributed_combined_risk": round(r_acomb, 4),
                    "n_violations": r_nv,
                    "n_critical": int(r_attr.get("n_critical") or 0),
                    "violation_codes": list(r_attr.get("violation_codes") or []),
                    "repair_directives": list(r_attr.get("repair_directives") or []),
                    "tokens": int(toks or 0),
                    "latency_ms": round(float(lat_ms or 0.0), 1),
                }
                candidates.append(r_entry)
                cur_cand = r_entry
                cur_attr = r_attr
                need_repair = (int(r_attr.get("n_critical") or 0) > 0) or (r_acomb >= 0.72)

            # Select best candidate strictly BEFORE oracle grading
            best_c = min(
                candidates,
                key=lambda x: (x["n_critical"], x["attributed_combined_risk"], x["n_violations"], x["turn"]),
            )
            # Arm 4 oracle grade (ONLY AFTER selection)
            final_pass, final_err = _grade_task_files(task, best_c["files"])
            c1_pass = bool(c1_entry["row"]["pass"])

            # Arm 2: V3.5 Gate + Blind Retry (archived c2, ask>=0.55 & strict>=0.72)
            v35_blind_ask_pass = c1_pass
            v35_blind_ask_calls = 0
            if c2_entry is not None and (c1_comb >= 0.55 or bool(c1_pred.get("hard_block")) or bool(c1_pred.get("l1_flags"))):
                v35_blind_ask_calls = 1
                pick_b = min((c1_entry, c2_entry), key=lambda z: (float(z["v35_dom_risk"]), _ck_ord(z["row"]["ck"])))
                v35_blind_ask_pass = bool(pick_b["row"]["pass"])
            v35_blind_deny_pass = c1_pass
            v35_blind_deny_calls = 0
            if c2_entry is not None and (c1_comb >= 0.72 or bool(c1_pred.get("hard_block"))):
                v35_blind_deny_calls = 1
                pick_d = min((c1_entry, c2_entry), key=lambda z: (float(z["v35_dom_risk"]), _ck_ord(z["row"]["ck"])))
                v35_blind_deny_pass = bool(pick_d["row"]["pass"])

            # Compact record (no huge file dumps required, keep diffs & trajectory)
            rec = {
                "model": model_name,
                "task_id": task_id,
                "kind": task["kind"],
                "c1_pass": c1_pass,
                "c1_combined_risk": round(c1_comb, 4),
                "c1_attr_risk": round(c1_acomb, 4),
                "c1_n_violations": c1_nv,
                "c1_violation_codes": list(c1_attr.get("violation_codes") or []),
                "v35_blind_ask_pass": v35_blind_ask_pass,
                "v35_blind_ask_extra_calls": v35_blind_ask_calls,
                "v35_blind_deny_pass": v35_blind_deny_pass,
                "v35_blind_deny_extra_calls": v35_blind_deny_calls,
                "v36_selected_label": best_c["label"],
                "v36_selected_turn": best_c["turn"],
                "v36_final_pass": final_pass,
                "v36_final_err": str(final_err)[:200],
                "v36_extra_llm_calls": extra_llm_calls,
                "v36_total_repair_tokens": total_repair_tokens,
                "trajectory": [
                    {k: v for k, v in c.items() if k not in ("files", "diff")}
                    for c in candidates
                ],
            }
            done_records[(model_name, task_id)] = rec
            with OUT_REPAIR_JSONL.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"  [{idx:2d}/{len(run_keys)}] {model_name:15s} {task_id:22s} "
                f"c1={'P' if c1_pass else 'F'}(nv={c1_nv},ar={c1_acomb:.2f}) -> "
                f"r={extra_llm_calls} sel={best_c['label']} "
                f"v36={'P' if final_pass else 'F'} | blind_ask={'P' if v35_blind_ask_pass else 'F'}",
                flush=True,
            )
    finally:
        srv.shutdown()
        srv.server_close()

    all_recs = [done_records[k] for k in sorted(done_records)]
    n = max(1, len(all_recs))

    def _agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        m = max(1, len(rs))
        return {
            "n_runs": len(rs),
            "arm1_oneshot_pass_rate": round(sum(1 for x in rs if x["c1_pass"]) / m, 4),
            "arm2_v35_blind_ask_pass_rate": round(sum(1 for x in rs if x["v35_blind_ask_pass"]) / m, 4),
            "arm2_v35_blind_ask_extra_calls": int(sum(x["v35_blind_ask_extra_calls"] for x in rs)),
            "arm2_v35_blind_deny_pass_rate": round(sum(1 for x in rs if x["v35_blind_deny_pass"]) / m, 4),
            "arm2_v35_blind_deny_extra_calls": int(sum(x["v35_blind_deny_extra_calls"] for x in rs)),
            "arm4_v36_guided_repair_pass_rate": round(sum(1 for x in rs if x["v36_final_pass"]) / m, 4),
            "arm4_v36_extra_llm_calls": int(sum(x["v36_extra_llm_calls"] for x in rs)),
            "arm4_v36_total_repair_tokens": int(sum(x["v36_total_repair_tokens"] for x in rs)),
            "fixed_fail_to_pass": int(sum(1 for x in rs if (not x["c1_pass"]) and x["v36_final_pass"])),
            "regressed_pass_to_fail": int(sum(1 for x in rs if x["c1_pass"] and (not x["v36_final_pass"]))),
            "broken_disk_writes_oneshot": int(sum(1 for x in rs if not x["c1_pass"])),
            "broken_disk_writes_v36": int(sum(1 for x in rs if not x["v36_final_pass"])),
            "triggered_repair_runs": int(sum(1 for x in rs if x["v36_extra_llm_calls"] > 0)),
        }

    return {
        "overall": _agg(all_recs),
        "by_kind": {
            k: _agg([x for x in all_recs if x["kind"] == k])
            for k in sorted({x["kind"] for x in all_recs})
        },
        "by_model": {
            md: _agg([x for x in all_recs if x["model"] == md])
            for md in sorted({x["model"] for x in all_recs})
        },
        "runs": all_recs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--max-repair-turns", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    audit, live_lookup = run_offline_audit()
    live_repair: dict[str, Any] | None = None
    if not args.offline_only:
        live_repair = run_live_repair(live_lookup, max_repair_turns=args.max_repair_turns)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "checkpoint": str(V35_CKPT.relative_to(REPO_ROOT)),
        "offline_audit": audit,
        "live_closed_loop_repair": live_repair,
    }
    _atomic_write_json(OUT_JSON, report)
    print(json.dumps({
        "elapsed_sec": report["elapsed_sec"],
        "attr_train_clean_spec": audit["attribution_stats"]["train_296"]["clean_specificity"],
        "attr_live72_clean_spec": audit["attribution_stats"]["live72"]["clean_specificity"],
        "attr_live72_bug_recall": audit["attribution_stats"]["live72"]["bug_violation_recall"],
        "combined_8repo_v35_vs_v36": audit["combined_8repo_ood"],
        "live72_dom_v35_vs_v36": {
            "v35_auc": audit["live72_dom_mode"]["v35_with_spec"]["all"]["roc_auc"],
            "v36_auc": audit["live72_dom_mode"]["v36_with_attr"]["all"]["roc_auc"],
            "v36_fpr": audit["live72_dom_mode"]["v36_with_attr"]["all"]["fpr_at_0_72"],
            "v36_tpr": audit["live72_dom_mode"]["v36_with_attr"]["all"]["tpr_at_0_72"],
        },
        "live72_offline_ranking": audit["live72_offline_ranking"],
        "live_closed_loop_overall": live_repair["overall"] if live_repair else None,
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
