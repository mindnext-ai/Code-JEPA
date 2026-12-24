"""V2.9c Tri-Expert Router Evaluation across 4 Zero-Overlap Suites.

Verifies that routing by `(has_dom_0, n_files, diff_len)` + outer orthogonal L1 gate:
  - `has_dom_0 == True` -> `CodeJEPAV29c` (`dom_branch` + `T=2.5475` temperature scaling)
  - `has_dom_0 == False`, short single-file -> `CodeJEPAV27c` (`diff[:1600]`)
  - `has_dom_0 == False`, multi-file / long `>1600c` -> `CodeJEPAV28b` (`multihunk_6`)

Evaluates strictly zero-overlap suites:
  1) 13 Real OSS OOD Web Apps (`104` rows, `dom_0` present)
  2) 11 Sealed External Repos (`250` pairs, no DOM)
  3) M4-C2 Short Subtle Regressions (`24` pairs, no DOM)
  4) M1 CF-120 Counterfactuals (`120` pairs, no DOM)

Saves raw metrics to `docs/v29/tri_expert_router_report.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import SUBTLE_PAIRS  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CONTRACT_ACTION_DIM,
    CodeJEPAV27,
    apply_temperature_scaling,
    classify_diff_route,
    evaluate_orthogonal_l1_contract_gate,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    V28_SEALED_JSONL,
    _combine_l1,
    _encode_diffs_multihunk,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
    _score_code,
)

V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
V28B_CKPT = REPO_ROOT / "data" / "code_jepa_v28b.pt"
V29C_CKPT = REPO_ROOT / "data" / "code_jepa_v29c_dom.pt"
OSS_JSONL = REPO_ROOT / "data" / "v29c_real_oss_dom_corpus.jsonl"
OUT_JSON = REPO_ROOT / "docs" / "v29" / "tri_expert_router_report.json"


def _ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(probs[m])) - float(np.mean(y[m])))
    return round(ece, 4)


def _route_code_suite(
    diffs_a: list[str],
    diffs_b: list[str],
    ea_short: np.ndarray,
    eb_short: np.ndarray,
    ea_mh: np.ndarray,
    eb_mh: np.ndarray,
    ta: np.ndarray,
    tb: np.ndarray,
    la: np.ndarray,
    lb: np.ndarray,
    m_v27c: CodeJEPAV27,
    m_v28b: CodeJEPAV27,
    device: torch.device,
) -> dict[str, Any]:
    s27a, s27b = _score_code(m_v27c, ea_short, ta, device), _score_code(m_v27c, eb_short, tb, device)
    s28a, s28b = _score_code(m_v28b, ea_mh, ta, device), _score_code(m_v28b, eb_mh, tb, device)
    ra = np.zeros(len(diffs_a), dtype=np.float32)
    rb = np.zeros(len(diffs_b), dtype=np.float32)
    n_28 = 0
    for i, (da, db) in enumerate(zip(diffs_a, diffs_b)):
        if classify_diff_route(da, has_dom=False)["route"] == "v28b_multihunk_6":
            ra[i] = s28a[i]
            n_28 += 1
        else:
            ra[i] = s27a[i]
        if classify_diff_route(db, has_dom=False)["route"] == "v28b_multihunk_6":
            rb[i] = s28b[i]
            n_28 += 1
        else:
            rb[i] = s27b[i]
    return {
        "n_pairs": len(diffs_a),
        "routed_to_v28b": f"{n_28}/{2 * len(diffs_a)}",
        "routed_neural_acc": _pair_acc(ra, rb),
        "routed_neural_auc": _pair_auc(ra, rb),
        "routed_plus_l1_acc": _pair_acc(_combine_l1(ra, la), _combine_l1(rb, lb)),
        "routed_plus_l1_auc": _pair_auc(_combine_l1(ra, la), _combine_l1(rb, lb)),
    }


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m_v27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_v28b, _ = CodeJEPAV27.load_checkpoint(V28B_CKPT, map_location=device)
    m_v29c, extra_29c = CodeJEPAV27.load_checkpoint(V29C_CKPT, map_location=device)
    m_v27c = m_v27c.to(device).eval()
    m_v28b = m_v28b.to(device).eval()
    m_v29c = m_v29c.to(device).eval()
    temp_dom = float((extra_29c.get("dom_calibration") or {}).get("temperature", 2.5475))

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    # 1. Real OSS OOD (13 apps, 104 rows, has_dom=True -> v29c + temperature + L1)
    oss_ood = [r for r in _load_jsonl(OSS_JSONL) if r["split"] == "ood"]
    oss_diffs = [r["diff"] for r in oss_ood]
    oss_routes = [classify_diff_route(d, has_dom=True)["route"] for d in oss_diffs]
    oss_emb = enc.encode_texts([d[:1600] for d in oss_diffs], batch_size=32).astype(np.float32)
    oss_d0 = np.asarray([r["dom_0"] for r in oss_ood], dtype=np.float32)
    oss_tp = np.asarray([r["topo_24"] for r in oss_ood], dtype=np.float32)
    oss_y = np.asarray([float(r["exec_fail"]) for r in oss_ood], dtype=np.float32)
    oss_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in oss_diffs], dtype=np.float32)
    zero_ct = torch.zeros((len(oss_ood), CONTRACT_ACTION_DIM), dtype=torch.float32, device=device)
    with torch.no_grad():
        e_t = torch.tensor(oss_emb, device=device)
        out = m_v29c.predict(
            code=e_t,
            dom=torch.tensor(oss_d0, device=device),
            act_text=e_t,
            topo=torch.tensor(oss_tp, device=device),
            contract=zero_ct,
            event_modality="code",
        )
        raw_p = out["event_risk"].cpu().numpy()
    cal_p = np.asarray([apply_temperature_scaling(float(x), temp_dom) for x in raw_p], dtype=np.float32)
    l1_p = _combine_l1(cal_p, oss_l1)
    res_oss = {
        "n_rows": len(oss_ood),
        "routed_to_v29c": f"{sum(1 for x in oss_routes if x == 'v29c_dom_calibrated')}/{len(oss_routes)}",
        "temperature": temp_dom,
        "raw_auc": round(float(roc_auc_score(oss_y, raw_p)), 4),
        "calibrated_auc": round(float(roc_auc_score(oss_y, cal_p)), 4),
        "calibrated_acc_at_0.5": round(float(np.mean((cal_p >= 0.5).astype(int) == oss_y.astype(int))), 4),
        "calibrated_ece": _ece(cal_p, oss_y),
        "calibrated_nll": round(float(log_loss(oss_y.astype(int), np.clip(cal_p, 1e-6, 1 - 1e-6))), 4),
        "calibrated_brier": round(float(brier_score_loss(oss_y.astype(int), np.clip(cal_p, 1e-6, 1 - 1e-6))), 4),
        "plus_l1_auc": round(float(roc_auc_score(oss_y, l1_p)), 4),
        "plus_l1_acc_at_0.5": round(float(np.mean((l1_p >= 0.5).astype(int) == oss_y.astype(int))), 4),
    }

    # 2. 11 Sealed External Repos (250 pairs, no DOM)
    sealed = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))
    df = [p["forward"] for p in sealed]
    dr = [p["reverse_bug"] for p in sealed]
    sf_s = enc.encode_texts([d[:1600] for d in df], batch_size=64).astype(np.float32)
    sr_s = enc.encode_texts([d[:1600] for d in dr], batch_size=64).astype(np.float32)
    sf_m = _encode_diffs_multihunk(enc, df, max_hunks=6).astype(np.float32)
    sr_m = _encode_diffs_multihunk(enc, dr, max_hunks=6).astype(np.float32)
    sf_t = np.stack([extract_zero_truncation_diff_topology(d) for d in df]).astype(np.float32)
    sr_t = np.stack([extract_zero_truncation_diff_topology(d) for d in dr]).astype(np.float32)
    sf_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in df], dtype=np.float32)
    sr_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dr], dtype=np.float32)
    res_sealed = _route_code_suite(df, dr, sf_s, sr_s, sf_m, sr_m, sf_t, sr_t, sf_l, sr_l, m_v27c, m_v28b, device)

    # 3. M4-C2 Subtle Regressions (24 pairs, no DOM)
    dg = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    cg_s = enc.encode_texts([d[:1600] for d in dg], batch_size=32).astype(np.float32)
    cb_s = enc.encode_texts([d[:1600] for d in db], batch_size=32).astype(np.float32)
    cg_m = _encode_diffs_multihunk(enc, dg, max_hunks=6).astype(np.float32)
    cb_m = _encode_diffs_multihunk(enc, db, max_hunks=6).astype(np.float32)
    cg_t = np.stack([extract_zero_truncation_diff_topology(d) for d in dg]).astype(np.float32)
    cb_t = np.stack([extract_zero_truncation_diff_topology(d) for d in db]).astype(np.float32)
    cg_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dg], dtype=np.float32)
    cb_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db], dtype=np.float32)
    res_c2 = _route_code_suite(dg, db, cg_s, cb_s, cg_m, cb_m, cg_t, cb_t, cg_l, cb_l, m_v27c, m_v28b, device)

    # 4. M1 CF-120 (120 pairs, no DOM)
    m1_items = _load_m1_pairs_cached(enc)
    by_pid: dict[str, dict[str, str]] = {}
    for ln in (REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    da = [by_pid[x["pair_id"]]["A"] for x in m1_items]
    db1 = [by_pid[x["pair_id"]]["B"] for x in m1_items]
    ma_s = np.stack([x["ea"] for x in m1_items]).astype(np.float32)
    mb_s = np.stack([x["eb"] for x in m1_items]).astype(np.float32)
    ma_m = _encode_diffs_multihunk(enc, da, max_hunks=6).astype(np.float32)
    mb_m = _encode_diffs_multihunk(enc, db1, max_hunks=6).astype(np.float32)
    ma_t = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    mb_t = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    ma_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in da], dtype=np.float32)
    mb_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db1], dtype=np.float32)
    res_m1 = _route_code_suite(da, db1, ma_s, mb_s, ma_m, mb_m, ma_t, mb_t, ma_l, mb_l, m_v27c, m_v28b, device)

    code_macro_l1 = round((res_sealed["routed_plus_l1_acc"] + res_c2["routed_plus_l1_acc"] + res_m1["routed_plus_l1_acc"]) / 3.0, 4)
    all4_macro_l1 = round((code_macro_l1 * 3.0 + res_oss["plus_l1_acc_at_0.5"]) / 4.0, 4)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "route_policy": "has_dom_0 -> v29c_dom_calibrated (T=2.5475) | short_single -> v27c | multi_or_long -> v28b_mh6 | outer Ortho L1",
        "real_oss_ood_13apps_dom": res_oss,
        "sealed_11repos_no_dom": res_sealed,
        "m4c2_subtle_no_dom": res_c2,
        "m1_cf120_no_dom": res_m1,
        "code_3suite_macro_acc_plus_l1": code_macro_l1,
        "all_4suite_macro_acc_plus_l1": all4_macro_l1,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
