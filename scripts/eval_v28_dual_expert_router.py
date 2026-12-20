"""Verify Dual-Expert Router (`V2.7c` short-single / `V2.8b multihunk_6` multi-or-long + Ortho L1).

Evaluates the EXACT production routing logic (`classify_diff_route` + `V2.7c` + `V2.8b` + `L1`)
side-by-side against standalone `V2.7c` and `V2.8b` across:
  1) 11 Sealed External Repos (`250` real pairs, `199` multi-file, `191` long `>1600c`)
  2) `M4-C2` (`24` unseen short single-file subtle regressions)
  3) `M1 CF-120` (`120` locked counterfactual pairs)

Saves (additive):
  - `docs/v28/dual_expert_router_report.json`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import SUBTLE_PAIRS  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CodeJEPAV27,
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
OUT_JSON = REPO_ROOT / "docs" / "v28" / "dual_expert_router_report.json"


def _eval_suite(
    name: str,
    diffs_g: list[str],
    diffs_b: list[str],
    m_v27c: CodeJEPAV27,
    m_v28b: CodeJEPAV27,
    enc: FrozenCodeEncoder,
    device: torch.device,
    *,
    pre_emb_g: np.ndarray | None = None,
    pre_emb_b: np.ndarray | None = None,
    pre_tp_g: np.ndarray | None = None,
    pre_tp_b: np.ndarray | None = None,
) -> dict[str, Any]:
    eg_1600 = pre_emb_g if pre_emb_g is not None else enc.encode_texts([d[:1600] for d in diffs_g], batch_size=64).astype(np.float32)
    eb_1600 = pre_emb_b if pre_emb_b is not None else enc.encode_texts([d[:1600] for d in diffs_b], batch_size=64).astype(np.float32)
    eg_mh = _encode_diffs_multihunk(enc, diffs_g, max_hunks=6, batch_size=64) if pre_emb_g is None else pre_emb_g
    eb_mh = _encode_diffs_multihunk(enc, diffs_b, max_hunks=6, batch_size=64) if pre_emb_b is None else pre_emb_b
    tg = pre_tp_g if pre_tp_g is not None else np.stack([extract_zero_truncation_diff_topology(d) for d in diffs_g]).astype(np.float32)
    tb = pre_tp_b if pre_tp_b is not None else np.stack([extract_zero_truncation_diff_topology(d) for d in diffs_b]).astype(np.float32)
    lg = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in diffs_g], dtype=np.float32)
    lb = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in diffs_b], dtype=np.float32)

    s_27_g = _score_code(m_v27c, eg_1600, tg, device)
    s_27_b = _score_code(m_v27c, eb_1600, tb, device)
    s_28_g = _score_code(m_v28b, eg_mh, tg, device)
    s_28_b = _score_code(m_v28b, eb_mh, tb, device)

    rt_g = np.asarray([classify_diff_route(d)["route"] == "v28b_multihunk_6" for d in diffs_g], dtype=bool)
    rt_b = np.asarray([classify_diff_route(d)["route"] == "v28b_multihunk_6" for d in diffs_b], dtype=bool)
    n_routed_v28 = int(rt_g.sum() + rt_b.sum())

    routed_g = np.where(rt_g, s_28_g, s_27_g)
    routed_b = np.where(rt_b, s_28_b, s_27_b)
    routed_l1_g = _combine_l1(routed_g, lg)
    routed_l1_b = _combine_l1(routed_b, lb)

    res = {
        "suite": name,
        "n_pairs": len(diffs_g),
        "routed_to_v28b_items": n_routed_v28,
        "routed_to_v27c_items": len(diffs_g) * 2 - n_routed_v28,
        "v27c_only": {"acc": _pair_acc(s_27_g, s_27_b), "auc": _pair_auc(s_27_g, s_27_b)},
        "v28b_only": {"acc": _pair_acc(s_28_g, s_28_b), "auc": _pair_auc(s_28_g, s_28_b)},
        "routed_neural": {"acc": _pair_acc(routed_g, routed_b), "auc": _pair_auc(routed_g, routed_b)},
        "routed_plus_l1": {"acc": _pair_acc(routed_l1_g, routed_l1_b), "auc": _pair_auc(routed_l1_g, routed_l1_b)},
    }
    print(
        f"  [{name:18s}] v28b_rt={n_routed_v28:3d}/{len(diffs_g)*2:3d} "
        f"| v27c={res['v27c_only']['acc']:.4f}({res['v27c_only']['auc']:.4f}) "
        f"| v28b={res['v28b_only']['acc']:.4f}({res['v28b_only']['auc']:.4f}) "
        f"| routed={res['routed_neural']['acc']:.4f}({res['routed_neural']['auc']:.4f}) "
        f"| routed+L1={res['routed_plus_l1']['acc']:.4f}({res['routed_plus_l1']['auc']:.4f})",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_v27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_v27c = m_v27c.to(device).eval()
    m_v28b, _ = CodeJEPAV27.load_checkpoint(V28B_CKPT, map_location=device)
    m_v28b = m_v28b.to(device).eval()
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    print("[Dual-Expert Router] Evaluating exact production routing across 3 benchmarks ...", flush=True)
    sealed_pairs = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))
    r_sealed = _eval_suite(
        "sealed_11repos",
        [p["forward"] for p in sealed_pairs],
        [p["reverse_bug"] for p in sealed_pairs],
        m_v27c, m_v28b, enc, device,
    )

    dg = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    r_c2 = _eval_suite("m4c2_subtle_24", dg, db, m_v27c, m_v28b, enc, device)

    m1_items = _load_m1_pairs_cached(enc)
    by_pid: dict[str, dict[str, str]] = {}
    for ln in (REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    r_m1 = _eval_suite(
        "m1_cf120",
        [by_pid[x["pair_id"]]["A"] for x in m1_items],
        [by_pid[x["pair_id"]]["B"] for x in m1_items],
        m_v27c, m_v28b, enc, device,
        pre_emb_g=np.stack([x["ea"] for x in m1_items]).astype(np.float32),
        pre_emb_b=np.stack([x["eb"] for x in m1_items]).astype(np.float32),
        pre_tp_g=np.stack([x["ta"] for x in m1_items]).astype(np.float32),
        pre_tp_b=np.stack([x["tb"] for x in m1_items]).astype(np.float32),
    )

    del enc
    macro_acc_27 = round(float(np.mean([r_sealed["v27c_only"]["acc"], r_c2["v27c_only"]["acc"], r_m1["v27c_only"]["acc"]])), 4)
    macro_acc_28 = round(float(np.mean([r_sealed["v28b_only"]["acc"], r_c2["v28b_only"]["acc"], r_m1["v28b_only"]["acc"]])), 4)
    macro_acc_rt = round(float(np.mean([r_sealed["routed_neural"]["acc"], r_c2["routed_neural"]["acc"], r_m1["routed_neural"]["acc"]])), 4)
    macro_acc_rtl1 = round(float(np.mean([r_sealed["routed_plus_l1"]["acc"], r_c2["routed_plus_l1"]["acc"], r_m1["routed_plus_l1"]["acc"]])), 4)
    macro_auc_rtl1 = round(float(np.mean([r_sealed["routed_plus_l1"]["auc"], r_c2["routed_plus_l1"]["auc"], r_m1["routed_plus_l1"]["auc"]])), 4)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "routing_rule": "n_files > 1 OR len(diff) > 1600 -> v2.8b_multihunk_6; else -> v2.7c_short_single; always + orthogonal L1 gate",
        "macro_3suite_summary": {
            "v27c_only_macro_acc": macro_acc_27,
            "v28b_only_macro_acc": macro_acc_28,
            "routed_neural_macro_acc": macro_acc_rt,
            "routed_plus_l1_macro_acc": macro_acc_rtl1,
            "routed_plus_l1_macro_auc": macro_auc_rtl1,
        },
        "suites": [r_sealed, r_c2, r_m1],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DUAL-EXPERT ROUTER SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
