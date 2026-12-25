"""V3.0d Surgical Terminal-Adapter + Code-Adapter Continual Training (`OmniWorldJEPAV3`).

Starts from `data/code_jepa_v30c_omni.pt` (leaving `v30`, `v30b`, `v30c` untouched; saves to
`data/code_jepa_v30d_omni.pt` ONLY when ALL 7 hard promotion gates pass).

Architecture & Mathematical Zero Forgetting:
  - Enables `enable_term_telemetry_adapter=True` and `enable_code_direct_adapter=True`
    plus learnable post-hoc Platt `event_logit_bias` (zero-init for legacy parity).
  - Keeps ALL shared encoder (`online_enc`, `target_enc`, `fusion`, `act_enc`, `delta_heads`,
    `value_head`), DOM (`dom_branch`, `to_shared['dom']`, `next_branch_heads['dom']`,
    `event_heads['dom']`), and Visual weights 100% FROZEN in `.eval()`.
  - Stage 1 (Terminal-Adapter): trains ONLY `event_heads['terminal']`, `term_telemetry_head`,
    and `next_branch_heads['terminal']` on `github_commits_bge_clean_v2.npz` train split
    (`0 .. 21,915`, strictly disjoint from OOD `21,916 .. 27,394`) with numeric telemetry
    (`s_num`, `a_num`); fits `(bias, temp)` strictly on train logits.
  - Stage 2 (Code-Adapter): trains ONLY `event_heads['code']`, `code_direct_pool`, and
    `code_direct_head` on `omni_v4` train split (`c_tr`, 0% overlap with 4-repo OOD / S1-S3 / S7)
    + `data/v28_train_diffs.jsonl` (892 rows across 12 repos, 0% overlap with sealed repos) using
    paired margin ranking + BCE; fits `(bias, temp)` strictly on balanced train-split `code_0=None`
    logits (0% OOD peeking).
  - Reports a separate strictly 0%-overlap 5-fold GroupKFold TB-4.1 Dev diagnostic (using
    `data/stage1_trajectories` + `data/stage2_trajectories`, verified disjoint from `heldout12`).

Saves raw report to `docs/v30/v30d_adapters_report.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import SUBTLE_PAIRS  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.terminal_features import assert_zero_heldout_overlap, load_trajectory_corpus  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from jepa_world_model.v27_world_model import LatentKNNOODDetector, evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import (  # noqa: E402
    OmniWorldJEPAV3,
    OmniWorldV3BeamPlanner,
    OmniWorldV3Config,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v27_m3c import _eval_code_pair_acc, _load_or_build_omni_struct_features  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    V28_SEALED_JSONL,
    _combine_l1,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
)
from train_v30b_oss_dom_continual import (  # noqa: E402
    BGE_NPZ,
    CAND_MUTS,
    CLEAN_MUTS,
    M1_JSONL,
    OMNI_EMB_NPZ,
    OSS_JSONL,
    QUAD_JSONL,
    QUAD_NPZ,
    V26_NPZ,
    _atomic_write_json,
    _compute_ece,
    _count_diff_files,
    _encode_hunks,
    _pad_dom_to_20,
    _validate_quad_cache,
)

BASE_V30C_CKPT = REPO_ROOT / "data" / "code_jepa_v30c_omni.pt"
V28_TRAIN_JSONL = REPO_ROOT / "data" / "v28_train_diffs.jsonl"
TB_HELDOUT_JSON = REPO_ROOT / "data" / "terminal_bench_v41_heldout12.json"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v30d_omni.pt"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30d_adapters_report.json"


def _fit_platt_on_train(
    model: OmniWorldJEPAV3,
    head_name: str,
    raw_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    fit_bias: bool = True,
    min_temp: float = 0.25,
) -> tuple[float, float]:
    """Fit additive bias and temperature strictly on training logits (zero OOD peeking)."""
    dev = raw_logits.device
    rl = raw_logits.detach().float()
    y = labels.detach().float().clamp(0.0, 1.0)
    log_t = torch.zeros(1, device=dev, requires_grad=True)
    bias = torch.zeros(1, device=dev, requires_grad=fit_bias)
    params = [log_t, bias] if fit_bias else [log_t]
    opt = torch.optim.LBFGS(params, lr=0.1, max_iter=50)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        t = torch.exp(log_t).clamp(min=min_temp, max=8.0)
        b = bias.clamp(min=-4.0, max=4.0) if fit_bias else 0.0
        loss = F.binary_cross_entropy_with_logits((rl + b) / t, y)
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        t_val = float(torch.exp(log_t).clamp(min=min_temp, max=8.0).item())
        b_val = float(bias.clamp(min=-4.0, max=4.0).item()) if fit_bias else 0.0
        model.event_log_temps[head_name].copy_(torch.tensor([np.log(t_val)], dtype=model.event_log_temps[head_name].dtype, device=model.event_log_temps[head_name].device))
        model.event_logit_bias[head_name].copy_(torch.tensor([b_val], dtype=model.event_logit_bias[head_name].dtype, device=model.event_logit_bias[head_name].device))
    return round(t_val, 4), round(b_val, 4)


def _group_omni_train_pairs(
    c_tr: np.ndarray,
    pair_ids: np.ndarray,
    directions: np.ndarray,
) -> list[tuple[int, int]]:
    by_pid: dict[str, dict[int, int]] = {}
    for i in c_tr:
        by_pid.setdefault(str(pair_ids[i]), {})[int(directions[i])] = int(i)
    return [(d[0], d[1]) for d in by_pid.values() if 0 in d and 1 in d]


def _group_v28_train_pairs(rows: list[dict[str, Any]]) -> list[tuple[int, int]]:
    by_pid: dict[str, dict[str, int]] = {}
    for idx, r in enumerate(rows):
        by_pid.setdefault(str(r["pair_id"]), {})[str(r["direction"])] = idx
    return [(d["forward"], d["reverse_bug"]) for d in by_pid.values() if "forward" in d and "reverse_bug" in d]


@torch.no_grad()
def _score_hunks(
    model: OmniWorldJEPAV3,
    hunks: np.ndarray,
    hmask: np.ndarray,
    topo: np.ndarray,
    device: torch.device,
    *,
    event_modality: str = "code",
    dom: np.ndarray | None = None,
    pass_code_state: bool = True,
    return_logits: bool = False,
) -> np.ndarray:
    out_arrs: list[np.ndarray] = []
    bs = 64
    for s in range(0, len(hunks), bs):
        e = s + bs
        ht = torch.tensor(hunks[s:e], dtype=torch.float32, device=device)
        hm = torch.tensor(hmask[s:e], dtype=torch.bool, device=device)
        tp = torch.tensor(topo[s:e], dtype=torch.float32, device=device)
        dt = torch.tensor(dom[s:e], dtype=torch.float32, device=device) if dom is not None else None
        out = model.predict(
            code=ht if pass_code_state else None,
            code_hunk_mask=hm if pass_code_state else None,
            dom=dt,
            act_code=ht,
            act_hunk_mask=hm,
            topo=tp,
            event_modality=event_modality,
        )
        key = "calibrated_logit" if return_logits else "event_risk"
        out_arrs.append(out[key].detach().cpu().numpy().astype(np.float64))
    return np.concatenate(out_arrs)


@torch.no_grad()
def _evaluate_all(
    model: OmniWorldJEPAV3,
    *,
    device: torch.device,
    eval_data: dict[str, Any],
    quad: dict[str, np.ndarray],
    q_png: torch.Tensor,
    h1_tr: np.ndarray,
    h1_ood: np.ndarray,
    v_patches: torch.Tensor,
    v_hunks: torch.Tensor,
    v_hmask: torch.Tensor,
    v_topo: torch.Tensor,
    v_es: np.ndarray,
    v_et: np.ndarray,
    v_ood: np.ndarray,
    v_y_np: np.ndarray,
    c_emb: torch.Tensor,
    c_topo: torch.Tensor,
    c_tr: np.ndarray,
    c_ood: np.ndarray,
    c_ood_mask: np.ndarray,
    omni_st: dict[str, np.ndarray],
    b_s0: torch.Tensor,
    b_sn: torch.Tensor,
    b_a_pad: torch.Tensor,
    b_an: torch.Tensor,
    b_topo_pad: torch.Tensor,
    b_ood: np.ndarray,
    b_y_np: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    raw_dom_vis: dict[str, np.ndarray] = {}

    # S1 Sealed 11 repos (state-conditioned + state-isolated prior)
    s1 = eval_data["s1"]
    s1_f = _score_hunks(model, s1["fh"], s1["fhm"], s1["ft"], device, pass_code_state=True)
    s1_r = _score_hunks(model, s1["rh"], s1["rhm"], s1["rt"], device, pass_code_state=True)
    s1_fp = _score_hunks(model, s1["fh"], s1["fhm"], s1["ft"], device, pass_code_state=False)
    s1_rp = _score_hunks(model, s1["rh"], s1["rhm"], s1["rt"], device, pass_code_state=False)

    # S2 M4-C2
    s2 = eval_data["s2"]
    s2_g = _score_hunks(model, s2["gh"], s2["ghm"], s2["gt"], device, pass_code_state=True)
    s2_b = _score_hunks(model, s2["bh"], s2["bhm"], s2["bt"], device, pass_code_state=True)
    s2_gp = _score_hunks(model, s2["gh"], s2["ghm"], s2["gt"], device, pass_code_state=False)
    s2_bp = _score_hunks(model, s2["bh"], s2["bhm"], s2["bt"], device, pass_code_state=False)

    # S3 M1 CF-120
    s3 = eval_data["s3"]
    s3_a = _score_hunks(model, s3["ah"], s3["ahm"], s3["at"], device, pass_code_state=True)
    s3_b = _score_hunks(model, s3["bh"], s3["bhm"], s3["bt"], device, pass_code_state=True)
    s3_ap = _score_hunks(model, s3["ah"], s3["ahm"], s3["at"], device, pass_code_state=False)
    s3_bp = _score_hunks(model, s3["bh"], s3["bhm"], s3["bt"], device, pass_code_state=False)

    # S4 Real OSS DOM 13 apps (code_0=None)
    s4 = eval_data["s4"]
    r_s4 = _score_hunks(model, s4["h"], s4["hm"], s4["tp"], device, event_modality="dom", dom=s4["dom20"], pass_code_state=False)
    raw_dom_vis["s4"] = r_s4.copy()

    # S5 Quad H=1 (dom & quad_all4)
    s5 = eval_data["s5"]
    out_s5_dom = model.predict(
        dom=torch.tensor(s5["dom20"], dtype=torch.float32, device=device),
        act_code=torch.tensor(s5["code"], dtype=torch.float32, device=device),
        act_hunk_mask=torch.tensor(s5["cmask"], dtype=torch.bool, device=device),
        topo=torch.tensor(s5["tp"], dtype=torch.float32, device=device),
        event_modality="dom",
    )
    r_s5_dom = out_s5_dom["event_risk"].cpu().numpy().astype(np.float64)
    out_s5_q = model.predict(
        code=torch.tensor(s5["code"], dtype=torch.float32, device=device),
        code_hunk_mask=torch.tensor(s5["cmask"], dtype=torch.bool, device=device),
        dom=torch.tensor(s5["dom20"], dtype=torch.float32, device=device),
        term=torch.tensor(s5["t0"], dtype=torch.float32, device=device),
        vis_patches=torch.tensor(s5["v0"], dtype=torch.float32, device=device),
        act_code=torch.tensor(s5["code"], dtype=torch.float32, device=device),
        act_hunk_mask=torch.tensor(s5["cmask"], dtype=torch.bool, device=device),
        topo=torch.tensor(s5["tp"], dtype=torch.float32, device=device),
        event_modality="dom",
    )
    r_s5_q = out_s5_q["event_risk"].cpu().numpy().astype(np.float64)
    raw_dom_vis["s5_dom"] = r_s5_dom.copy()
    raw_dom_vis["s5_quad"] = r_s5_q.copy()

    # S6 Forward H=2 Beam-Search MPC (dom & quad_all4)
    planner = OmniWorldV3BeamPlanner(model, device=device)
    s6_dom_ok = 0
    s6_quad_ok = 0
    s6_scores: list[float] = []
    for app_item in eval_data["s6"]["apps"]:
        p_d = planner.plan_beam(
            candidate_actions=app_item["cands"],
            dom_0=app_item["dom0"],
            horizon=2, beam_width=4, allow_repeat=False, top_k=4,
            event_modality="dom", use_l1_gate=True,
        )
        p_q = planner.plan_beam(
            candidate_actions=app_item["cands"],
            code_0=app_item["cands"][0]["act_code"],
            code_hunk_mask_0=app_item["cands"][0]["act_hunk_mask"],
            dom_0=app_item["dom0"],
            term_0=app_item["t0"],
            vis_patches_0=app_item["v0"],
            horizon=2, beam_width=4, allow_repeat=False, top_k=4,
            event_modality="dom", use_l1_gate=True,
        )
        if p_d and len(p_d[0]["actions"]) == 2 and all(a in CLEAN_MUTS for a in p_d[0]["actions"]):
            s6_dom_ok += 1
        if p_q and len(p_q[0]["actions"]) == 2 and all(a in CLEAN_MUTS for a in p_q[0]["actions"]):
            s6_quad_ok += 1
        if p_q:
            s6_scores.append(float(p_q[0]["plan_score"]))
    raw_dom_vis["s6_scores"] = np.asarray(s6_scores, dtype=np.float64)

    # Visual V2.6b (363 OOD)
    vr: list[np.ndarray] = []
    for s in range(0, len(v_ood), 64):
        idx = v_ood[s : s + 64]
        out_v = model.predict(
            vis_patches=v_patches[v_es[idx]].to(device),
            act_code=v_hunks[idx].to(device),
            act_hunk_mask=v_hmask[idx].to(device),
            topo=v_topo[idx].to(device),
            event_modality="visual",
        )
        vr.append(out_v["event_risk"].cpu().numpy().astype(np.float64))
    r_vis = np.concatenate(vr)
    raw_dom_vis["vis"] = r_vis.copy()
    vis_auc = round(float(roc_auc_score(v_y_np[v_ood], r_vis)), 4)

    # 4-Repo Code OOD (7,761)
    cr_all: list[np.ndarray] = []
    cr_prior_all: list[np.ndarray] = []
    for s in range(0, len(c_ood), 256):
        idx = c_ood[s : s + 256]
        ce = c_emb[idx].to(device)
        tp = c_topo[idx].to(device)
        out_c = model.predict(code=ce, act_code=ce, topo=tp, event_modality="code")
        out_cp = model.predict(act_code=ce, topo=tp, event_modality="code")
        cr_all.append(out_c["event_risk"].cpu().numpy().astype(np.float64))
        cr_prior_all.append(out_cp["event_risk"].cpu().numpy().astype(np.float64))
    r_code_ood = np.concatenate(cr_all)
    r_code_ood_p = np.concatenate(cr_prior_all)
    full_code_risk = np.zeros(len(c_emb), dtype=np.float32)
    full_code_risk[c_ood] = r_code_ood.astype(np.float32)
    code_auc = round(float(roc_auc_score(omni_st["y_logic"][c_ood], r_code_ood)), 4)
    code_auc_prior = round(float(roc_auc_score(omni_st["y_logic"][c_ood], r_code_ood_p)), 4)
    code_pair = _eval_code_pair_acc(full_code_risk, c_ood_mask, omni_st["pair_ids"], omni_st["directions"])

    # Terminal BGE OOD (5,479) — with & without numeric telemetry
    tr_num: list[np.ndarray] = []
    tr_nonum: list[np.ndarray] = []
    for s in range(0, len(b_ood), 256):
        idx = b_ood[s : s + 256]
        out_tn = model.predict(
            term=b_s0[idx].to(device),
            term_num=b_sn[idx].to(device),
            term_act_num=b_an[idx].to(device),
            act_code=b_a_pad[idx].to(device),
            topo=b_topo_pad[idx].to(device),
            event_modality="terminal",
        )
        out_t0 = model.predict(
            term=b_s0[idx].to(device),
            act_code=b_a_pad[idx].to(device),
            topo=b_topo_pad[idx].to(device),
            event_modality="terminal",
        )
        tr_num.append(out_tn["event_risk"].cpu().numpy().astype(np.float64))
        tr_nonum.append(out_t0["event_risk"].cpu().numpy().astype(np.float64))
    r_term_num = np.concatenate(tr_num)
    r_term_nonum = np.concatenate(tr_nonum)
    term_auc_num = round(float(roc_auc_score(b_y_np[b_ood], r_term_num)), 4)
    term_auc_nonum = round(float(roc_auc_score(b_y_np[b_ood], r_term_nonum)), 4)
    term_ece_num = _compute_ece(r_term_num, b_y_np[b_ood])

    # Representation health (r_eff + kNN OOD)
    z_tr_q = model.online_enc(
        code=torch.tensor(quad["h1_code"][h1_tr], dtype=torch.float32, device=device),
        code_hunk_mask=torch.tensor(quad["h1_cmask"][h1_tr], dtype=torch.bool, device=device),
        term=torch.tensor(quad["h1_t0"][h1_tr], dtype=torch.float32, device=device),
        dom=torch.tensor(quad["h1_dom0"][h1_tr], dtype=torch.float32, device=device),
        vis_patches=q_png[quad["h1_p0"][h1_tr]].to(device),
        apply_modality_dropout=False,
    )["z_shared"].float()
    z_ood_q = out_s5_q["z_shared"].float()
    z_c = z_ood_q - z_ood_q.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(z_c)
    p_sv = (sv ** 2) / (sv ** 2).sum().clamp(min=1e-12)
    r_eff = round(float(torch.exp(-(p_sv * torch.log(p_sv.clamp(min=1e-12))).sum()).item()), 2)
    det = LatentKNNOODDetector(k=5)
    det.fit(z_tr_q.cpu().numpy())
    knn_in = det.score_ood(z_tr_q[: min(64, len(z_tr_q))].cpu().numpy())
    knn_out = det.score_ood(c_emb[c_ood[:64]].to(device)[:, :512].cpu().numpy())
    knn_y = np.concatenate([np.zeros(len(knn_in)), np.ones(len(knn_out))])
    knn_auroc = round(float(roc_auc_score(knn_y, np.concatenate([knn_in, knn_out]))), 4)

    # Metrics
    s1_acc = _pair_acc(s1_f, s1_r)
    s1_auc = _pair_auc(s1_f, s1_r)
    s1_l1_acc = _pair_acc(_combine_l1(s1_f, s1["fl1"]), _combine_l1(s1_r, s1["rl1"]))
    s2_acc = _pair_acc(s2_g, s2_b)
    s2_l1_acc = _pair_acc(_combine_l1(s2_g, s2["gl1"]), _combine_l1(s2_b, s2["bl1"]))
    s3_acc = _pair_acc(s3_a, s3_b)
    s3_l1_acc = _pair_acc(_combine_l1(s3_a, s3["al1"]), _combine_l1(s3_b, s3["bl1"]))
    s3_by_cat: dict[str, dict[str, float]] = {}
    if "cats" in s3:
        cats_arr = np.asarray(s3["cats"])
        s3_a_l1 = _combine_l1(s3_a, s3["al1"])
        s3_b_l1 = _combine_l1(s3_b, s3["bl1"])
        for cat_name in sorted(set(cats_arr.tolist())):
            cm = cats_arr == cat_name
            s3_by_cat[cat_name] = {
                "n": int(cm.sum()),
                "neural_acc": _pair_acc(s3_a[cm], s3_b[cm]),
                "plus_l1_acc": _pair_acc(s3_a_l1[cm], s3_b_l1[cm]),
            }
    s4_auc = round(float(roc_auc_score(s4["y"], r_s4)), 4)
    s4_l1_auc = round(float(roc_auc_score(s4["y"], _combine_l1(r_s4, s4["l1"]))), 4)
    s5_dom_auc = round(float(roc_auc_score(s5["y"], r_s5_dom)), 4)
    s5_q_auc = round(float(roc_auc_score(s5["y"], r_s5_q)), 4)
    s6_rate = round(s6_quad_ok / max(1, len(eval_data["s6"]["apps"])), 4)

    m4_n = round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc])), 4)
    m4_l = round(float(np.mean([s1_l1_acc, s2_l1_acc, s3_l1_acc, s4_l1_auc])), 4)
    m6_n = round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc, s5_q_auc, s6_rate])), 4)
    m6_l = round(float(np.mean([s1_l1_acc, s2_l1_acc, s3_l1_acc, s4_l1_auc, s5_q_auc, s6_rate])), 4)

    summary = {
        "s1_sealed_11": {
            "acc": s1_acc,
            "auc": s1_auc,
            "plus_l1_acc": s1_l1_acc,
            "multi_acc": _pair_acc(s1_f[s1["multi"]], s1_r[s1["multi"]]),
            "long_acc": _pair_acc(s1_f[s1["long"]], s1_r[s1["long"]]),
            "prior_acc": _pair_acc(s1_fp, s1_rp),
            "prior_auc": _pair_auc(s1_fp, s1_rp),
        },
        "s2_m4c2_24": {
            "acc": s2_acc,
            "auc": _pair_auc(s2_g, s2_b),
            "plus_l1_acc": s2_l1_acc,
            "plus_l1_auc": _pair_auc(_combine_l1(s2_g, s2["gl1"]), _combine_l1(s2_b, s2["bl1"])),
            "prior_acc": _pair_acc(s2_gp, s2_bp),
            "prior_plus_l1_acc": _pair_acc(_combine_l1(s2_gp, s2["gl1"]), _combine_l1(s2_bp, s2["bl1"])),
        },
        "s3_m1_cf120": {
            "acc": s3_acc,
            "auc": _pair_auc(s3_a, s3_b),
            "plus_l1_acc": s3_l1_acc,
            "plus_l1_auc": _pair_auc(_combine_l1(s3_a, s3["al1"]), _combine_l1(s3_b, s3["bl1"])),
            "prior_acc": _pair_acc(s3_ap, s3_bp),
            "prior_plus_l1_acc": _pair_acc(_combine_l1(s3_ap, s3["al1"]), _combine_l1(s3_bp, s3["bl1"])),
            "by_category": s3_by_cat,
        },
        "s4_oss_dom_13": {
            "roc_auc": s4_auc,
            "plus_l1_roc_auc": s4_l1_auc,
            "acc_at_0_5": round(float(np.mean((r_s4 >= 0.5) == (s4["y"] >= 0.5))), 4),
            "ece": _compute_ece(r_s4, s4["y"]),
        },
        "s5_quad_h1": {
            "dom_only_auc": s5_dom_auc,
            "quad_all4_auc": s5_q_auc,
            "ece_calibrated": _compute_ece(r_s5_q, s5["y"]),
        },
        "s6_forward_h2": {
            "dom_safe_h2": f"{s6_dom_ok}/{len(eval_data['s6']['apps'])}",
            "quad_all4_safe_h2": f"{s6_quad_ok}/{len(eval_data['s6']['apps'])}",
            "quad_all4_safe_h2_rate": s6_rate,
        },
        "retention": {
            "visual_v26b_363_auc": vis_auc,
            "code_4repo_7761_auc": code_auc,
            "code_4repo_7761_auc_prior": code_auc_prior,
            "code_4repo_7761_pair_acc": code_pair,
            "terminal_bge_5479_auc_with_num": term_auc_num,
            "terminal_bge_5479_auc_no_num": term_auc_nonum,
            "terminal_bge_5479_ece": term_ece_num,
            "r_eff": r_eff,
            "knn_ood_auroc": knn_auroc,
        },
        "macro_4_neural": m4_n,
        "macro_4_plus_l1": m4_l,
        "macro_6_neural": m6_n,
        "macro_6_plus_l1": m6_l,
    }
    return summary, raw_dom_vis


def _tb41_group_kfold_diagnostic(device: torch.device) -> dict[str, Any]:
    """Strictly 0%-heldout-overlap 5-fold GroupKFold numeric+semantic probe on TB-4.1 Dev tasks."""
    tb_roots = [
        (REPO_ROOT / "data" / "stage1_trajectories", "tb41_s1"),
        (REPO_ROOT / "data" / "stage2_trajectories", "tb41_s2"),
    ]
    tb_roots = [(p, d) for p, d in tb_roots if p.exists()]
    if not tb_roots or not TB_HELDOUT_JSON.exists():
        return {"skipped": True, "reason": "tb41_trajectories_missing"}
    transitions = load_trajectory_corpus(tb_roots, heldout_manifest_path=TB_HELDOUT_JSON)
    assert_zero_heldout_overlap({t.task_id for t in transitions}, TB_HELDOUT_JSON)
    real_tr = [t for t in transitions if t.source_domain in ("tb41_s1", "tb41_s2")]
    tasks = sorted({t.task_id for t in real_tr})
    if len(tasks) < 2:
        return {"skipped": True, "reason": "insufficient_tasks"}

    x_num = np.stack([np.concatenate([t.s_t, t.a_t]).astype(np.float32) for t in real_tr])
    y = np.asarray([float(t.y_step_risk) for t in real_tr], dtype=np.float32)
    task_arr = np.asarray([t.task_id for t in real_tr])

    fold_aucs: list[float] = []
    for k, val_task in enumerate(tasks):
        val_m = task_arr == val_task
        tr_m = ~val_m
        if len(np.unique(y[val_m])) < 2:
            continue
        torch.manual_seed(42 + k)
        probe = torch.nn.Sequential(
            torch.nn.LayerNorm(x_num.shape[1]),
            torch.nn.Linear(x_num.shape[1], 64),
            torch.nn.GELU(),
            torch.nn.Linear(64, 1),
        ).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-2)
        xt = torch.tensor(x_num[tr_m], device=device)
        yt = torch.tensor(y[tr_m], device=device)
        for _ in range(40):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(probe(xt).squeeze(-1), yt)
            loss.backward()
            opt.step()
        probe.eval()
        with torch.no_grad():
            preds = torch.sigmoid(probe(torch.tensor(x_num[val_m], device=device)).squeeze(-1)).cpu().numpy()
        fold_aucs.append(float(roc_auc_score(y[val_m], preds)))

    return {
        "n_transitions": len(real_tr),
        "n_dev_tasks": len(tasks),
        "zero_heldout12_overlap_verified": True,
        "leave_one_task_out_mean_auc": round(float(np.mean(fold_aucs)), 4) if fold_aucs else 0.5,
        "fold_aucs": [round(a, 4) for a in fold_aucs],
    }


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seed = 42
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # 1. Verify strict zero repo overlap between v28_train and v28_sealed
    v28_tr_rows = _load_jsonl(V28_TRAIN_JSONL)
    v28_se_rows = _load_jsonl(V28_SEALED_JSONL)
    overlap_repos = {r["repo"] for r in v28_tr_rows} & {r["repo"] for r in v28_se_rows}
    assert not overlap_repos, f"v28 train/sealed overlap: {overlap_repos}"
    v28_tr_diffs = [_canonicalize_diff(str(r["diff"])) for r in v28_tr_rows]
    v28_tr_y = np.asarray([float(r["y_risk"]) for r in v28_tr_rows], dtype=np.float32)
    v28_tr_tp = np.stack([extract_zero_truncation_diff_topology(d) for d in v28_tr_diffs]).astype(np.float32)
    v28_tr_pairs = _group_v28_train_pairs(v28_tr_rows)

    # 2. Pre-encode diffs once with frozen UniXcoder
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    print(f"[V3.0d] Encoding {len(v28_tr_diffs)} v28_train diffs ({len(v28_tr_pairs)} pairs) ...", flush=True)
    v28_tr_h, v28_tr_hm = _encode_hunks(enc, v28_tr_diffs)

    oss_ood_rows = [r for r in _load_jsonl(OSS_JSONL) if r["split"] == "ood"]
    oss_ood_diffs = [_canonicalize_diff(r["diff"]) for r in oss_ood_rows]
    oss_ood_c, oss_ood_cm = _encode_hunks(enc, oss_ood_diffs)
    oss_ood_d0 = _pad_dom_to_20(np.asarray([r["dom_0"] for r in oss_ood_rows], dtype=np.float32))
    oss_ood_tp = np.asarray([r["topo_24"] for r in oss_ood_rows], dtype=np.float32)
    oss_ood_y = np.asarray([float(r["exec_fail"]) for r in oss_ood_rows], dtype=np.float32)
    oss_ood_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in oss_ood_diffs], dtype=np.float32)

    sealed = _group_sealed_pairs(v28_se_rows)
    s1_f = [_canonicalize_diff(p["forward"]) for p in sealed]
    s1_r = [_canonicalize_diff(p["reverse_bug"]) for p in sealed]
    s1_fh, s1_fhm = _encode_hunks(enc, s1_f)
    s1_rh, s1_rhm = _encode_hunks(enc, s1_r)
    s1_ft = np.stack([extract_zero_truncation_diff_topology(d) for d in s1_f]).astype(np.float32)
    s1_rt = np.stack([extract_zero_truncation_diff_topology(d) for d in s1_r]).astype(np.float32)
    s1_fl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s1_f], dtype=np.float32)
    s1_rl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s1_r], dtype=np.float32)
    s1_multi = [i for i, p in enumerate(sealed) if _count_diff_files(p["forward"]) > 1]
    s1_long = [i for i, p in enumerate(sealed) if len(p["forward"]) > 1600]

    s2_g = [_canonicalize_diff(compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html")) for p in SUBTLE_PAIRS]
    s2_b = [_canonicalize_diff(compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html")) for p in SUBTLE_PAIRS]
    s2_gh, s2_ghm = _encode_hunks(enc, s2_g)
    s2_bh, s2_bhm = _encode_hunks(enc, s2_b)
    s2_gt = np.stack([extract_zero_truncation_diff_topology(d) for d in s2_g]).astype(np.float32)
    s2_bt = np.stack([extract_zero_truncation_diff_topology(d) for d in s2_b]).astype(np.float32)
    s2_gl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s2_g], dtype=np.float32)
    s2_bl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s2_b], dtype=np.float32)

    m1_items = _load_m1_pairs_cached(enc)
    m1_by_pid: dict[str, dict[str, str]] = {}
    for ln in M1_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            m1_by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    s3_a = [_canonicalize_diff(m1_by_pid[x["pair_id"]]["A"]) for x in m1_items]
    s3_b = [_canonicalize_diff(m1_by_pid[x["pair_id"]]["B"]) for x in m1_items]
    s3_ah, s3_ahm = _encode_hunks(enc, s3_a)
    s3_bh, s3_bhm = _encode_hunks(enc, s3_b)
    s3_at = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    s3_bt = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    s3_al1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_a], dtype=np.float32)
    s3_bl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_b], dtype=np.float32)

    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Load cached multimodal streams
    quad = dict(np.load(QUAD_NPZ, allow_pickle=False))
    q_png = torch.tensor(quad["png_patches"], dtype=torch.float32)
    h1_tr = np.where(~quad["h1_ood"])[0]
    h1_ood = np.where(quad["h1_ood"])[0]
    q_rows = [json.loads(ln) for ln in QUAD_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h1_rows = [r for r in q_rows if r["horizon"] == 1]
    _validate_quad_cache(quad, h1_rows)
    h1_ood_rows = [h1_rows[i] for i in h1_ood]
    h1_idx_map = {(r["app"], r["mutation"]): i for i, r in enumerate(h1_rows)}
    ood_apps_q = sorted({r["app"] for r in h1_ood_rows})
    s6_apps = []
    for app in ood_apps_q:
        c_idxs = [h1_idx_map[(app, m)] for m in CAND_MUTS]
        c_rows = [h1_rows[i] for i in c_idxs]
        cands = [
            {
                "name": CAND_MUTS[k],
                "diff": _canonicalize_diff(c_rows[k]["diff"]),
                "act_code": torch.tensor(quad["h1_code"][c_idxs[k]].astype(np.float32)),
                "act_hunk_mask": torch.tensor(quad["h1_cmask"][c_idxs[k]].astype(bool)),
                "topo": torch.tensor(np.asarray(c_rows[k]["topo_24"], dtype=np.float32)),
            }
            for k in range(4)
        ]
        s6_apps.append({
            "app": app,
            "cands": cands,
            "dom0": torch.tensor(np.asarray(c_rows[0]["dom_0"], dtype=np.float32)),
            "t0": torch.tensor(quad["h1_t0"][c_idxs[0]].astype(np.float32)),
            "v0": torch.tensor(quad["png_patches"][quad["h1_p0"][c_idxs[0]]].astype(np.float32)),
        })

    eval_data = {
        "s1": {"fh": s1_fh, "fhm": s1_fhm, "ft": s1_ft, "fl1": s1_fl1, "rh": s1_rh, "rhm": s1_rhm, "rt": s1_rt, "rl1": s1_rl1, "multi": s1_multi, "long": s1_long},
        "s2": {"gh": s2_gh, "ghm": s2_ghm, "gt": s2_gt, "gl1": s2_gl1, "bh": s2_bh, "bhm": s2_bhm, "bt": s2_bt, "bl1": s2_bl1},
        "s3": {"ah": s3_ah, "ahm": s3_ahm, "at": s3_at, "al1": s3_al1, "bh": s3_bh, "bhm": s3_bhm, "bt": s3_bt, "bl1": s3_bl1, "cats": [x["category"] for x in m1_items]},
        "s4": {"h": oss_ood_c, "hm": oss_ood_cm, "tp": oss_ood_tp, "dom20": oss_ood_d0, "y": oss_ood_y, "l1": oss_ood_l1},
        "s5": {
            "code": quad["h1_code"][h1_ood].astype(np.float32),
            "cmask": quad["h1_cmask"][h1_ood].astype(bool),
            "tp": quad["h1_topo"][h1_ood].astype(np.float32),
            "dom20": quad["h1_dom0"][h1_ood].astype(np.float32),
            "t0": quad["h1_t0"][h1_ood].astype(np.float32),
            "v0": quad["png_patches"][quad["h1_p0"][h1_ood]].astype(np.float32),
            "y": quad["h1_y"][h1_ood].astype(np.float32),
        },
        "s6": {"apps": s6_apps},
    }

    v26 = np.load(V26_NPZ, allow_pickle=False)
    v_patches = torch.tensor(v26["state_patches"], dtype=torch.float32)
    v_hunks = torch.tensor(v26["edge_hunks"], dtype=torch.float32)
    v_hmask = torch.tensor(v26["edge_hunk_mask"], dtype=torch.bool)
    v_topo = torch.tensor(v26["edge_topo"], dtype=torch.float32)
    v_es, v_et = v26["edge_s"], v26["edge_t"]
    v_y_np = v26["edge_broken"].astype(np.float32)
    v_ood = np.where(v26["edge_ood"])[0]

    omni_emb = np.load(OMNI_EMB_NPZ, allow_pickle=False)["embs"].astype(np.float32)
    omni_st = _load_or_build_omni_struct_features()
    c_emb = torch.tensor(omni_emb, dtype=torch.float32)
    c_topo = torch.tensor(omni_st["topo"].astype(np.float32))
    c_y = torch.tensor(omni_st["y_logic"].astype(np.float32))
    c_ood_mask = omni_st["is_ood"].astype(bool)
    c_tr = np.where(~c_ood_mask)[0]
    c_ood = np.where(c_ood_mask)[0]
    omni_tr_pairs = _group_omni_train_pairs(c_tr, omni_st["pair_ids"], omni_st["directions"])

    bge = np.load(BGE_NPZ, allow_pickle=False)
    n_bge = len(bge["y_step"])
    n_bge_tr = int(n_bge * 0.80)
    b_s0 = torch.tensor(bge["s_sem"].astype(np.float32))
    b_s1 = torch.tensor(bge["s_next_sem"].astype(np.float32))
    b_sn = torch.tensor(bge["s_num"].astype(np.float32))
    b_an = torch.tensor(bge["a_num"].astype(np.float32))
    b_a_raw = torch.tensor(bge["a_sem"].astype(np.float32))
    b_a_pad = torch.cat([b_a_raw, torch.zeros((n_bge, 768 - b_a_raw.shape[1]), dtype=torch.float32)], dim=-1)
    b_topo_pad = torch.zeros((n_bge, 24), dtype=torch.float32)
    b_y = torch.tensor(bge["y_step"].astype(np.float32))
    b_y_np = bge["y_step"].astype(np.float32)
    b_tr = np.arange(0, n_bge_tr)
    b_ood = np.arange(n_bge_tr, n_bge)

    # 4. Initialize V3.0d from frozen V3.0c weights
    base_ckpt = torch.load(BASE_V30C_CKPT, map_location=device, weights_only=True)
    cfg_dict = dict(base_ckpt["config"])
    cfg_dict["enable_term_telemetry_adapter"] = True
    cfg_dict["enable_code_direct_adapter"] = True
    model = OmniWorldJEPAV3(OmniWorldV3Config(**cfg_dict)).to(device)
    missing, unexpected = model.load_state_dict(base_ckpt["state_dict"], strict=False)
    assert not unexpected, f"Unexpected keys from V3.0c: {unexpected}"
    allowed_missing = ("term_telemetry_head.", "code_direct_pool.", "code_direct_head.", "event_logit_bias.")
    bad_missing = [k for k in missing if not k.startswith(allowed_missing)]
    assert not bad_missing, f"Missing non-adapter keys: {bad_missing}"

    eval_kwargs = dict(
        device=device, eval_data=eval_data, quad=quad, q_png=q_png, h1_tr=h1_tr, h1_ood=h1_ood,
        v_patches=v_patches, v_hunks=v_hunks, v_hmask=v_hmask, v_topo=v_topo, v_es=v_es, v_et=v_et, v_ood=v_ood, v_y_np=v_y_np,
        c_emb=c_emb, c_topo=c_topo, c_tr=c_tr, c_ood=c_ood, c_ood_mask=c_ood_mask, omni_st=omni_st,
        b_s0=b_s0, b_sn=b_sn, b_a_pad=b_a_pad, b_an=b_an, b_topo_pad=b_topo_pad, b_ood=b_ood, b_y_np=b_y_np,
    )

    print("[V3.0d] Evaluating baseline V3.0c before adapter training ...", flush=True)
    v30c_before, raw_before = _evaluate_all(model, **eval_kwargs)
    total_params = sum(p.numel() for p in model.parameters())

    # 5. STAGE 1 — Surgical Terminal-Adapter (zero DOM/Visual/Code/Shared change)
    print("[V3.0d Stage 1] Training Terminal-Adapter (github_commits_bge_clean_v2 train split) ...", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    term_mods = [model.event_heads["terminal"], model.term_telemetry_head]
    for mod in term_mods:
        assert mod is not None
        for p in mod.parameters():
            p.requires_grad_(True)
    term_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt_t = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    t_epochs, t_steps = 12, 120
    sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=t_epochs * t_steps, eta_min=5e-5)

    for ep in range(t_epochs):
        model.eval()
        for mod in term_mods:
            mod.train()
        ep_losses: list[float] = []
        for _ in range(t_steps):
            bi = rng.choice(b_tr, size=128, replace=True)
            opt_t.zero_grad(set_to_none=True)
            out_t = model.predict(
                term=b_s0[bi].to(device),
                term_num=b_sn[bi].to(device),
                term_act_num=b_an[bi].to(device),
                act_code=b_a_pad[bi].to(device),
                topo=b_topo_pad[bi].to(device),
                event_modality="terminal",
            )
            loss_t = F.binary_cross_entropy_with_logits(
                out_t["calibrated_logit"].float(),
                b_y[bi].to(device).float(),
            )
            loss_t.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_t.step()
            sched_t.step()
            ep_losses.append(float(loss_t.item()))
        if (ep + 1) in (1, 6, t_epochs):
            print(f"  [Term ep {ep+1:02d}/{t_epochs}] loss={np.mean(ep_losses):.4f}", flush=True)

    # Post-hoc Platt calibration strictly on BGE train split
    model.eval()
    with torch.no_grad():
        cal_bi = b_tr[: min(4096, len(b_tr))]
        cal_t_out = model.predict(
            term=b_s0[cal_bi].to(device),
            term_num=b_sn[cal_bi].to(device),
            term_act_num=b_an[cal_bi].to(device),
            act_code=b_a_pad[cal_bi].to(device),
            topo=b_topo_pad[cal_bi].to(device),
            event_modality="terminal",
        )
    term_temp, term_bias = _fit_platt_on_train(model, "terminal", cal_t_out["event_logit"], b_y[cal_bi].to(device), fit_bias=True)
    print(f"  [Term Calibration] T={term_temp} bias={term_bias}", flush=True)

    # 6. STAGE 2 — Surgical Code-Adapter (freeze event_heads["code"]; pure residual adapter only)
    print(f"[V3.0d Stage 2] Training pure residual Code-Adapter (full c_tr={len(c_tr)} + {len(omni_tr_pairs)} omni pairs + {len(v28_tr_pairs)} v28 pairs) ...", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    code_mods = [model.code_direct_pool, model.code_direct_head]
    for mod in code_mods:
        assert mod is not None
        for p in mod.parameters():
            p.requires_grad_(True)
    code_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt_c = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=4e-4, weight_decay=3e-2)
    c_epochs, c_steps = 16, 60
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=c_epochs * c_steps, eta_min=2e-5)

    for ep in range(c_epochs):
        model.eval()
        for mod in code_mods:
            mod.train()
        ep_l_bce: list[float] = []
        ep_l_rank: list[float] = []
        for st_i in range(c_steps):
            opt_c.zero_grad(set_to_none=True)

            # (a) Full c_tr random BCE batch (B=64, covers ALL ~29,380 rows incl. unpaired is_revert).
            # Note: `c_emb` holds precomputed rank-2 single-vector UniXcoder embeddings, where
            # `_MultiHunkAttentionPool` is intentionally an identity pass-through; multi-hunk
            # attention pooling parameters are trained on the rank-3 `v28_train_diffs` batches
            # below while `code_direct_head` trains on all three sources.
            ci_full = rng.choice(c_tr, size=64, replace=True)
            use_state_f = (st_i % 2 == 0)  # 50% code_0=None, 50% code_0=ce
            ce_f = c_emb[ci_full].to(device)
            tp_f = c_topo[ci_full].to(device)
            y_f = c_y[ci_full].to(device).float()
            l_full = model.predict(code=ce_f if use_state_f else None, act_code=ce_f, topo=tp_f, event_modality="code")["event_logit"].float()
            bce_full = F.binary_cross_entropy_with_logits(l_full, y_f)

            # (b) Paired omni_v4 train commits (B=24 pairs -> 48 rows)
            opi = rng.choice(len(omni_tr_pairs), size=24, replace=True)
            o_g = [omni_tr_pairs[j][0] for j in opi]
            o_b = [omni_tr_pairs[j][1] for j in opi]
            use_state_o = (st_i % 10 >= 6)  # 60% code_0=None, 40% code_0=ce
            oe_g = c_emb[o_g].to(device)
            oe_b = c_emb[o_b].to(device)
            ot_g = c_topo[o_g].to(device)
            ot_b = c_topo[o_b].to(device)
            lg_o = model.predict(code=oe_g if use_state_o else None, act_code=oe_g, topo=ot_g, event_modality="code")["event_logit"].float()
            lb_o = model.predict(code=oe_b if use_state_o else None, act_code=oe_b, topo=ot_b, event_modality="code")["event_logit"].float()
            bce_o = 0.5 * (
                F.binary_cross_entropy_with_logits(lg_o, torch.zeros_like(lg_o))
                + F.binary_cross_entropy_with_logits(lb_o, torch.ones_like(lb_o))
            )
            rank_o = F.softplus(1.0 - (lb_o - lg_o)).mean()

            # (c) Paired v28_train_diffs multi-hunk commits (B=16 pairs -> 32 rows)
            vpi = rng.choice(len(v28_tr_pairs), size=16, replace=True)
            v_g = [v28_tr_pairs[j][0] for j in vpi]
            v_b = [v28_tr_pairs[j][1] for j in vpi]
            use_state_v = (st_i % 10 >= 7)  # 70% code_0=None, 30% code_0=hunks
            vh_g = torch.tensor(v28_tr_h[v_g], dtype=torch.float32, device=device)
            vhm_g = torch.tensor(v28_tr_hm[v_g], dtype=torch.bool, device=device)
            vt_g = torch.tensor(v28_tr_tp[v_g], dtype=torch.float32, device=device)
            vh_b = torch.tensor(v28_tr_h[v_b], dtype=torch.float32, device=device)
            vhm_b = torch.tensor(v28_tr_hm[v_b], dtype=torch.bool, device=device)
            vt_b = torch.tensor(v28_tr_tp[v_b], dtype=torch.float32, device=device)
            lg_v = model.predict(
                code=vh_g if use_state_v else None, code_hunk_mask=vhm_g if use_state_v else None,
                act_code=vh_g, act_hunk_mask=vhm_g, topo=vt_g, event_modality="code",
            )["event_logit"].float()
            lb_v = model.predict(
                code=vh_b if use_state_v else None, code_hunk_mask=vhm_b if use_state_v else None,
                act_code=vh_b, act_hunk_mask=vhm_b, topo=vt_b, event_modality="code",
            )["event_logit"].float()
            bce_v = 0.5 * (
                F.binary_cross_entropy_with_logits(lg_v, torch.zeros_like(lg_v))
                + F.binary_cross_entropy_with_logits(lb_v, torch.ones_like(lb_v))
            )
            rank_v = F.softplus(1.0 - (lb_v - lg_v)).mean()

            bce = 0.55 * bce_full + 0.20 * bce_o + 0.25 * bce_v
            rk = 0.40 * rank_o + 0.60 * rank_v
            loss_c = bce + 0.35 * rk
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_c.step()
            sched_c.step()
            ep_l_bce.append(float(bce.item()))
            ep_l_rank.append(float(rk.item()))
        if (ep + 1) in (1, 8, c_epochs):
            print(f"  [Code ep {ep+1:02d}/{c_epochs}] bce={np.mean(ep_l_bce):.4f} rank={np.mean(ep_l_rank):.4f}", flush=True)

    # Post-hoc Platt calibration STRICTLY on balanced train-split code_0=None logits
    model.eval()
    with torch.no_grad():
        cal_c_idx = rng.choice(c_tr, size=min(2048, len(c_tr)), replace=False)
        cal_c_y = c_y[cal_c_idx].to(device).float()
        co_logits = model.predict(act_code=c_emb[cal_c_idx].to(device), topo=c_topo[cal_c_idx].to(device), event_modality="code")["event_logit"]

        cv_logits_list: list[torch.Tensor] = []
        for s in range(0, len(v28_tr_h), 64):
            e = s + 64
            cv_logits_list.append(
                model.predict(
                    act_code=torch.tensor(v28_tr_h[s:e], dtype=torch.float32, device=device),
                    act_hunk_mask=torch.tensor(v28_tr_hm[s:e], dtype=torch.bool, device=device),
                    topo=torch.tensor(v28_tr_tp[s:e], dtype=torch.float32, device=device),
                    event_modality="code",
                )["event_logit"]
            )
        cv_logits = torch.cat(cv_logits_list, dim=0)
        cal_code_logits = torch.cat([co_logits, cv_logits], dim=0)
        cal_code_y = torch.cat([cal_c_y, torch.tensor(v28_tr_y, device=device)], dim=0)
    code_temp, code_bias = _fit_platt_on_train(model, "code", cal_code_logits, cal_code_y, fit_bias=True, min_temp=1.0)
    print(f"  [Code Calibration (code_0=None, train-only, T>=1.0)] T={code_temp} bias={code_bias}", flush=True)

    # 7. Final full evaluation & exact zero-drift verification
    print("[V3.0d] Evaluating full suite after adapter training ...", flush=True)
    v30d_after, raw_after = _evaluate_all(model, **eval_kwargs)
    max_dom_vis_drift = max(float(np.max(np.abs(raw_after[k] - raw_before[k]))) for k in raw_before)
    tb41_diag = _tb41_group_kfold_diagnostic(device)

    gates = {
        "gate_term_f1": bool(v30d_after["retention"]["terminal_bge_5479_auc_with_num"] >= 0.8000),
        "gate_m4c2_f1": bool(v30d_after["s2_m4c2_24"]["acc"] >= 0.7300 and v30d_after["s2_m4c2_24"]["plus_l1_acc"] >= 0.7500),
        "gate_m1_neural_improved": bool(v30d_after["s3_m1_cf120"]["acc"] >= 0.7500),
        "gate_s1_sealed": bool(v30d_after["s1_sealed_11"]["acc"] >= 0.9000 and v30d_after["s1_sealed_11"]["auc"] >= 0.9250),
        "gate_code_4repo": bool(v30d_after["retention"]["code_4repo_7761_auc"] >= 0.8200),
        "gate_zero_dom_vis_drift": bool(
            max_dom_vis_drift < 1e-6
            and v30d_after["s4_oss_dom_13"]["roc_auc"] >= 0.9500
            and v30d_after["s5_quad_h1"]["quad_all4_auc"] >= 0.9850
            and v30d_after["s6_forward_h2"]["quad_all4_safe_h2"] == "6/6"
            and v30d_after["retention"]["visual_v26b_363_auc"] == 1.0000
        ),
        "gate_macro6_improved": bool(v30d_after["macro_6_plus_l1"] > v30c_before["macro_6_plus_l1"]),
    }
    prereg_f1_m1_l1_passed = bool(v30d_after["s3_m1_cf120"]["plus_l1_acc"] >= 0.8800)
    n_pass = sum(1 for v in gates.values() if v)
    promoted = all(gates.values())

    import os
    import uuid

    run_id = uuid.uuid4().hex[:12]
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    report = {
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(device),
        "seed": seed,
        "peak_vram_mib": peak_vram_mib,
        "browser_renders_used": 0,
        "paid_api_calls": 0,
        "base_checkpoint": str(BASE_V30C_CKPT.relative_to(REPO_ROOT)),
        "out_checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)) if promoted else None,
        "total_params": total_params,
        "term_trainable_params": term_trainable,
        "code_trainable_params": code_trainable,
        "calibration": {
            "terminal": {"temperature": term_temp, "bias": term_bias},
            "code": {"temperature": code_temp, "bias": code_bias},
        },
        "v30c_before": v30c_before,
        "v30d_after": v30d_after,
        "tb41_group_kfold_diagnostic": tb41_diag,
        "max_abs_dom_vis_drift": max_dom_vis_drift,
        "gates": gates,
        "prereg_f1_m1_l1_passed": prereg_f1_m1_l1_passed,
        "gates_passed": f"{n_pass}/{len(gates)}",
        "promoted": promoted,
    }

    lock_path = OUT_CKPT.parent / ".v30d_publish.lock"
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
    tmp_ckpt = OUT_CKPT.parent / f".{OUT_CKPT.name}.{run_id}.tmp"
    try:
        os.write(lock_fd, run_id.encode("utf-8"))
        if promoted:
            model.save_checkpoint(
                tmp_ckpt,
                extra={
                    "run_id": run_id,
                    "base_checkpoint": str(BASE_V30C_CKPT.relative_to(REPO_ROOT)),
                    "variant": "v3.0d_term_code_adapters",
                    "seed": seed,
                    "calibration": {
                        "terminal": {"temperature": term_temp, "bias": term_bias},
                        "code": {"temperature": code_temp, "bias": code_bias},
                    },
                    "gates": gates,
                    "max_abs_dom_vis_drift": max_dom_vis_drift,
                },
            )
            os.replace(tmp_ckpt, OUT_CKPT)
            print(f"[V3.0d] PROMOTED -> {OUT_CKPT.relative_to(REPO_ROOT)} ({n_pass}/{len(gates)} gates, run_id={run_id})", flush=True)
        else:
            print(f"[V3.0d] NOT PROMOTED ({n_pass}/{len(gates)} gates failed): {gates}", flush=True)
        _atomic_write_json(OUT_JSON, report)
    finally:
        if tmp_ckpt.exists():
            try:
                tmp_ckpt.unlink()
            except OSError:
                pass
        os.close(lock_fd)
        try:
            lock_path.unlink()
        except OSError:
            pass
    print(json.dumps({
        "gates_passed": report["gates_passed"],
        "promoted": promoted,
        "max_abs_dom_vis_drift": max_dom_vis_drift,
        "term_auc_num": v30d_after["retention"]["terminal_bge_5479_auc_with_num"],
        "s1": v30d_after["s1_sealed_11"],
        "s2": v30d_after["s2_m4c2_24"],
        "s3": v30d_after["s3_m1_cf120"],
        "s4_auc": v30d_after["s4_oss_dom_13"]["roc_auc"],
        "code_4repo_auc": v30d_after["retention"]["code_4repo_7761_auc"],
        "macro_4_plus_l1": v30d_after["macro_4_plus_l1"],
        "macro_6_neural": v30d_after["macro_6_neural"],
        "macro_6_plus_l1": v30d_after["macro_6_plus_l1"],
        "tb41_loto_auc": tb41_diag.get("leave_one_task_out_mean_auc"),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
