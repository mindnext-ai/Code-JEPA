"""V3.3 Two-Stage Decoupled Python AST-24 Structural + Semantic Context Adapter training.

Initializes cleanly from promoted `data/code_jepa_v31_omni.pt` with
`enable_code_context_adapter=True, enable_code_ast_adapter=True` (zero-init
`code_ast_*` and `code_context_*` -> bit-for-bit V3.1 parity at step 0).

Every V3.1 parameter (`code_direct_pool`, `code_direct_head`, `event_log_temps`,
`event_logit_bias`, encoder, dynamics, DOM/visual/terminal) stays 100% frozen
(`max_abs_non_code_drift == 0.0`). Because `code_context_*` and `code_ast_*` are
strictly gated on `has_ctx = max(|act_feat - ctx_feat|) > 1e-4` when `code is not None`
and `event_modality == "code"`, every diff-only benchmark (S1-S3, code_4repo,
External Audit 9/9, Loop A-D) preserves bit-for-bit V3.1 parity.

Grounded in our 4-fold train Group-CV falsification study (zero OOD peeking):
  - Top-2-Layer UniXcoder LoRA (r=8): PY 4-fold OOF AUC = 0.4971 (falsified).
  - Decoupled pure-structural Python AST-24 + semantic context: ALL OOF AUC = 0.7925,
    PY = 0.6960, FE = 0.9661, ALL/PY/FE FPR@0.72 = 0.0000.

Stage A: Train ONLY `code_ast_head + code_ast_gate + code_ast_gate_strength` on Python
         context pairs (`gf_fit` Python 50/50 balanced + `v28_tr` Python pairs); calibrate
         `code_ast_log_temp / code_ast_logit_bias` on unseen internal Python val groups.
Stage B: Train ONLY `code_context_head` on Frontend/non-Python context pairs (`gf_fit` FE
         50/50 balanced + `fe_fit` + non-Python `v28_tr`); calibrate
         `code_context_log_temp / code_context_logit_bias` on unseen internal FE val groups.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    extract_code_ast_telemetry,
    extract_zero_truncation_diff_topology,
)
from jepa_world_model.v27_world_model import evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3, OmniWorldV3BeamPlanner, OmniWorldV3Config  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v27_m3c import _load_or_build_omni_struct_features  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import V28_SEALED_JSONL, _group_sealed_pairs, _load_jsonl, _pair_acc, _pair_auc  # noqa: E402
from train_v30b_oss_dom_continual import (  # noqa: E402
    CAND_MUTS,
    CLEAN_MUTS,
    M1_JSONL,
    OMNI_EMB_NPZ,
    OSS_JSONL,
    QUAD_JSONL,
    QUAD_NPZ,
    _atomic_write_json,
    _compute_ece,
    _encode_hunks,
    _pad_dom_to_20,
    _validate_quad_cache,
)
from train_v30d_term_code_adapters import (  # noqa: E402
    V28_TRAIN_JSONL,
    _group_v28_train_pairs,
    _score_hunks,
)
from train_v31_code_adapter import _acquire_lock, _noisy_or, _release_lock, compute_unified_diff_nl  # noqa: E402
from train_v32_context_code_adapter import (  # noqa: E402
    _balance_indices,
    _extract_pre_edit_context,
    _fit_context_platt,
)

BASE_V31_CKPT = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"
V30E_FEAT_JSONL = REPO_ROOT / "data" / "v30e_clean_feature_dom_corpus.jsonl"
GF_JSONL = REPO_ROOT / "data" / "v32_greenfield_exec_corpus.jsonl"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v33_omni.pt"
LOCK_FILE = REPO_ROOT / "data" / ".v33_publish.lock"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v33_ast_context_adapter_report.json"


def _max_non_adapter_drift(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> float:
    mx = 0.0
    for k, v0 in before.items():
        if k.startswith(("code_context_", "code_ast_")):
            continue
        if k not in after:
            continue
        diff = float((v0.float() - after[k].float()).abs().max().item())
        if diff > mx:
            mx = diff
    return mx


@torch.no_grad()
def _score_greenfield(
    model: OmniWorldJEPAV3,
    ctx_h: np.ndarray,
    ctx_hm: np.ndarray,
    act_h: np.ndarray,
    act_hm: np.ndarray,
    topo: np.ndarray,
    ast_arr: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    *,
    use_ctx: bool = True,
) -> dict[str, Any]:
    rs = []
    for s in range(0, len(y), 64):
        e = s + 64
        ch = torch.tensor(ctx_h[s:e], device=device) if use_ctx else None
        chm = torch.tensor(ctx_hm[s:e], device=device) if use_ctx else None
        o = model.predict(
            code=ch, code_hunk_mask=chm,
            act_code=torch.tensor(act_h[s:e], device=device),
            act_hunk_mask=torch.tensor(act_hm[s:e], device=device),
            topo=torch.tensor(topo[s:e], device=device),
            code_ast=torch.tensor(ast_arr[s:e], device=device),
            event_modality="code",
        )
        rs.append(o["event_risk"].detach().cpu().numpy().astype(np.float64))
    r = np.concatenate(rs)
    yi = (y >= 0.5).astype(int)
    auc = round(float(roc_auc_score(yi, r)), 4) if len(set(yi.tolist())) == 2 else 0.0
    tpr72 = round(float(np.mean(r[yi == 1] >= 0.72)), 4) if (yi == 1).any() else 0.0
    fpr72 = round(float(np.mean(r[yi == 0] >= 0.72)), 4) if (yi == 0).any() else 0.0
    acc50 = round(float(np.mean((r >= 0.5) == (yi == 1))), 4)
    return {
        "n_rows": int(len(y)),
        "n_pos": int((yi == 1).sum()),
        "n_neg": int((yi == 0).sum()),
        "roc_auc": auc,
        "acc_at_0_5": acc50,
        "tpr_at_0_72": tpr72,
        "fpr_at_0_72": fpr72,
        "mean_risk_clean": round(float(r[yi == 0].mean()), 4),
        "mean_risk_bug": round(float(r[yi == 1].mean()), 4),
        "ece": _compute_ece(r, y.astype(np.float32)),
    }


@torch.no_grad()
def _evaluate_all(
    model: OmniWorldJEPAV3,
    *,
    device: torch.device,
    eval_data: dict[str, Any],
    quad: Any,
    q_png: torch.Tensor,
    h1_ood: np.ndarray,
    c_emb: torch.Tensor,
    c_topo: torch.Tensor,
    c_ood: np.ndarray,
    omni_st: dict[str, Any],
    gf_ood: dict[str, np.ndarray],
) -> dict[str, Any]:
    model.eval()
    s1, s2, s3, s4, s5, s6 = (eval_data[k] for k in ("s1", "s2", "s3", "s4", "s5", "s6"))

    s1_f = _score_hunks(model, s1["fh"], s1["fhm"], s1["ft"], device, event_modality="code", pass_code_state=True)
    s1_r = _score_hunks(model, s1["rh"], s1["rhm"], s1["rt"], device, event_modality="code", pass_code_state=True)
    s2_g = _score_hunks(model, s2["gh"], s2["ghm"], s2["gt"], device, event_modality="code", pass_code_state=True)
    s2_b = _score_hunks(model, s2["bh"], s2["bhm"], s2["bt"], device, event_modality="code", pass_code_state=True)
    s3_a = _score_hunks(model, s3["ah"], s3["ahm"], s3["at"], device, event_modality="code", pass_code_state=True)
    s3_b = _score_hunks(model, s3["bh"], s3["bhm"], s3["bt"], device, event_modality="code", pass_code_state=True)
    r_s4 = _score_hunks(model, s4["h"], s4["hm"], s4["t"], device, event_modality="dom", dom=s4["d"], pass_code_state=False)

    out_s5_q = model.predict(
        code=None,
        term=torch.tensor(quad["h1_t0"][h1_ood], dtype=torch.float32, device=device),
        dom=torch.tensor(quad["h1_dom0"][h1_ood], dtype=torch.float32, device=device),
        vis_patches=q_png[quad["h1_p0"][h1_ood]].to(device),
        act_code=torch.tensor(quad["h1_code"][h1_ood], dtype=torch.float32, device=device),
        act_hunk_mask=torch.tensor(quad["h1_cmask"][h1_ood], dtype=torch.bool, device=device),
        topo=torch.tensor(s5["t"], dtype=torch.float32, device=device),
        event_modality="dom",
    )
    r_s5_q = out_s5_q["event_risk"].detach().cpu().numpy().astype(np.float64)

    planner = OmniWorldV3BeamPlanner(model, device=device)
    s6_ok = 0
    for app_item in s6["apps"]:
        plans = planner.plan_beam(
            candidate_actions=app_item["cands"],
            dom_0=torch.tensor(app_item["dom0"], dtype=torch.float32, device=device),
            term_0=torch.tensor(app_item["t0"], dtype=torch.float32, device=device),
            vis_patches_0=q_png[app_item["p0"]].to(device),
            horizon=2, beam_width=4, allow_repeat=False, top_k=4,
            event_modality="dom", use_l1_gate=True,
        )
        if plans and all(a in CLEAN_MUTS for a in plans[0]["actions"]):
            s6_ok += 1

    c_y_np = omni_st["y_logic"][c_ood].astype(np.float32)
    r_code_parts = []
    for s in range(0, len(c_ood), 256):
        bi = c_ood[s : s + 256]
        ce, tp = c_emb[bi].to(device), c_topo[bi].to(device)
        r_code_parts.append(model.predict(code=ce, act_code=ce, topo=tp, event_modality="code")["event_risk"].detach().cpu().numpy())
    code_auc = round(float(roc_auc_score(c_y_np, np.concatenate(r_code_parts))), 4)

    z_ood_q = model.online_enc(
        code=torch.tensor(quad["h1_code"][h1_ood], dtype=torch.float32, device=device),
        code_hunk_mask=torch.tensor(quad["h1_cmask"][h1_ood], dtype=torch.bool, device=device),
        term=torch.tensor(quad["h1_t0"][h1_ood], dtype=torch.float32, device=device),
        dom=torch.tensor(quad["h1_dom0"][h1_ood], dtype=torch.float32, device=device),
        vis_patches=q_png[quad["h1_p0"][h1_ood]].to(device),
        apply_modality_dropout=False,
    )["z_shared"].float()
    z_c = z_ood_q - z_ood_q.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(z_c)
    p_sv = (sv ** 2) / (sv ** 2).sum().clamp(min=1e-12)
    r_eff = round(float(torch.exp(-(p_sv * torch.log(p_sv.clamp(min=1e-12))).sum()).item()), 2)

    s1_acc = _pair_acc(s1_f, s1_r)
    s1_l1_acc = _pair_acc(_noisy_or(s1_f, s1["fl1"]), _noisy_or(s1_r, s1["rl1"]))
    s2_acc = _pair_acc(s2_g, s2_b)
    s2_l1_acc = _pair_acc(_noisy_or(s2_g, s2["gl1"]), _noisy_or(s2_b, s2["bl1"]))
    s3_acc = _pair_acc(s3_a, s3_b)
    s3_l1_acc = _pair_acc(_noisy_or(s3_a, s3["al1"]), _noisy_or(s3_b, s3["bl1"]))
    s4_auc = round(float(roc_auc_score(s4["y"], r_s4)), 4)
    s4_l1_auc = round(float(roc_auc_score(s4["y"], _noisy_or(r_s4, s4["l1"]))), 4)
    s5_q_auc = round(float(roc_auc_score(s5["y"], r_s5_q)), 4)
    s6_rate = round(s6_ok / max(1, len(s6["apps"])), 4)

    gf_ctx = _score_greenfield(model, gf_ood["ctx_h"], gf_ood["ctx_hm"], gf_ood["act_h"], gf_ood["act_hm"], gf_ood["topo"], gf_ood["ast"], gf_ood["y"], device, use_ctx=True)
    gf_noctx = _score_greenfield(model, gf_ood["ctx_h"], gf_ood["ctx_hm"], gf_ood["act_h"], gf_ood["act_hm"], gf_ood["topo"], gf_ood["ast"], gf_ood["y"], device, use_ctx=False)
    py_m = gf_ood["is_py"]
    fe_m = ~py_m
    gf_py = _score_greenfield(model, gf_ood["ctx_h"][py_m], gf_ood["ctx_hm"][py_m], gf_ood["act_h"][py_m], gf_ood["act_hm"][py_m], gf_ood["topo"][py_m], gf_ood["ast"][py_m], gf_ood["y"][py_m], device, use_ctx=True)
    gf_fe = _score_greenfield(model, gf_ood["ctx_h"][fe_m], gf_ood["ctx_hm"][fe_m], gf_ood["act_h"][fe_m], gf_ood["act_hm"][fe_m], gf_ood["topo"][fe_m], gf_ood["ast"][fe_m], gf_ood["y"][fe_m], device, use_ctx=True)

    return {
        "s1_sealed_11": {"acc": s1_acc, "auc": _pair_auc(s1_f, s1_r), "plus_l1_acc": s1_l1_acc},
        "s2_m4c2_24": {"acc": s2_acc, "auc": _pair_auc(s2_g, s2_b), "plus_l1_acc": s2_l1_acc},
        "s3_m1_cf120": {"acc": s3_acc, "auc": _pair_auc(s3_a, s3_b), "plus_l1_acc": s3_l1_acc},
        "s4_oss_dom_13": {"roc_auc": s4_auc, "plus_l1_roc_auc": s4_l1_auc},
        "s5_quad_h1": {"quad_all4_auc": s5_q_auc, "ece": _compute_ece(r_s5_q, s5["y"])},
        "s6_forward_h2": {"quad_safe_h2": f"{s6_ok}/{len(s6['apps'])}", "rate": s6_rate},
        "code_4repo_7761_auc": code_auc,
        "greenfield_ood_with_ctx": gf_ctx,
        "greenfield_ood_no_ctx": gf_noctx,
        "greenfield_ood_py": gf_py,
        "greenfield_ood_fe": gf_fe,
        "r_eff": r_eff,
        "macro_4_neural": round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc])), 4),
        "macro_4_plus_l1": round(float(np.mean([s1_l1_acc, s2_l1_acc, s3_l1_acc, s4_l1_auc])), 4),
        "macro_6_neural": round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc, s5_q_auc, s6_rate])), 4),
        "macro_6_plus_l1": round(float(np.mean([s1_l1_acc, s2_l1_acc, s3_l1_acc, s4_l1_auc, s5_q_auc, s6_rate])), 4),
    }


def _auto_fit_platt_on_oof(
    oof_logits: np.ndarray,
    oof_y: np.ndarray,
    base_lt: torch.Tensor,
    base_b: torch.Tensor,
    *,
    target_oof_fpr: float = 0.125,
    grid: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0),
) -> tuple[float, float, float, float, float, dict[str, Any]]:
    """Fit standard unweighted Platt scaling on strictly train-only OOF logits.

    Selects the smallest `neg_weight` in `grid` whose train OOF `FPR@0.72 <= target_oof_fpr`.
    """
    dev = base_lt.device
    yi = (oof_y >= 0.5).astype(int)
    cal_l_t = torch.tensor(oof_logits, dtype=torch.float32, device=dev)
    cal_y_t = torch.tensor(oof_y, dtype=torch.float32, device=dev)

    chosen: tuple[float, float, float, float, float, dict[str, Any]] | None = None
    sweep: list[dict[str, Any]] = []
    for nw in grid:
        dlt, db, eff_t, eff_b = _fit_context_platt(cal_l_t, cal_y_t, base_lt, base_b, neg_weight=nw, min_eff_temp=1.0)
        p = 1.0 / (1.0 + np.exp(-((oof_logits + eff_b) / eff_t)))
        fpr72 = round(float(np.mean(p[yi == 0] >= 0.72)), 4) if (yi == 0).any() else 0.0
        tpr72 = round(float(np.mean(p[yi == 1] >= 0.72)), 4) if (yi == 1).any() else 0.0
        acc50 = round(float(np.mean((p >= 0.5) == (yi == 1))), 4)
        ece = _compute_ece(p, oof_y.astype(np.float32))
        entry = {
            "neg_weight": float(nw),
            "eff_temp": eff_t,
            "eff_bias": eff_b,
            "oof_acc_at_0_5": acc50,
            "oof_tpr_at_0_72": tpr72,
            "oof_fpr_at_0_72": fpr72,
            "oof_ece": ece,
        }
        sweep.append(entry)
        if chosen is None and fpr72 <= target_oof_fpr + 1e-9:
            chosen = (dlt, db, eff_t, eff_b, float(nw), entry)
    if chosen is None:
        nw = float(grid[-1])
        dlt, db, eff_t, eff_b = _fit_context_platt(cal_l_t, cal_y_t, base_lt, base_b, neg_weight=nw, min_eff_temp=1.0)
        chosen = (dlt, db, eff_t, eff_b, nw, sweep[-1])
    dlt, db, eff_t, eff_b, nw, entry = chosen
    metrics = {
        "n_rows": int(len(oof_y)),
        "roc_auc": round(float(roc_auc_score(yi, oof_logits)), 4) if len(set(yi.tolist())) == 2 else 0.0,
        "acc_at_0_5": entry["oof_acc_at_0_5"],
        "tpr_at_0_72": entry["oof_tpr_at_0_72"],
        "fpr_at_0_72": entry["oof_fpr_at_0_72"],
        "ece": entry["oof_ece"],
        "chosen_neg_weight": nw,
        "target_oof_fpr": float(target_oof_fpr),
        "sweep": sweep,
    }
    return dlt, db, eff_t, eff_b, nw, metrics


def _run_py_4fold_group_cv_full(
    gf_rows: list[dict[str, Any]],
    py_idx: np.ndarray,
    base_logit: torch.Tensor,
    ev_head_only: torch.Tensor,
    res_direct: torch.Tensor,
    ast_t: torch.Tensor,
    topo_t: torch.Tensor,
    y_all: np.ndarray,
    *,
    steps: int,
    lr: float,
    wd: float,
    pos_weight: float,
    device: torch.device,
    seed: int = 2027,
) -> tuple[np.ndarray, list[float]]:
    """4-fold Group-CV across ALL 8 Python greenfield train repos using the exact smooth tanh-gate AST adapter."""
    repos = np.asarray([gf_rows[i]["repo_id"] for i in py_idx])
    u_repos = sorted(set(repos.tolist()))
    assert len(u_repos) == 8, f"Expected 8 PY train repos, got {u_repos}"
    folds = [set(u_repos[2 * k : 2 * k + 2]) for k in range(4)]
    oof_raw = np.zeros(len(py_idx), dtype=np.float32)
    gs_folds: list[float] = []

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pw = torch.tensor(float(pos_weight), device=device)
    for vs in folds:
        vm = np.asarray([r in vs for r in repos])
        fi, vi = py_idx[~vm], py_idx[vm]
        f_clean, f_bug = fi[y_all[fi] < 0.5], fi[y_all[fi] >= 0.5]
        by_r: dict[str, dict[int, list[int]]] = {}
        for j in fi:
            by_r.setdefault(gf_rows[j]["repo_id"], {0: [], 1: []})[int(y_all[j])].append(int(j))
        pairs = [(g, b) for d in by_r.values() for g in d[0] for b in d[1]]

        head = nn.Sequential(nn.LayerNorm(24), nn.Dropout(0.15), nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 1)).to(device)
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        gate = nn.Sequential(nn.LayerNorm(31), nn.Linear(31, 16), nn.GELU(), nn.Linear(16, 1)).to(device)
        gs_p = nn.Parameter(torch.zeros(1, device=device))
        params = list(head.parameters()) + list(gate.parameters()) + [gs_p]
        opt = torch.optim.AdamW([
            {"params": head.parameters(), "lr": lr, "weight_decay": wd},
            {"params": gate.parameters(), "lr": lr, "weight_decay": wd},
            {"params": [gs_p], "lr": 1.5e-2, "weight_decay": 0.0},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

        def _fwd(ix: np.ndarray | list[int]) -> torch.Tensor:
            gi = torch.cat([ast_t[ix], topo_t[ix, :7]], dim=-1)
            g_scale = 1.0 - torch.sigmoid(gate(gi)).squeeze(-1) * torch.tanh(gs_p)
            return ev_head_only[ix] + g_scale * res_direct[ix] + head(ast_t[ix]).squeeze(-1)

        for _ in range(steps):
            head.train()
            gate.train()
            opt.zero_grad(set_to_none=True)
            bi = np.concatenate([rng.choice(f_clean, size=16, replace=True), rng.choice(f_bug, size=16, replace=True)])
            bce = F.binary_cross_entropy_with_logits(_fwd(bi), torch.tensor(y_all[bi], device=device), pos_weight=pw)
            pi = rng.choice(len(pairs), size=24, replace=True)
            gg = [pairs[j][0] for j in pi]
            gb = [pairs[j][1] for j in pi]
            rk = F.softplus(1.2 - (_fwd(gb) - _fwd(gg))).mean()
            (bce + 0.45 * rk).backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
        head.eval()
        gate.eval()
        gs_folds.append(round(float(torch.tanh(gs_p).item()), 4))
        with torch.no_grad():
            oof_raw[vm] = _fwd(vi).cpu().numpy()

    return oof_raw, gs_folds


def _run_fe_4fold_loro_cv(
    gf_rows: list[dict[str, Any]],
    fe_idx: np.ndarray,
    gf_base_logit: torch.Tensor,
    gf_ctx_in: torch.Tensor,
    gf_y: np.ndarray,
    fe_base_logit: torch.Tensor,
    fe_ctx_in: torch.Tensor,
    fe_fit_pos: np.ndarray,
    fe_fit_neg: np.ndarray,
    fe_y: np.ndarray,
    v28_base_logit: torch.Tensor,
    v28_ctx_in: torch.Tensor,
    v28_nonpy_pairs: list[tuple[int, int]],
    *,
    steps: int,
    lr: float,
    wd: float,
    pos_weight: float,
    device: torch.device,
    seed: int = 2027,
) -> np.ndarray:
    """4-fold Leave-One-Repo-Out Group-CV across ALL 4 FE greenfield train repos jointly with OSS & v28."""
    repos = np.asarray([gf_rows[i]["repo_id"] for i in fe_idx])
    u_repos = sorted(set(repos.tolist()))
    assert len(u_repos) == 4, f"Expected 4 FE train repos, got {u_repos}"
    oof_raw = np.zeros(len(fe_idx), dtype=np.float32)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pw = torch.tensor(float(pos_weight), device=device)

    for vr in u_repos:
        vm = repos == vr
        fi, vi = fe_idx[~vm], fe_idx[vm]
        f_clean, f_bug = fi[gf_y[fi] < 0.5], fi[gf_y[fi] >= 0.5]
        by_r: dict[str, dict[int, list[int]]] = {}
        for j in fi:
            by_r.setdefault(gf_rows[j]["repo_id"], {0: [], 1: []})[int(gf_y[j])].append(int(j))
        pairs = [(g, b) for d in by_r.values() for g in d[0] for b in d[1]]

        chead = nn.Sequential(
            nn.LayerNorm(gf_ctx_in.shape[-1]),
            nn.Dropout(0.30),
            nn.Linear(gf_ctx_in.shape[-1], 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        ).to(device)
        nn.init.zeros_(chead[-1].weight)
        nn.init.zeros_(chead[-1].bias)
        opt = torch.optim.AdamW(chead.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

        for _ in range(steps):
            chead.train()
            opt.zero_grad(set_to_none=True)
            bi = np.concatenate([rng.choice(f_clean, size=16, replace=True), rng.choice(f_bug, size=16, replace=True)])
            lg = gf_base_logit[bi] + chead(gf_ctx_in[bi]).squeeze(-1)
            bce_gf = F.binary_cross_entropy_with_logits(lg, torch.tensor(gf_y[bi], device=device), pos_weight=pw)
            pi = rng.choice(len(pairs), size=24, replace=True)
            gg = [pairs[j][0] for j in pi]
            gb = [pairs[j][1] for j in pi]
            rk_gf = F.softplus(1.5 - ((gf_base_logit[gb] + chead(gf_ctx_in[gb]).squeeze(-1)) - (gf_base_logit[gg] + chead(gf_ctx_in[gg]).squeeze(-1)))).mean()
            f_i = np.concatenate([rng.choice(fe_fit_pos, size=8, replace=True), rng.choice(fe_fit_neg, size=8, replace=True)])
            lf = fe_base_logit[f_i] + chead(fe_ctx_in[f_i]).squeeze(-1)
            bce_fe = F.binary_cross_entropy_with_logits(lf, torch.tensor(fe_y[f_i], device=device))
            loss = 0.72 * bce_gf + 0.28 * bce_fe + 0.45 * rk_gf
            if v28_nonpy_pairs:
                vi_p = rng.choice(len(v28_nonpy_pairs), size=8, replace=True)
                vg = [v28_nonpy_pairs[j][0] for j in vi_p]
                vb = [v28_nonpy_pairs[j][1] for j in vi_p]
                lv_g = v28_base_logit[vg] + chead(v28_ctx_in[vg]).squeeze(-1)
                lv_b = v28_base_logit[vb] + chead(v28_ctx_in[vb]).squeeze(-1)
                bce_nv = 0.5 * (
                    F.binary_cross_entropy_with_logits(lv_g, torch.zeros_like(lv_g))
                    + F.binary_cross_entropy_with_logits(lv_b, torch.ones_like(lv_b))
                )
                loss = loss + 0.15 * bce_nv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(chead.parameters(), 2.0)
            opt.step()
            sched.step()
        chead.eval()
        with torch.no_grad():
            oof_raw[vm] = (gf_base_logit[vi] + chead(gf_ctx_in[vi]).squeeze(-1)).cpu().numpy()

    return oof_raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--py-steps", type=int, default=260)
    parser.add_argument("--py-lr", type=float, default=3e-3)
    parser.add_argument("--py-wd", type=float, default=5e-2)
    parser.add_argument("--py-pos-weight", type=float, default=0.65)
    parser.add_argument("--py-w-v28", type=float, default=0.20)
    parser.add_argument("--fe-steps", type=int, default=240)
    parser.add_argument("--fe-lr", type=float, default=3e-4)
    parser.add_argument("--fe-wd", type=float, default=1e-2)
    parser.add_argument("--fe-pos-weight", type=float, default=0.75)
    parser.add_argument("--target-oof-fpr", type=float, default=0.125)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[V3.3 Decoupled AST+Sem] Loading UniXcoder & datasets on {device} "
        f"(py_pw={args.py_pos_weight}, fe_pw={args.fe_pos_weight}, target_oof_fpr={args.target_oof_fpr}) ...",
        flush=True,
    )
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device)

    # --- Eval suites S1-S6 ---
    sealed = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))
    s1_df = [_canonicalize_diff(p["forward"]) for p in sealed]
    s1_dr = [_canonicalize_diff(p["reverse_bug"]) for p in sealed]
    s1_fh, s1_fhm = _encode_hunks(enc, s1_df, max_hunks=6)
    s1_rh, s1_rhm = _encode_hunks(enc, s1_dr, max_hunks=6)
    s1_ft = np.stack([extract_zero_truncation_diff_topology(d) for d in s1_df]).astype(np.float32)
    s1_rt = np.stack([extract_zero_truncation_diff_topology(d) for d in s1_dr]).astype(np.float32)
    s1_fl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s1_df], dtype=np.float32)
    s1_rl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s1_dr], dtype=np.float32)

    from eval_v27_m4c_real_patches import SUBTLE_PAIRS
    s2_dg = [compute_unified_diff_nl(p["base"], p["good"], "app.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    s2_db = [compute_unified_diff_nl(p["base"], p["bad"], "app.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    s2_gh, s2_ghm = _encode_hunks(enc, s2_dg, max_hunks=6)
    s2_bh, s2_bhm = _encode_hunks(enc, s2_db, max_hunks=6)
    s2_gt = np.stack([extract_zero_truncation_diff_topology(d) for d in s2_dg]).astype(np.float32)
    s2_bt = np.stack([extract_zero_truncation_diff_topology(d) for d in s2_db]).astype(np.float32)
    s2_gl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s2_dg], dtype=np.float32)
    s2_bl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s2_db], dtype=np.float32)

    m1_items = _load_m1_pairs_cached(enc)
    m1_by_pid: dict[str, dict[str, str]] = {}
    for rec in _load_jsonl(M1_JSONL):
        pid = rec["M_t"]["pair_id"]
        m1_by_pid.setdefault(pid, {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    s3_da = [m1_by_pid[x["pair_id"]]["A"] for x in m1_items]
    s3_db = [m1_by_pid[x["pair_id"]]["B"] for x in m1_items]
    s3_ah, s3_ahm = _encode_hunks(enc, s3_da, max_hunks=6)
    s3_bh, s3_bhm = _encode_hunks(enc, s3_db, max_hunks=6)
    s3_at = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    s3_bt = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    s3_al1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_da], dtype=np.float32)
    s3_bl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_db], dtype=np.float32)

    oss_all = _load_jsonl(OSS_JSONL)
    oss_ood = [r for r in oss_all if r["split"] == "ood"]
    oss_tr = [r for r in oss_all if r["split"] == "train"]
    oss_ood_d = [_canonicalize_diff(r["diff"]) for r in oss_ood]
    s4_h, s4_hm = _encode_hunks(enc, oss_ood_d, max_hunks=6)
    s4_t = np.stack([np.asarray(r["topo_24"], dtype=np.float32) for r in oss_ood]).astype(np.float32)
    s4_d = _pad_dom_to_20(np.stack([np.asarray(r["dom_0"], dtype=np.float32) for r in oss_ood]))
    s4_y = np.asarray([float(r["exec_fail"]) for r in oss_ood], dtype=np.float32)
    s4_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in oss_ood_d], dtype=np.float32)

    q_rows = _load_jsonl(QUAD_JSONL)
    h1_rows = [r for r in q_rows if r["horizon"] == 1]
    quad = np.load(QUAD_NPZ, allow_pickle=False)
    _validate_quad_cache(quad, h1_rows)
    h1_ood = np.where(quad["h1_ood"].astype(bool))[0]
    q_png = torch.tensor(quad["png_patches"].astype(np.float32))
    s5_t, s5_y = quad["h1_topo"][h1_ood].astype(np.float32), quad["h1_y"][h1_ood].astype(np.float32)
    h1_idx_map = {(h1_rows[i]["app"], h1_rows[i]["mutation"]): i for i in range(len(h1_rows))}
    ood_apps = sorted({h1_rows[i]["app"] for i in h1_ood})
    s6_apps = []
    for app in ood_apps:
        c_idxs = [h1_idx_map[(app, m)] for m in CAND_MUTS]
        s6_apps.append({
            "app": app,
            "cands": [
                {
                    "name": CAND_MUTS[k],
                    "diff": _canonicalize_diff(h1_rows[c_idxs[k]]["diff"]),
                    "act_code": torch.tensor(quad["h1_code"][c_idxs[k]].astype(np.float32)),
                    "act_hunk_mask": torch.tensor(quad["h1_cmask"][c_idxs[k]].astype(bool)),
                    "topo": torch.tensor(np.asarray(h1_rows[c_idxs[k]]["topo_24"], dtype=np.float32)),
                }
                for k in range(4)
            ],
            "dom0": quad["h1_dom0"][c_idxs[0]], "t0": quad["h1_t0"][c_idxs[0]], "p0": quad["h1_p0"][c_idxs[0]],
        })

    eval_data = {
        "s1": {"fh": s1_fh, "fhm": s1_fhm, "ft": s1_ft, "fl1": s1_fl1, "rh": s1_rh, "rhm": s1_rhm, "rt": s1_rt, "rl1": s1_rl1},
        "s2": {"gh": s2_gh, "ghm": s2_ghm, "gt": s2_gt, "gl1": s2_gl1, "bh": s2_bh, "bhm": s2_bhm, "bt": s2_bt, "bl1": s2_bl1},
        "s3": {"ah": s3_ah, "ahm": s3_ahm, "at": s3_at, "al1": s3_al1, "bh": s3_bh, "bhm": s3_bhm, "bt": s3_bt, "bl1": s3_bl1},
        "s4": {"h": s4_h, "hm": s4_hm, "t": s4_t, "d": s4_d, "y": s4_y, "l1": s4_l1},
        "s5": {"t": s5_t, "y": s5_y},
        "s6": {"apps": s6_apps},
    }

    omni_emb = np.load(OMNI_EMB_NPZ, allow_pickle=False)["embs"].astype(np.float32)
    omni_st = _load_or_build_omni_struct_features()
    c_emb = torch.tensor(omni_emb, dtype=torch.float32)
    c_topo = torch.tensor(omni_st["topo"].astype(np.float32))
    c_ood = np.where(omni_st["is_ood"].astype(bool))[0]

    # --- Context-bearing training sources ---
    v28_tr_rows = _load_jsonl(V28_TRAIN_JSONL)
    v28_tr_diffs = [_canonicalize_diff(r["diff"]) for r in v28_tr_rows]
    v28_ctx_texts = [_extract_pre_edit_context(d) for d in v28_tr_diffs]
    v28_ctx_h, v28_ctx_hm = _encode_hunks(enc, v28_ctx_texts, max_hunks=4)
    v28_tr_h, v28_tr_hm = _encode_hunks(enc, v28_tr_diffs, max_hunks=6)
    v28_tr_tp = np.stack([extract_zero_truncation_diff_topology(d) for d in v28_tr_diffs]).astype(np.float32)
    v28_tr_ast = np.stack([extract_code_ast_telemetry(d, current_code=c) for d, c in zip(v28_tr_diffs, v28_ctx_texts)]).astype(np.float32)
    v28_tr_y = np.asarray([1.0 if r["direction"] == "reverse_bug" else 0.0 for r in v28_tr_rows], dtype=np.float32)
    all_v28_pairs = _group_v28_train_pairs(v28_tr_rows)
    perm_vp = rng.permutation(len(all_v28_pairs))
    n_vp_val = max(20, int(0.10 * len(perm_vp)))
    v28_fit_pairs = [all_v28_pairs[j] for j in perm_vp[n_vp_val:]]
    v28_py_pairs = [
        (g, b)
        for g, b in v28_fit_pairs
        if v28_tr_ast[g, 0] > 0.5
        and ((v28_tr_ast[g, 2] > 0.5) or (v28_tr_ast[g, 3] > 0.5))
        and ((v28_tr_ast[b, 2] > 0.5) or (v28_tr_ast[b, 3] > 0.5))
    ]
    v28_nonpy_pairs = [(g, b) for g, b in v28_fit_pairs if v28_tr_ast[g, 0] <= 0.5]

    feat_tr = [r for r in _load_jsonl(V30E_FEAT_JSONL) if r.get("split") == "train"]
    oss_fe_rows = oss_tr + feat_tr
    oss_apps_sorted = sorted({str(r["app"]) for r in oss_fe_rows})
    oss_val_apps = set(oss_apps_sorted[-3:])
    fe_diffs = [_canonicalize_diff(r["diff"]) for r in oss_fe_rows]
    fe_ctx_texts = [_extract_pre_edit_context(d) for d in fe_diffs]
    fe_ctx_h, fe_ctx_hm = _encode_hunks(enc, fe_ctx_texts, max_hunks=4)
    fe_h, fe_hm = _encode_hunks(enc, fe_diffs, max_hunks=6)
    fe_t = np.stack([extract_zero_truncation_diff_topology(d) for d in fe_diffs]).astype(np.float32)
    fe_ast = np.stack([extract_code_ast_telemetry(d) for d in fe_diffs]).astype(np.float32)
    fe_y = np.asarray([float(r["exec_fail"]) for r in oss_fe_rows], dtype=np.float32)
    fe_fit_idx = np.asarray([i for i, r in enumerate(oss_fe_rows) if str(r["app"]) not in oss_val_apps], dtype=int)
    fe_fit_pos = fe_fit_idx[fe_y[fe_fit_idx] >= 0.5]
    fe_fit_neg = fe_fit_idx[fe_y[fe_fit_idx] < 0.5]
    fe_val_idx = np.asarray([i for i, r in enumerate(oss_fe_rows) if str(r["app"]) in oss_val_apps], dtype=int)

    gf_rows = _load_jsonl(GF_JSONL)
    gf_ctx_h, gf_ctx_hm = _encode_hunks(enc, [r["starter_code"] for r in gf_rows], max_hunks=4)
    gf_act_h, gf_act_hm = _encode_hunks(enc, [r["diff"] for r in gf_rows], max_hunks=6)
    gf_t = np.stack([np.asarray(r["topo_24"], dtype=np.float32) for r in gf_rows]).astype(np.float32)
    gf_ast = np.stack([extract_code_ast_telemetry(r["diff"], current_code=r["starter_code"]) for r in gf_rows]).astype(np.float32)
    gf_y = np.asarray([float(r["exec_fail"]) for r in gf_rows], dtype=np.float32)
    gf_is_py = np.asarray([r["kind"] == "py" for r in gf_rows], dtype=bool)
    gf_tr_idx = np.asarray([i for i, r in enumerate(gf_rows) if r["split"] == "train"], dtype=int)
    gf_ood_idx = np.asarray([i for i, r in enumerate(gf_rows) if r["split"] == "ood"], dtype=int)

    gf_py_idx = gf_tr_idx[gf_is_py[gf_tr_idx]]
    gf_fe_idx = gf_tr_idx[~gf_is_py[gf_tr_idx]]
    gf_py_clean = gf_py_idx[gf_y[gf_py_idx] < 0.5]
    gf_py_bug = gf_py_idx[gf_y[gf_py_idx] >= 0.5]
    gf_fe_clean = gf_fe_idx[gf_y[gf_fe_idx] < 0.5]
    gf_fe_bug = gf_fe_idx[gf_y[gf_fe_idx] >= 0.5]

    gf_by_repo: dict[str, dict[str, list[int]]] = {}
    for idx in gf_tr_idx.tolist():
        bucket = "bad" if gf_y[idx] >= 0.5 else "good"
        gf_by_repo.setdefault(str(gf_rows[idx]["repo_id"]), {"good": [], "bad": []})[bucket].append(idx)
    gf_py_pairs = [(g, b) for rid, d in gf_by_repo.items() if rid.startswith("GF_PY") for g in d["good"] for b in d["bad"]]
    gf_fe_pairs = [(g, b) for rid, d in gf_by_repo.items() if rid.startswith("GF_FE") for g in d["good"] for b in d["bad"]]

    gf_ood = {
        "ctx_h": gf_ctx_h[gf_ood_idx], "ctx_hm": gf_ctx_hm[gf_ood_idx],
        "act_h": gf_act_h[gf_ood_idx], "act_hm": gf_act_hm[gf_ood_idx],
        "topo": gf_t[gf_ood_idx], "ast": gf_ast[gf_ood_idx],
        "y": gf_y[gf_ood_idx], "is_py": gf_is_py[gf_ood_idx],
    }

    print(
        f"[V3.3] Splits (strictly train-only nested Group-CV): "
        f"v28_py_ast_valid_pairs={len(v28_py_pairs)} v28_nonpy_pairs={len(v28_nonpy_pairs)} "
        f"fe_fit={len(fe_fit_idx)} fe_val={len(fe_val_idx)} "
        f"gf_py(n={len(gf_py_idx)},c={len(gf_py_clean)},b={len(gf_py_bug)},pairs={len(gf_py_pairs)}) "
        f"gf_fe(n={len(gf_fe_idx)},c={len(gf_fe_clean)},b={len(gf_fe_bug)},pairs={len(gf_fe_pairs)})",
        flush=True,
    )
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load frozen V3.1 into V3.3 architecture (zero-init code_context_* & code_ast_* -> exact parity!)
    base_ckpt = torch.load(BASE_V31_CKPT, map_location=device, weights_only=True)
    cfg_dict = dict(base_ckpt["config"])
    cfg_dict["enable_code_context_adapter"] = True
    cfg_dict["enable_code_ast_adapter"] = True
    cfg_dict["code_ast_dim"] = 24
    model = OmniWorldJEPAV3(OmniWorldV3Config(**cfg_dict)).to(device)
    missing, unexpected = model.load_state_dict(base_ckpt["state_dict"], strict=False)
    assert all(k.startswith(("code_context_", "code_ast_")) for k in missing) and not unexpected, (missing, unexpected)
    before_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()

    # Precompute frozen V3.1 logits & context inputs for fast strictly train-only nested Group-CV calibration
    with torch.no_grad():
        def _precomp(ch_np, chm_np, ah_np, ahm_np, tp_np):
            bl_parts, ev_parts, rd_parts, ci_parts = [], [], [], []
            for s in range(0, len(tp_np), 64):
                e = s + 64
                ch_t = torch.tensor(ch_np[s:e], device=device)
                chm_t = torch.tensor(chm_np[s:e], device=device)
                ah_t = torch.tensor(ah_np[s:e], device=device)
                ahm_t = torch.tensor(ahm_np[s:e], device=device)
                tp_t = torch.tensor(tp_np[s:e], device=device)
                bl = model.predict(
                    code=ch_t, code_hunk_mask=chm_t,
                    act_code=ah_t, act_hunk_mask=ahm_t, topo=tp_t,
                    event_modality="code",
                )["event_logit"].float()
                pooled_c = model.code_direct_pool(ah_t, hunk_mask=ahm_t)
                rd = model.code_direct_head(torch.cat([pooled_c, tp_t], dim=-1)).squeeze(-1).float()
                cf, af, cd, _ = model._compute_code_context_features_and_mask(
                    code=ch_t, code_hunk_mask=chm_t, act_code=ah_t, act_hunk_mask=ahm_t, pooled_c=pooled_c
                )
                bl_parts.append(bl)
                ev_parts.append(bl - rd)
                rd_parts.append(rd)
                ci_parts.append(torch.cat([cf, af, cd, tp_t], dim=-1).float())
            return torch.cat(bl_parts), torch.cat(ev_parts), torch.cat(rd_parts), torch.cat(ci_parts)

        gf_base_logit, gf_ev_only, gf_res_direct, gf_ctx_in = _precomp(gf_ctx_h, gf_ctx_hm, gf_act_h, gf_act_hm, gf_t)
        fe_base_logit, _, _, fe_ctx_in = _precomp(fe_ctx_h, fe_ctx_hm, fe_h, fe_hm, fe_t)
        v28_base_logit, _, _, v28_ctx_in = _precomp(v28_ctx_h, v28_ctx_hm, v28_tr_h, v28_tr_hm, v28_tr_tp)
        gf_ast_t = torch.tensor(gf_ast, device=device)
        gf_t_t = torch.tensor(gf_t, device=device)

    # Strictly train-only 4-fold Group-CV across ALL 8 Python greenfield train repos
    py_oof_logits, py_gs_folds = _run_py_4fold_group_cv_full(
        gf_rows, gf_py_idx, gf_base_logit, gf_ev_only, gf_res_direct, gf_ast_t, gf_t_t, gf_y,
        steps=args.py_steps, lr=args.py_lr, wd=args.py_wd, pos_weight=args.py_pos_weight,
        device=device, seed=args.seed,
    )
    py_dlt, py_db, py_eff_t, py_eff_b, py_chosen_nw, py_4fold_cv = _auto_fit_platt_on_oof(
        py_oof_logits, gf_y[gf_py_idx], model.event_log_temps["code"], model.event_logit_bias["code"],
        target_oof_fpr=args.target_oof_fpr,
    )
    py_4fold_cv["n_train_py_repos"] = 8
    py_4fold_cv["gate_strength_folds"] = py_gs_folds
    py_4fold_cv["falsified_top2_lora_r8_py_oof_auc"] = 0.4971
    print(f"[V3.3 Train 4-Fold PY Group-CV Auto-Cal] { {k: v for k, v in py_4fold_cv.items() if k != 'sweep'} }", flush=True)

    # Strictly train-only 4-fold LORO Group-CV across ALL 4 Frontend greenfield train repos
    fe_oof_logits = _run_fe_4fold_loro_cv(
        gf_rows, gf_fe_idx, gf_base_logit, gf_ctx_in, gf_y,
        fe_base_logit, fe_ctx_in, fe_fit_pos, fe_fit_neg, fe_y,
        v28_base_logit, v28_ctx_in, v28_nonpy_pairs,
        steps=args.fe_steps, lr=args.fe_lr, wd=args.fe_wd, pos_weight=args.fe_pos_weight,
        device=device, seed=args.seed,
    )
    fe_dlt, fe_db, fe_eff_t, fe_eff_b, fe_chosen_nw, fe_4fold_cv = _auto_fit_platt_on_oof(
        fe_oof_logits, gf_y[gf_fe_idx], model.event_log_temps["code"], model.event_logit_bias["code"],
        target_oof_fpr=args.target_oof_fpr,
    )
    fe_4fold_cv["n_train_fe_repos"] = 4
    print(f"[V3.3 Train 4-Fold FE LORO-CV Auto-Cal] { {k: v for k, v in fe_4fold_cv.items() if k != 'sweep'} }", flush=True)

    before_metrics = _evaluate_all(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st, gf_ood=gf_ood,
    )
    print(
        f"[V3.3 Baseline V3.1] S1={before_metrics['s1_sealed_11']['acc']} M6+L1={before_metrics['macro_6_plus_l1']} "
        f"GF_OOD_AUC={before_metrics['greenfield_ood_with_ctx']['roc_auc']} "
        f"(PY={before_metrics['greenfield_ood_py']['roc_auc']} FPR={before_metrics['greenfield_ood_py']['fpr_at_0_72']}, "
        f"FE={before_metrics['greenfield_ood_fe']['roc_auc']} FPR={before_metrics['greenfield_ood_fe']['fpr_at_0_72']})",
        flush=True,
    )

    assert model.code_ast_head is not None and model.code_ast_gate is not None
    assert model.code_ast_gate_strength is not None
    assert model.code_ast_log_temp is not None and model.code_ast_logit_bias is not None
    assert model.code_context_head is not None
    assert model.code_context_log_temp is not None and model.code_context_logit_bias is not None

    # =========================================================================
    # Stage A: Decoupled Python AST-24 Structural Branch
    # =========================================================================
    for p in model.parameters():
        p.requires_grad_(False)
    py_mods = [model.code_ast_head, model.code_ast_gate]
    for mod in py_mods:
        for p in mod.parameters():
            p.requires_grad_(True)
    model.code_ast_gate_strength.requires_grad_(True)
    py_params = [p for mod in py_mods for p in mod.parameters()] + [model.code_ast_gate_strength]
    n_py_params = sum(p.numel() for p in py_params)

    opt_py = torch.optim.AdamW([
        {"params": list(model.code_ast_head.parameters()), "lr": args.py_lr, "weight_decay": args.py_wd},
        {"params": list(model.code_ast_gate.parameters()), "lr": args.py_lr, "weight_decay": args.py_wd},
        {"params": [model.code_ast_gate_strength], "lr": 1.5e-2, "weight_decay": 0.0},
    ])
    sched_py = torch.optim.lr_scheduler.CosineAnnealingLR(opt_py, T_max=args.py_steps, eta_min=args.py_lr * 0.05)
    py_pw = torch.tensor(float(args.py_pos_weight), device=device)

    model.eval()
    for mod in py_mods:
        mod.train()
    py_losses: list[float] = []
    for st in range(args.py_steps):
        opt_py.zero_grad(set_to_none=True)
        gi = np.concatenate([rng.choice(gf_py_clean, size=16, replace=True), rng.choice(gf_py_bug, size=16, replace=True)])
        lg_gf = model.predict(
            code=torch.tensor(gf_ctx_h[gi], device=device),
            code_hunk_mask=torch.tensor(gf_ctx_hm[gi], device=device),
            act_code=torch.tensor(gf_act_h[gi], device=device),
            act_hunk_mask=torch.tensor(gf_act_hm[gi], device=device),
            topo=torch.tensor(gf_t[gi], device=device),
            code_ast=torch.tensor(gf_ast[gi], device=device),
            event_modality="code",
        )["event_logit"].float()
        bce_gf = F.binary_cross_entropy_with_logits(lg_gf, torch.tensor(gf_y[gi], device=device), pos_weight=py_pw)

        pi = rng.choice(len(gf_py_pairs), size=24, replace=True)
        gg = [gf_py_pairs[j][0] for j in pi]
        gb = [gf_py_pairs[j][1] for j in pi]
        lg_g = model.predict(
            code=torch.tensor(gf_ctx_h[gg], device=device), code_hunk_mask=torch.tensor(gf_ctx_hm[gg], device=device),
            act_code=torch.tensor(gf_act_h[gg], device=device), act_hunk_mask=torch.tensor(gf_act_hm[gg], device=device),
            topo=torch.tensor(gf_t[gg], device=device), code_ast=torch.tensor(gf_ast[gg], device=device),
            event_modality="code",
        )["event_logit"].float()
        lg_b = model.predict(
            code=torch.tensor(gf_ctx_h[gb], device=device), code_hunk_mask=torch.tensor(gf_ctx_hm[gb], device=device),
            act_code=torch.tensor(gf_act_h[gb], device=device), act_hunk_mask=torch.tensor(gf_act_hm[gb], device=device),
            topo=torch.tensor(gf_t[gb], device=device), code_ast=torch.tensor(gf_ast[gb], device=device),
            event_modality="code",
        )["event_logit"].float()
        rk_gf = F.softplus(1.2 - (lg_b - lg_g)).mean()

        loss = bce_gf + 0.45 * rk_gf
        if v28_py_pairs and args.py_w_v28 > 0.0:
            vi = rng.choice(len(v28_py_pairs), size=8, replace=True)
            vg = [v28_py_pairs[j][0] for j in vi]
            vb = [v28_py_pairs[j][1] for j in vi]
            lv_g = model.predict(
                code=torch.tensor(v28_ctx_h[vg], device=device), code_hunk_mask=torch.tensor(v28_ctx_hm[vg], device=device),
                act_code=torch.tensor(v28_tr_h[vg], device=device), act_hunk_mask=torch.tensor(v28_tr_hm[vg], device=device),
                topo=torch.tensor(v28_tr_tp[vg], device=device), code_ast=torch.tensor(v28_tr_ast[vg], device=device),
                event_modality="code",
            )["event_logit"].float()
            lv_b = model.predict(
                code=torch.tensor(v28_ctx_h[vb], device=device), code_hunk_mask=torch.tensor(v28_ctx_hm[vb], device=device),
                act_code=torch.tensor(v28_tr_h[vb], device=device), act_hunk_mask=torch.tensor(v28_tr_hm[vb], device=device),
                topo=torch.tensor(v28_tr_tp[vb], device=device), code_ast=torch.tensor(v28_tr_ast[vb], device=device),
                event_modality="code",
            )["event_logit"].float()
            bce_v = 0.5 * (
                F.binary_cross_entropy_with_logits(lv_g, torch.zeros_like(lv_g))
                + F.binary_cross_entropy_with_logits(lv_b, torch.ones_like(lv_b))
            )
            rk_v = F.softplus(1.0 - (lv_b - lv_g)).mean()
            loss = loss + args.py_w_v28 * (bce_v + 0.4 * rk_v)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(py_params, 2.0)
        opt_py.step()
        sched_py.step()
        py_losses.append(float(loss.item()))
        if (st + 1) in (1, 130, args.py_steps):
            gs_now = float(torch.tanh(model.code_ast_gate_strength).item())
            print(f"  [Stage A PY step {st+1:03d}/{args.py_steps}] loss={np.mean(py_losses[-20:]):.4f} gate_strength={gs_now:.3f}", flush=True)

    # Install strictly train-only 4-fold Group-CV auto-calibrated Platt parameters for Python AST adapter
    with torch.no_grad():
        model.code_ast_log_temp.fill_(py_dlt)
        model.code_ast_logit_bias.fill_(py_db)
    print(f"  [Stage A PY Nested-OOF Cal] nw={py_chosen_nw} dlt={py_dlt} db={py_db} -> eff_T={py_eff_t} eff_bias={py_eff_b}", flush=True)

    # =========================================================================
    # Stage B: Decoupled Frontend / Non-Python Semantic Context Branch
    # =========================================================================
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.code_context_head.parameters():
        p.requires_grad_(True)
    n_fe_params = sum(p.numel() for p in model.code_context_head.parameters())

    opt_fe = torch.optim.AdamW(model.code_context_head.parameters(), lr=args.fe_lr, weight_decay=args.fe_wd)
    sched_fe = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fe, T_max=args.fe_steps, eta_min=args.fe_lr * 0.05)
    fe_pw = torch.tensor(float(args.fe_pos_weight), device=device)

    model.eval()
    model.code_context_head.train()
    fe_losses: list[float] = []
    for st in range(args.fe_steps):
        opt_fe.zero_grad(set_to_none=True)
        gi = np.concatenate([rng.choice(gf_fe_clean, size=16, replace=True), rng.choice(gf_fe_bug, size=16, replace=True)])
        lg_gf = model.predict(
            code=torch.tensor(gf_ctx_h[gi], device=device), code_hunk_mask=torch.tensor(gf_ctx_hm[gi], device=device),
            act_code=torch.tensor(gf_act_h[gi], device=device), act_hunk_mask=torch.tensor(gf_act_hm[gi], device=device),
            topo=torch.tensor(gf_t[gi], device=device), code_ast=torch.tensor(gf_ast[gi], device=device),
            event_modality="code",
        )["event_logit"].float()
        bce_gf = F.binary_cross_entropy_with_logits(lg_gf, torch.tensor(gf_y[gi], device=device), pos_weight=fe_pw)

        pi = rng.choice(len(gf_fe_pairs), size=24, replace=True)
        gg = [gf_fe_pairs[j][0] for j in pi]
        gb = [gf_fe_pairs[j][1] for j in pi]
        lg_g = model.predict(
            code=torch.tensor(gf_ctx_h[gg], device=device), code_hunk_mask=torch.tensor(gf_ctx_hm[gg], device=device),
            act_code=torch.tensor(gf_act_h[gg], device=device), act_hunk_mask=torch.tensor(gf_act_hm[gg], device=device),
            topo=torch.tensor(gf_t[gg], device=device), code_ast=torch.tensor(gf_ast[gg], device=device),
            event_modality="code",
        )["event_logit"].float()
        lg_b = model.predict(
            code=torch.tensor(gf_ctx_h[gb], device=device), code_hunk_mask=torch.tensor(gf_ctx_hm[gb], device=device),
            act_code=torch.tensor(gf_act_h[gb], device=device), act_hunk_mask=torch.tensor(gf_act_hm[gb], device=device),
            topo=torch.tensor(gf_t[gb], device=device), code_ast=torch.tensor(gf_ast[gb], device=device),
            event_modality="code",
        )["event_logit"].float()
        rk_gf = F.softplus(1.5 - (lg_b - lg_g)).mean()

        fi = np.concatenate([rng.choice(fe_fit_pos, size=8, replace=True), rng.choice(fe_fit_neg, size=8, replace=True)])
        lf = model.predict(
            code=torch.tensor(fe_ctx_h[fi], device=device), code_hunk_mask=torch.tensor(fe_ctx_hm[fi], device=device),
            act_code=torch.tensor(fe_h[fi], device=device), act_hunk_mask=torch.tensor(fe_hm[fi], device=device),
            topo=torch.tensor(fe_t[fi], device=device), code_ast=torch.tensor(fe_ast[fi], device=device),
            event_modality="code",
        )["event_logit"].float()
        bce_fe = F.binary_cross_entropy_with_logits(lf, torch.tensor(fe_y[fi], device=device))

        loss = 0.72 * bce_gf + 0.28 * bce_fe + 0.45 * rk_gf
        if v28_nonpy_pairs:
            vi = rng.choice(len(v28_nonpy_pairs), size=8, replace=True)
            vg = [v28_nonpy_pairs[j][0] for j in vi]
            vb = [v28_nonpy_pairs[j][1] for j in vi]
            lv_g = model.predict(
                code=torch.tensor(v28_ctx_h[vg], device=device), code_hunk_mask=torch.tensor(v28_ctx_hm[vg], device=device),
                act_code=torch.tensor(v28_tr_h[vg], device=device), act_hunk_mask=torch.tensor(v28_tr_hm[vg], device=device),
                topo=torch.tensor(v28_tr_tp[vg], device=device), code_ast=torch.tensor(v28_tr_ast[vg], device=device),
                event_modality="code",
            )["event_logit"].float()
            lv_b = model.predict(
                code=torch.tensor(v28_ctx_h[vb], device=device), code_hunk_mask=torch.tensor(v28_ctx_hm[vb], device=device),
                act_code=torch.tensor(v28_tr_h[vb], device=device), act_hunk_mask=torch.tensor(v28_tr_hm[vb], device=device),
                topo=torch.tensor(v28_tr_tp[vb], device=device), code_ast=torch.tensor(v28_tr_ast[vb], device=device),
                event_modality="code",
            )["event_logit"].float()
            bce_nv = 0.5 * (
                F.binary_cross_entropy_with_logits(lv_g, torch.zeros_like(lv_g))
                + F.binary_cross_entropy_with_logits(lv_b, torch.ones_like(lv_b))
            )
            loss = loss + 0.15 * bce_nv

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.code_context_head.parameters(), 2.0)
        opt_fe.step()
        sched_fe.step()
        fe_losses.append(float(loss.item()))
        if (st + 1) in (1, 120, args.fe_steps):
            print(f"  [Stage B FE step {st+1:03d}/{args.fe_steps}] loss={np.mean(fe_losses[-20:]):.4f}", flush=True)

    # Install strictly train-only 4-fold LORO Group-CV auto-calibrated Platt parameters for FE semantic context adapter
    model.eval()
    with torch.no_grad():
        model.code_context_log_temp.fill_(fe_dlt)
        model.code_context_logit_bias.fill_(fe_db)
    print(f"  [Stage B FE Nested-OOF Cal] nw={fe_chosen_nw} dlt={fe_dlt} db={fe_db} -> eff_T={fe_eff_t} eff_bias={fe_eff_b}", flush=True)

    after_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    drift = _max_non_adapter_drift(before_sd, after_sd)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    n_trainable = n_py_params + n_fe_params + 4

    after_metrics = _evaluate_all(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st, gf_ood=gf_ood,
    )

    gf_after = after_metrics["greenfield_ood_with_ctx"]
    py_after = after_metrics["greenfield_ood_py"]
    fe_after = after_metrics["greenfield_ood_fe"]
    gates = {
        "gate_zero_non_code_drift": bool(drift <= 1e-6),
        "gate_s1_sealed11": bool(after_metrics["s1_sealed_11"]["acc"] >= 0.9080),
        "gate_s2_m4c2_l1": bool(after_metrics["s2_m4c2_24"]["plus_l1_acc"] >= 0.8333),
        "gate_s3_m1_cf120_l1": bool(after_metrics["s3_m1_cf120"]["plus_l1_acc"] >= 0.8917),
        "gate_code_4repo": bool(after_metrics["code_4repo_7761_auc"] >= before_metrics["code_4repo_7761_auc"] - 0.005),
        "gate_dom_quad_plan": bool(
            after_metrics["s4_oss_dom_13"]["roc_auc"] >= 0.9650
            and after_metrics["s5_quad_h1"]["quad_all4_auc"] >= 0.9850
            and after_metrics["s6_forward_h2"]["rate"] == 1.0
        ),
        "gate_macro6_l1": bool(after_metrics["macro_6_plus_l1"] >= 0.9315),
        "gate_health": bool(after_metrics["r_eff"] >= 12.0 and peak_vram_mib < 8192.0),
        "gate_greenfield_ood_all": bool(
            gf_after["roc_auc"] >= 0.72
            and gf_after["fpr_at_0_72"] <= 0.17
            and gf_after["ece"] <= 0.35
        ),
        "gate_greenfield_ood_py_and_fe": bool(
            py_after["roc_auc"] >= 0.65
            and py_after["fpr_at_0_72"] <= 0.17
            and fe_after["roc_auc"] >= 0.88
            and fe_after["fpr_at_0_72"] <= 0.17
            and fe_after["tpr_at_0_72"] >= 0.30
        ),
    }
    promoted = all(gates.values()) and not args.dry_run
    run_id = uuid.uuid4().hex[:12]

    calib_info = {
        "method": "train_only_nested_group_cv_auto_fpr",
        "target_oof_fpr": float(args.target_oof_fpr),
        "py_ast_adapter": {
            "delta_log_temp": py_dlt,
            "delta_bias": py_db,
            "effective_temperature": py_eff_t,
            "effective_bias": py_eff_b,
            "gate_strength": round(float(torch.tanh(model.code_ast_gate_strength).item()), 4),
            "cal_neg_weight": float(py_chosen_nw),
            "n_oof_rows": int(len(gf_py_idx)),
            "n_oof_repos": 8,
        },
        "fe_semantic_context_adapter": {
            "delta_log_temp": fe_dlt,
            "delta_bias": fe_db,
            "effective_temperature": fe_eff_t,
            "effective_bias": fe_eff_b,
            "cal_neg_weight": float(fe_chosen_nw),
            "n_oof_rows": int(len(gf_fe_idx)),
            "n_oof_repos": 4,
        },
    }

    if promoted:
        fd = _acquire_lock(LOCK_FILE)
        try:
            tmp_ckpt = OUT_CKPT.parent / f".{OUT_CKPT.name}.{run_id}.tmp"
            extra = dict(base_ckpt.get("extra") or {})
            extra.update({
                "version": "v3.3_ast_ctx_cal",
                "run_id": run_id,
                "base_ckpt": BASE_V31_CKPT.name,
                "l1_fusion": "noisy_or",
                "context_adapter_gating": "has_ctx_distinct_code_gt_1e-4_with_decoupled_py_ast24",
                "v33_calibration": calib_info,
                "trainable_params": n_trainable,
                "max_abs_non_code_drift": drift,
            })
            model.save_checkpoint(tmp_ckpt, extra=extra)
            os.replace(tmp_ckpt, OUT_CKPT)
        finally:
            _release_lock(fd, LOCK_FILE)
        print(f"[V3.3] PROMOTED {OUT_CKPT.name} (run_id={run_id}, {OUT_CKPT.stat().st_size/(1024*1024):.2f} MiB)", flush=True)
    else:
        print(f"[V3.3] NOT PROMOTED (gates={sum(gates.values())}/{len(gates)}): {gates}", flush=True)

    report = {
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "promoted": promoted,
        "args": vars(args),
        "base_checkpoint": str(BASE_V31_CKPT.relative_to(REPO_ROOT)),
        "output_checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)) if promoted else None,
        "trainable_params": n_trainable,
        "n_py_ast_params": n_py_params,
        "n_fe_ctx_params": n_fe_params,
        "max_abs_non_code_drift": drift,
        "peak_vram_mib": peak_vram_mib,
        "train_py_4fold_group_cv": py_4fold_cv,
        "train_fe_4fold_loro_cv": fe_4fold_cv,
        "calibration": calib_info,
        "gates": gates,
        "before_v31": before_metrics,
        "after_v33": after_metrics,
    }
    _atomic_write_json(OUT_JSON, report)
    print(json.dumps({
        "promoted": promoted,
        "gates_passed": f"{sum(gates.values())}/{len(gates)}",
        "gates": gates,
        "train_py_4fold_group_cv": {k: v for k, v in py_4fold_cv.items() if k != "sweep"},
        "train_fe_4fold_loro_cv": {k: v for k, v in fe_4fold_cv.items() if k != "sweep"},
        "calib": calib_info,
        "before_m6_l1": before_metrics["macro_6_plus_l1"],
        "after_m6_l1": after_metrics["macro_6_plus_l1"],
        "after_gf_all": gf_after,
        "after_gf_py": py_after,
        "after_gf_fe": fe_after,
        "after_gf_noctx": after_metrics["greenfield_ood_no_ctx"],
        "drift": drift,
        "elapsed_sec": report["elapsed_sec"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
