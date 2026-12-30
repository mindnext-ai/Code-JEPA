"""V3.4 Two-Stage Multi-File Delta-AST-48 (Python + FE/JS/TS) & Semantic Context Adapter training.

Initializes cleanly from promoted `data/code_jepa_v31_omni.pt` with
`enable_code_context_adapter=True, enable_code_ast_adapter=True, code_ast_dim=48,
enable_code_fe_ast_adapter=True` (zero-init -> bit-for-bit V3.1 parity at step 0).
Every V3.1 parameter stays 100% frozen (`max_abs_non_code_drift == 0.0`).

Stage A: Python multi-file Delta-AST-24 (`ast[:, :24]`) + smooth `tanh` gate on ALL 12
         Python train repos (8 V3.2 single-file + 4 V3.4 3-file) + AST-valid `v28_py_pairs`.
         Strictly train-only 4-fold stratified Group-CV -> unweighted Platt auto-cal
         (`--target-oof-fpr 0.125`, zero OOD peeking).
Stage B: Frontend/JS/TS semantic context (`code_context_head`) + FE/JS/TS structural AST-24
         (`code_fe_ast_head`, `ast[:, 24:48]`) on ALL 8 FE/JS train repos (4 V3.2 + 4 V3.4
         3-file) + `fe_fit` + `v28_nonpy_pairs`.
         Strictly train-only 4-fold stratified Group-CV -> unweighted Platt auto-cal
         (`--target-oof-fpr 0.125`, zero OOD peeking).

Evaluates ONCE on:
  1. `S1-S6` + `code_4repo` (`Macro-6+L1 >= 0.9315`, `drift == 0.0`)
  2. `V3.2` single-file greenfield OOD (`4` unseen repos, `n=44`)
  3. `V3.4` multi-file full-stack OOD (`4` unseen 3-file repos)
  4. Strictly held-out `72` real archived live LLM candidates (`data/v33_live_showdown_candidates.jsonl`),
     comparing `V3.1 / V3.2 / V3.3 / V3.4` side-by-side (`0` paid APIs).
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
    extract_code_delta_ast_telemetry,
    extract_zero_truncation_diff_topology,
)
from jepa_world_model.v27_world_model import evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import (  # noqa: E402
    OmniWorldJEPAV3,
    OmniWorldV3BeamPlanner,
    OmniWorldV3Config,
    score_with_orthogonal_l1,
)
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
from train_v32_context_code_adapter import _extract_pre_edit_context  # noqa: E402
from train_v33_ast_context_adapter import _auto_fit_platt_on_oof, _score_greenfield  # noqa: E402

BASE_V31_CKPT = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"
V30E_FEAT_JSONL = REPO_ROOT / "data" / "v30e_clean_feature_dom_corpus.jsonl"
GF_JSONL = REPO_ROOT / "data" / "v32_greenfield_exec_corpus.jsonl"
MF_JSONL = REPO_ROOT / "data" / "v34_multifile_fullstack_exec_corpus.jsonl"
LIVE72_JSONL = REPO_ROOT / "data" / "v33_live_showdown_candidates.jsonl"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v34_omni.pt"
LOCK_FILE = REPO_ROOT / "data" / ".v34_publish.lock"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v34_delta_ast_multifile_report.json"


def _max_non_adapter_drift(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> float:
    mx = 0.0
    for k, v0 in before.items():
        if k.startswith(("code_context_", "code_ast_", "code_fe_ast_")):
            continue
        if k not in after:
            continue
        diff = float((v0.float() - after[k].float()).abs().max().item())
        if diff > mx:
            mx = diff
    return mx


def _make_stratified_4folds(rows: list[dict[str, Any]], idx: np.ndarray) -> list[set[str]]:
    """Stratify single-file (GF_*) and multi-file (MF_*) train repos evenly across 4 folds."""
    u_repos = sorted({str(rows[i]["repo_id"]) for i in idx})
    mf = [r for r in u_repos if r.startswith("MF_")]
    gf = [r for r in u_repos if not r.startswith("MF_")]
    folds: list[set[str]] = [set() for _ in range(4)]
    for k, r in enumerate(gf):
        folds[k % 4].add(r)
    for k, r in enumerate(mf):
        folds[k % 4].add(r)
    return folds


def _run_py_4fold_group_cv(
    rows: list[dict[str, Any]],
    py_idx: np.ndarray,
    ev_head_only: torch.Tensor,
    res_direct: torch.Tensor,
    py_ast_t: torch.Tensor,
    topo_t: torch.Tensor,
    y_all: np.ndarray,
    *,
    steps: int,
    lr: float,
    wd: float,
    pos_weight: float,
    device: torch.device,
    seed: int = 2027,
) -> tuple[np.ndarray, list[float], list[list[str]]]:
    folds = _make_stratified_4folds(rows, py_idx)
    repos = np.asarray([str(rows[i]["repo_id"]) for i in py_idx])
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
            by_r.setdefault(str(rows[j]["repo_id"]), {0: [], 1: []})[int(y_all[j])].append(int(j))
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
            gi = torch.cat([py_ast_t[ix], topo_t[ix, :7]], dim=-1)
            g_scale = 1.0 - torch.sigmoid(gate(gi)).squeeze(-1) * torch.tanh(gs_p)
            return g_scale * (ev_head_only[ix] + res_direct[ix]) + head(py_ast_t[ix]).squeeze(-1)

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

    return oof_raw, gs_folds, [sorted(f) for f in folds]


def _run_fe_4fold_group_cv(
    rows: list[dict[str, Any]],
    fe_idx: np.ndarray,
    tr_base_logit: torch.Tensor,
    tr_ctx_in: torch.Tensor,
    tr_fe_ast_t: torch.Tensor,
    tr_y: np.ndarray,
    oss_base_logit: torch.Tensor,
    oss_ctx_in: torch.Tensor,
    oss_fe_ast_t: torch.Tensor,
    oss_fit_pos: np.ndarray,
    oss_fit_neg: np.ndarray,
    oss_y: np.ndarray,
    v28_base_logit: torch.Tensor,
    v28_ctx_in: torch.Tensor,
    v28_fe_ast_t: torch.Tensor,
    v28_nonpy_pairs: list[tuple[int, int]],
    *,
    steps: int,
    lr: float,
    wd: float,
    pos_weight: float,
    device: torch.device,
    seed: int = 2027,
) -> tuple[np.ndarray, list[list[str]]]:
    folds = _make_stratified_4folds(rows, fe_idx)
    repos = np.asarray([str(rows[i]["repo_id"]) for i in fe_idx])
    oof_raw = np.zeros(len(fe_idx), dtype=np.float32)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pw = torch.tensor(float(pos_weight), device=device)

    for vs in folds:
        vm = np.asarray([r in vs for r in repos])
        fi, vi = fe_idx[~vm], fe_idx[vm]
        f_clean, f_bug = fi[tr_y[fi] < 0.5], fi[tr_y[fi] >= 0.5]
        by_r: dict[str, dict[int, list[int]]] = {}
        for j in fi:
            by_r.setdefault(str(rows[j]["repo_id"]), {0: [], 1: []})[int(tr_y[j])].append(int(j))
        pairs = [(g, b) for d in by_r.values() for g in d[0] for b in d[1]]

        chead = nn.Sequential(
            nn.LayerNorm(tr_ctx_in.shape[-1]),
            nn.Dropout(0.30),
            nn.Linear(tr_ctx_in.shape[-1], 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        ).to(device)
        fhead = nn.Sequential(nn.LayerNorm(24), nn.Dropout(0.15), nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 1)).to(device)
        nn.init.zeros_(chead[-1].weight)
        nn.init.zeros_(chead[-1].bias)
        nn.init.zeros_(fhead[-1].weight)
        nn.init.zeros_(fhead[-1].bias)
        params = list(chead.parameters()) + list(fhead.parameters())
        opt = torch.optim.AdamW([
            {"params": chead.parameters(), "lr": lr, "weight_decay": wd},
            {"params": fhead.parameters(), "lr": lr * 5.0, "weight_decay": 5e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

        def _fwd(bl: torch.Tensor, ci: torch.Tensor, fa: torch.Tensor, ix: np.ndarray | list[int]) -> torch.Tensor:
            active = (fa[ix, 0] > 0.5).float()
            return bl[ix] + chead(ci[ix]).squeeze(-1) + active * fhead(fa[ix]).squeeze(-1)

        for _ in range(steps):
            chead.train()
            fhead.train()
            opt.zero_grad(set_to_none=True)
            bi = np.concatenate([rng.choice(f_clean, size=16, replace=True), rng.choice(f_bug, size=16, replace=True)])
            bce_gf = F.binary_cross_entropy_with_logits(_fwd(tr_base_logit, tr_ctx_in, tr_fe_ast_t, bi), torch.tensor(tr_y[bi], device=device), pos_weight=pw)
            pi = rng.choice(len(pairs), size=24, replace=True)
            gg = [pairs[j][0] for j in pi]
            gb = [pairs[j][1] for j in pi]
            rk_gf = F.softplus(1.5 - (_fwd(tr_base_logit, tr_ctx_in, tr_fe_ast_t, gb) - _fwd(tr_base_logit, tr_ctx_in, tr_fe_ast_t, gg))).mean()
            f_i = np.concatenate([rng.choice(oss_fit_pos, size=8, replace=True), rng.choice(oss_fit_neg, size=8, replace=True)])
            bce_fe = F.binary_cross_entropy_with_logits(_fwd(oss_base_logit, oss_ctx_in, oss_fe_ast_t, f_i), torch.tensor(oss_y[f_i], device=device))
            loss = 0.72 * bce_gf + 0.28 * bce_fe + 0.45 * rk_gf
            if v28_nonpy_pairs:
                vi_p = rng.choice(len(v28_nonpy_pairs), size=8, replace=True)
                vg = [v28_nonpy_pairs[j][0] for j in vi_p]
                vb = [v28_nonpy_pairs[j][1] for j in vi_p]
                lv_g = _fwd(v28_base_logit, v28_ctx_in, v28_fe_ast_t, vg)
                lv_b = _fwd(v28_base_logit, v28_ctx_in, v28_fe_ast_t, vb)
                bce_nv = 0.5 * (
                    F.binary_cross_entropy_with_logits(lv_g, torch.zeros_like(lv_g))
                    + F.binary_cross_entropy_with_logits(lv_b, torch.ones_like(lv_b))
                )
                loss = loss + 0.15 * bce_nv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
        chead.eval()
        fhead.eval()
        with torch.no_grad():
            oof_raw[vm] = _fwd(tr_base_logit, tr_ctx_in, tr_fe_ast_t, vi).cpu().numpy()

    return oof_raw, [sorted(f) for f in folds]


@torch.no_grad()
def _score_live72(
    model: OmniWorldJEPAV3,
    live_rows: list[dict[str, Any]],
    l_ctx_h: np.ndarray,
    l_ctx_hm: np.ndarray,
    l_act_h: np.ndarray,
    l_act_hm: np.ndarray,
    l_topo: np.ndarray,
    l_ast: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Strictly held-out zero-API offline re-scoring of the 72 archived live LLM candidates."""
    y_fail = np.asarray([0 if r["pass"] else 1 for r in live_rows], dtype=np.float32)
    is_py = np.asarray([r["kind"] == "py" for r in live_rows], dtype=bool)
    co_risks = np.zeros(len(live_rows), dtype=np.float64)
    dom_risks = np.zeros(len(live_rows), dtype=np.float64)

    for i in range(len(live_rows)):
        r = live_rows[i]
        ch = torch.tensor(l_ctx_h[i : i + 1], device=device)
        chm = torch.tensor(l_ctx_hm[i : i + 1], device=device)
        ah = torch.tensor(l_act_h[i : i + 1], device=device)
        ahm = torch.tensor(l_act_hm[i : i + 1], device=device)
        tp = torch.tensor(l_topo[i : i + 1], device=device)
        av = torch.tensor(l_ast[i : i + 1], device=device)
        o_co = model.predict(code=ch, code_hunk_mask=chm, act_code=ah, act_hunk_mask=ahm, topo=tp, code_ast=av, event_modality="code")
        co_risks[i] = float(score_with_orthogonal_l1(float(o_co["event_risk"].item()), r["diff"])["combined_risk"])
        if r.get("dom_0") is not None:
            dom_t = torch.tensor(np.asarray(r["dom_0"], dtype=np.float32)[None, :], device=device)
            o_d = model.predict(code=ch, code_hunk_mask=chm, dom=dom_t, act_code=ah, act_hunk_mask=ahm, topo=tp, code_ast=av, event_modality="dom")
            dom_risks[i] = float(score_with_orthogonal_l1(float(o_d["event_risk"].item()), r["diff"])["combined_risk"])
        else:
            dom_risks[i] = co_risks[i]

    def _stats(mask: np.ndarray, sc: np.ndarray) -> dict[str, Any]:
        yy = y_fail[mask]
        ss = sc[mask]
        yi = (yy >= 0.5).astype(int)
        return {
            "n_candidates": int(len(yy)),
            "n_pass": int((yi == 0).sum()),
            "n_fail": int((yi == 1).sum()),
            "roc_auc": round(float(roc_auc_score(yi, ss)), 4) if len(set(yi.tolist())) == 2 else 0.0,
            "acc_at_0_5": round(float(np.mean((ss >= 0.5) == (yi == 1))), 4),
            "tpr_at_0_72": round(float(np.mean(ss[yi == 1] >= 0.72)), 4),
            "fpr_at_0_72": round(float(np.mean(ss[yi == 0] >= 0.72)), 4),
            "ece": _compute_ece(ss, yy),
            "mean_risk_pass": round(float(ss[yi == 0].mean()), 4),
            "mean_risk_fail": round(float(ss[yi == 1].mean()), 4),
        }

    # Best-of-3 across the 24 (model, task) groups
    groups: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(live_rows):
        groups.setdefault((r["model"], r["id"]), []).append(i)
    bo3_dom = sum(1 for idxs in groups.values() if live_rows[min(idxs, key=lambda j: (dom_risks[j], live_rows[j]["ck"]))]["pass"]) / max(1, len(groups))
    bo3_co = sum(1 for idxs in groups.values() if live_rows[min(idxs, key=lambda j: (co_risks[j], live_rows[j]["ck"]))]["pass"]) / max(1, len(groups))

    all_m = np.ones(len(live_rows), dtype=bool)
    return {
        "overall_dom_mode": _stats(all_m, dom_risks),
        "overall_code_only_mode": _stats(all_m, co_risks),
        "python_only": _stats(is_py, co_risks),
        "html_code_only_no_dom": _stats(~is_py, co_risks),
        "html_dom_probed": _stats(~is_py, dom_risks),
        "best_of_3_dom": round(float(bo3_dom), 4),
        "best_of_3_code_only": round(float(bo3_co), 4),
    }


@torch.no_grad()
def _evaluate_s1_s6(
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
    return {
        "s1_sealed_11": {"acc": s1_acc, "auc": _pair_auc(s1_f, s1_r), "plus_l1_acc": s1_l1_acc},
        "s2_m4c2_24": {"acc": s2_acc, "auc": _pair_auc(s2_g, s2_b), "plus_l1_acc": s2_l1_acc},
        "s3_m1_cf120": {"acc": s3_acc, "auc": _pair_auc(s3_a, s3_b), "plus_l1_acc": s3_l1_acc},
        "s4_oss_dom_13": {"roc_auc": s4_auc, "plus_l1_roc_auc": s4_l1_auc},
        "s5_quad_h1": {"quad_all4_auc": s5_q_auc, "ece": _compute_ece(r_s5_q, s5["y"])},
        "s6_forward_h2": {"quad_safe_h2": f"{s6_ok}/{len(s6['apps'])}", "rate": s6_rate},
        "code_4repo_7761_auc": code_auc,
        "r_eff": r_eff,
        "macro_4_neural": round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc])), 4),
        "macro_4_plus_l1": round(float(np.mean([s1_l1_acc, s2_l1_acc, s3_l1_acc, s4_l1_auc])), 4),
        "macro_6_neural": round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc, s5_q_auc, s6_rate])), 4),
        "macro_6_plus_l1": round(float(np.mean([s1_l1_acc, s2_l1_acc, s3_l1_acc, s4_l1_auc, s5_q_auc, s6_rate])), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--py-steps", type=int, default=260)
    parser.add_argument("--py-lr", type=float, default=3e-3)
    parser.add_argument("--py-wd", type=float, default=1e-1)
    parser.add_argument("--py-pos-weight", type=float, default=0.65)
    parser.add_argument("--py-w-v28", type=float, default=0.0)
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

    print(f"[V3.4 Delta-AST-48] Loading UniXcoder & datasets on {device} (target_oof_fpr={args.target_oof_fpr}) ...", flush=True)
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device)

    # --- S1-S6 Eval Suites ---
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
        m1_by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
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
    s6_apps = []
    for app in sorted({h1_rows[i]["app"] for i in h1_ood}):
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

    # --- Training sources: V28 + OSS FE + V3.2 GF + V3.4 MF ---
    v28_tr_rows = _load_jsonl(V28_TRAIN_JSONL)
    v28_tr_diffs = [_canonicalize_diff(r["diff"]) for r in v28_tr_rows]
    v28_ctx_texts = [_extract_pre_edit_context(d) for d in v28_tr_diffs]
    v28_ctx_h, v28_ctx_hm = _encode_hunks(enc, v28_ctx_texts, max_hunks=4)
    v28_tr_h, v28_tr_hm = _encode_hunks(enc, v28_tr_diffs, max_hunks=6)
    v28_tr_tp = np.stack([extract_zero_truncation_diff_topology(d) for d in v28_tr_diffs]).astype(np.float32)
    v28_tr_ast = np.stack([extract_code_delta_ast_telemetry(d, current_code=c) for d, c in zip(v28_tr_diffs, v28_ctx_texts)]).astype(np.float32)
    all_v28_pairs = _group_v28_train_pairs(v28_tr_rows)
    perm_vp = rng.permutation(len(all_v28_pairs))
    v28_fit_pairs = [all_v28_pairs[j] for j in perm_vp[max(20, int(0.10 * len(perm_vp))):]]
    v28_py_pairs = [
        (g, b) for g, b in v28_fit_pairs
        if v28_tr_ast[g, 0] > 0.5
        and ((v28_tr_ast[g, 2] > 0.5) or (v28_tr_ast[g, 3] > 0.5))
        and ((v28_tr_ast[b, 2] > 0.5) or (v28_tr_ast[b, 3] > 0.5))
    ]
    v28_nonpy_pairs = [(g, b) for g, b in v28_fit_pairs if v28_tr_ast[g, 0] <= 0.5]

    feat_tr = [r for r in _load_jsonl(V30E_FEAT_JSONL) if r.get("split") == "train"]
    oss_fe_rows = oss_tr + feat_tr
    oss_val_apps = set(sorted({str(r["app"]) for r in oss_fe_rows})[-3:])
    fe_diffs = [_canonicalize_diff(r["diff"]) for r in oss_fe_rows]
    fe_ctx_texts = [_extract_pre_edit_context(d) for d in fe_diffs]
    fe_ctx_h, fe_ctx_hm = _encode_hunks(enc, fe_ctx_texts, max_hunks=4)
    fe_h, fe_hm = _encode_hunks(enc, fe_diffs, max_hunks=6)
    fe_t = np.stack([extract_zero_truncation_diff_topology(d) for d in fe_diffs]).astype(np.float32)
    fe_ast = np.stack([extract_code_delta_ast_telemetry(d, current_code=c) for d, c in zip(fe_diffs, fe_ctx_texts)]).astype(np.float32)
    fe_y = np.asarray([float(r["exec_fail"]) for r in oss_fe_rows], dtype=np.float32)
    fe_fit_idx = np.asarray([i for i, r in enumerate(oss_fe_rows) if str(r["app"]) not in oss_val_apps], dtype=int)
    fe_fit_pos = fe_fit_idx[fe_y[fe_fit_idx] >= 0.5]
    fe_fit_neg = fe_fit_idx[fe_y[fe_fit_idx] < 0.5]

    gf_rows = _load_jsonl(GF_JSONL)
    mf_rows = _load_jsonl(MF_JSONL)
    combo_tr_rows = [r for r in gf_rows if r["split"] == "train"] + [r for r in mf_rows if r["split"] == "train"]
    gf_ood_rows = [r for r in gf_rows if r["split"] == "ood"]
    mf_ood_rows = [r for r in mf_rows if r["split"] == "ood"]

    # Encode once per split
    def _pack_fast(rs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        ch, chm = _encode_hunks(enc, [r["starter_code"] for r in rs], max_hunks=4)
        ah, ahm = _encode_hunks(enc, [r["diff"] for r in rs], max_hunks=6)
        return {
            "ctx_h": ch, "ctx_hm": chm, "act_h": ah, "act_hm": ahm,
            "topo": np.stack([np.asarray(r["topo_24"], dtype=np.float32) for r in rs]).astype(np.float32),
            "ast": np.stack([extract_code_delta_ast_telemetry(r["diff"], current_code=r["starter_code"]) for r in rs]).astype(np.float32),
            "y": np.asarray([float(r["exec_fail"]) for r in rs], dtype=np.float32),
            "is_py": np.asarray([r["kind"] == "py" for r in rs], dtype=bool),
        }

    tr_pack = _pack_fast(combo_tr_rows)
    gf_ood = _pack_fast(gf_ood_rows)
    mf_ood = _pack_fast(mf_ood_rows)

    # Strictly held-out 72 real live LLM candidates
    live_rows = _load_jsonl(LIVE72_JSONL)
    l_ctx_h, l_ctx_hm = _encode_hunks(enc, [r["starter_bundle"] for r in live_rows], max_hunks=4)
    l_act_h, l_act_hm = _encode_hunks(enc, [r["diff"] or "empty" for r in live_rows], max_hunks=6)
    l_topo = np.stack([extract_zero_truncation_diff_topology(r["diff"]) for r in live_rows]).astype(np.float32)
    l_ast = np.stack([extract_code_delta_ast_telemetry(r["diff"], current_code=r["starter_bundle"]) for r in live_rows]).astype(np.float32)

    py_tr_idx = np.where(tr_pack["is_py"])[0]
    fe_tr_idx = np.where(~tr_pack["is_py"])[0]
    py_clean = py_tr_idx[tr_pack["y"][py_tr_idx] < 0.5]
    py_bug = py_tr_idx[tr_pack["y"][py_tr_idx] >= 0.5]
    fe_clean = fe_tr_idx[tr_pack["y"][fe_tr_idx] < 0.5]
    fe_bug = fe_tr_idx[tr_pack["y"][fe_tr_idx] >= 0.5]

    by_repo: dict[str, dict[str, list[int]]] = {}
    for i, r in enumerate(combo_tr_rows):
        bkt = "bad" if tr_pack["y"][i] >= 0.5 else "good"
        by_repo.setdefault(str(r["repo_id"]), {"good": [], "bad": []})[bkt].append(i)
    py_pairs = [(g, b) for rid, d in by_repo.items() if ("_PY_" in rid) for g in d["good"] for b in d["bad"]]
    fe_pairs = [(g, b) for rid, d in by_repo.items() if ("_PY_" not in rid) for g in d["good"] for b in d["bad"]]

    print(
        f"[V3.4] Train splits: PY(repos=12,n={len(py_tr_idx)},c={len(py_clean)},b={len(py_bug)},pairs={len(py_pairs)},v28={len(v28_py_pairs)}) "
        f"FE/JS(repos=8,n={len(fe_tr_idx)},c={len(fe_clean)},b={len(fe_bug)},pairs={len(fe_pairs)},oss_fit={len(fe_fit_idx)},v28={len(v28_nonpy_pairs)}) "
        f"| Held-out OOD: GF={len(gf_ood_rows)} MF={len(mf_ood_rows)} Live72={len(live_rows)}",
        flush=True,
    )
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_ckpt = torch.load(BASE_V31_CKPT, map_location=device, weights_only=True)
    cfg_dict = dict(base_ckpt["config"])
    cfg_dict["enable_code_context_adapter"] = True
    cfg_dict["enable_code_ast_adapter"] = True
    cfg_dict["code_ast_dim"] = 48
    cfg_dict["enable_code_fe_ast_adapter"] = True
    model = OmniWorldJEPAV3(OmniWorldV3Config(**cfg_dict)).to(device)
    missing, unexpected = model.load_state_dict(base_ckpt["state_dict"], strict=False)
    assert all(k.startswith(("code_context_", "code_ast_", "code_fe_ast_")) for k in missing) and not unexpected, (missing, unexpected)
    before_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()

    with torch.no_grad():
        def _precomp(ch_np, chm_np, ah_np, ahm_np, tp_np):
            bl_p, ev_p, rd_p, ci_p = [], [], [], []
            for s in range(0, len(tp_np), 64):
                e = s + 64
                ch_t = torch.tensor(ch_np[s:e], device=device)
                chm_t = torch.tensor(chm_np[s:e], device=device)
                ah_t = torch.tensor(ah_np[s:e], device=device)
                ahm_t = torch.tensor(ahm_np[s:e], device=device)
                tp_t = torch.tensor(tp_np[s:e], device=device)
                bl = model.predict(code=ch_t, code_hunk_mask=chm_t, act_code=ah_t, act_hunk_mask=ahm_t, topo=tp_t, event_modality="code")["event_logit"].float()
                pc = model.code_direct_pool(ah_t, hunk_mask=ahm_t)
                rd = model.code_direct_head(torch.cat([pc, tp_t], dim=-1)).squeeze(-1).float()
                cf, af, cd, _ = model._compute_code_context_features_and_mask(code=ch_t, code_hunk_mask=chm_t, act_code=ah_t, act_hunk_mask=ahm_t, pooled_c=pc)
                bl_p.append(bl); ev_p.append(bl - rd); rd_p.append(rd); ci_p.append(torch.cat([cf, af, cd, tp_t], dim=-1).float())
            return torch.cat(bl_p), torch.cat(ev_p), torch.cat(rd_p), torch.cat(ci_p)

        tr_bl, tr_ev, tr_rd, tr_ci = _precomp(tr_pack["ctx_h"], tr_pack["ctx_hm"], tr_pack["act_h"], tr_pack["act_hm"], tr_pack["topo"])
        oss_bl, _, _, oss_ci = _precomp(fe_ctx_h, fe_ctx_hm, fe_h, fe_hm, fe_t)
        v28_bl, _, _, v28_ci = _precomp(v28_ctx_h, v28_ctx_hm, v28_tr_h, v28_tr_hm, v28_tr_tp)
        tr_py_ast_t = torch.tensor(tr_pack["ast"][:, :24], device=device)
        tr_fe_ast_t = torch.tensor(tr_pack["ast"][:, 24:48], device=device)
        tr_t_t = torch.tensor(tr_pack["topo"], device=device)
        oss_fe_ast_t = torch.tensor(fe_ast[:, 24:48], device=device)
        v28_fe_ast_t = torch.tensor(v28_tr_ast[:, 24:48], device=device)

    # Strictly train-only nested Group-CV auto-calibration
    py_oof, py_gs_folds, py_folds = _run_py_4fold_group_cv(
        combo_tr_rows, py_tr_idx, tr_ev, tr_rd, tr_py_ast_t, tr_t_t, tr_pack["y"],
        steps=args.py_steps, lr=args.py_lr, wd=args.py_wd, pos_weight=args.py_pos_weight, device=device, seed=args.seed,
    )
    py_dlt, py_db, py_eff_t, py_eff_b, py_chosen_nw, py_cv = _auto_fit_platt_on_oof(
        py_oof, tr_pack["y"][py_tr_idx], model.event_log_temps["code"], model.event_logit_bias["code"],
        target_oof_fpr=args.target_oof_fpr,
    )
    py_cv["n_train_py_repos"] = 12
    py_cv["gate_strength_folds"] = py_gs_folds
    py_cv["folds"] = py_folds
    print(f"[V3.4 PY 4-Fold Stratified Group-CV] { {k: v for k, v in py_cv.items() if k not in ('sweep', 'folds')} }", flush=True)

    fe_oof, fe_folds = _run_fe_4fold_group_cv(
        combo_tr_rows, fe_tr_idx, tr_bl, tr_ci, tr_fe_ast_t, tr_pack["y"],
        oss_bl, oss_ci, oss_fe_ast_t, fe_fit_pos, fe_fit_neg, fe_y,
        v28_bl, v28_ci, v28_fe_ast_t, v28_nonpy_pairs,
        steps=args.fe_steps, lr=args.fe_lr, wd=args.fe_wd, pos_weight=args.fe_pos_weight, device=device, seed=args.seed,
    )
    fe_dlt, fe_db, fe_eff_t, fe_eff_b, fe_chosen_nw, fe_cv = _auto_fit_platt_on_oof(
        fe_oof, tr_pack["y"][fe_tr_idx], model.event_log_temps["code"], model.event_logit_bias["code"],
        target_oof_fpr=args.target_oof_fpr,
    )
    fe_cv["n_train_fe_repos"] = 8
    fe_cv["folds"] = fe_folds
    print(f"[V3.4 FE/JS 4-Fold Stratified Group-CV] { {k: v for k, v in fe_cv.items() if k not in ('sweep', 'folds')} }", flush=True)

    # Baseline S1-S6 check
    before_s = _evaluate_s1_s6(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st,
    )

    # Stage A: Final Python Delta-AST-24 + Smooth Tanh Gate
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in (model.code_ast_head, model.code_ast_gate):
        for p in mod.parameters():
            p.requires_grad_(True)
    model.code_ast_gate_strength.requires_grad_(True)
    py_params = list(model.code_ast_head.parameters()) + list(model.code_ast_gate.parameters()) + [model.code_ast_gate_strength]
    opt_py = torch.optim.AdamW([
        {"params": list(model.code_ast_head.parameters()), "lr": args.py_lr, "weight_decay": args.py_wd},
        {"params": list(model.code_ast_gate.parameters()), "lr": args.py_lr, "weight_decay": args.py_wd},
        {"params": [model.code_ast_gate_strength], "lr": 1.5e-2, "weight_decay": 0.0},
    ])
    sched_py = torch.optim.lr_scheduler.CosineAnnealingLR(opt_py, T_max=args.py_steps, eta_min=args.py_lr * 0.05)
    py_pw = torch.tensor(float(args.py_pos_weight), device=device)
    model.eval()
    model.code_ast_head.train()
    model.code_ast_gate.train()
    for st in range(args.py_steps):
        opt_py.zero_grad(set_to_none=True)
        gi = np.concatenate([rng.choice(py_clean, size=16, replace=True), rng.choice(py_bug, size=16, replace=True)])
        lg = model.predict(
            code=torch.tensor(tr_pack["ctx_h"][gi], device=device), code_hunk_mask=torch.tensor(tr_pack["ctx_hm"][gi], device=device),
            act_code=torch.tensor(tr_pack["act_h"][gi], device=device), act_hunk_mask=torch.tensor(tr_pack["act_hm"][gi], device=device),
            topo=torch.tensor(tr_pack["topo"][gi], device=device), code_ast=torch.tensor(tr_pack["ast"][gi], device=device),
            event_modality="code",
        )["event_logit"].float()
        bce = F.binary_cross_entropy_with_logits(lg, torch.tensor(tr_pack["y"][gi], device=device), pos_weight=py_pw)
        pi = rng.choice(len(py_pairs), size=24, replace=True)
        gg = [py_pairs[j][0] for j in pi]
        gb = [py_pairs[j][1] for j in pi]
        lg_g = model.predict(
            code=torch.tensor(tr_pack["ctx_h"][gg], device=device), code_hunk_mask=torch.tensor(tr_pack["ctx_hm"][gg], device=device),
            act_code=torch.tensor(tr_pack["act_h"][gg], device=device), act_hunk_mask=torch.tensor(tr_pack["act_hm"][gg], device=device),
            topo=torch.tensor(tr_pack["topo"][gg], device=device), code_ast=torch.tensor(tr_pack["ast"][gg], device=device),
            event_modality="code",
        )["event_logit"].float()
        lg_b = model.predict(
            code=torch.tensor(tr_pack["ctx_h"][gb], device=device), code_hunk_mask=torch.tensor(tr_pack["ctx_hm"][gb], device=device),
            act_code=torch.tensor(tr_pack["act_h"][gb], device=device), act_hunk_mask=torch.tensor(tr_pack["act_hm"][gb], device=device),
            topo=torch.tensor(tr_pack["topo"][gb], device=device), code_ast=torch.tensor(tr_pack["ast"][gb], device=device),
            event_modality="code",
        )["event_logit"].float()
        loss = bce + 0.45 * F.softplus(1.2 - (lg_b - lg_g)).mean()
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
            bce_v = 0.5 * (F.binary_cross_entropy_with_logits(lv_g, torch.zeros_like(lv_g)) + F.binary_cross_entropy_with_logits(lv_b, torch.ones_like(lv_b)))
            loss = loss + args.py_w_v28 * (bce_v + 0.4 * F.softplus(1.0 - (lv_b - lv_g)).mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(py_params, 2.0)
        opt_py.step()
        sched_py.step()

    with torch.no_grad():
        model.code_ast_log_temp.fill_(py_dlt)
        model.code_ast_logit_bias.fill_(py_db)

    # Stage B: Final FE/JS/TS Semantic Context + FE/JS/TS AST-24
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in (model.code_context_head, model.code_fe_ast_head):
        for p in mod.parameters():
            p.requires_grad_(True)
    fe_params = list(model.code_context_head.parameters()) + list(model.code_fe_ast_head.parameters())
    opt_fe = torch.optim.AdamW([
        {"params": list(model.code_context_head.parameters()), "lr": args.fe_lr, "weight_decay": args.fe_wd},
        {"params": list(model.code_fe_ast_head.parameters()), "lr": args.fe_lr * 5.0, "weight_decay": 5e-2},
    ])
    sched_fe = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fe, T_max=args.fe_steps, eta_min=args.fe_lr * 0.05)
    fe_pw = torch.tensor(float(args.fe_pos_weight), device=device)
    model.eval()
    model.code_context_head.train()
    model.code_fe_ast_head.train()
    for st in range(args.fe_steps):
        opt_fe.zero_grad(set_to_none=True)
        gi = np.concatenate([rng.choice(fe_clean, size=16, replace=True), rng.choice(fe_bug, size=16, replace=True)])
        lg = model.predict(
            code=torch.tensor(tr_pack["ctx_h"][gi], device=device), code_hunk_mask=torch.tensor(tr_pack["ctx_hm"][gi], device=device),
            act_code=torch.tensor(tr_pack["act_h"][gi], device=device), act_hunk_mask=torch.tensor(tr_pack["act_hm"][gi], device=device),
            topo=torch.tensor(tr_pack["topo"][gi], device=device), code_ast=torch.tensor(tr_pack["ast"][gi], device=device),
            event_modality="code",
        )["event_logit"].float()
        bce_gf = F.binary_cross_entropy_with_logits(lg, torch.tensor(tr_pack["y"][gi], device=device), pos_weight=fe_pw)
        pi = rng.choice(len(fe_pairs), size=24, replace=True)
        gg = [fe_pairs[j][0] for j in pi]
        gb = [fe_pairs[j][1] for j in pi]
        lg_g = model.predict(
            code=torch.tensor(tr_pack["ctx_h"][gg], device=device), code_hunk_mask=torch.tensor(tr_pack["ctx_hm"][gg], device=device),
            act_code=torch.tensor(tr_pack["act_h"][gg], device=device), act_hunk_mask=torch.tensor(tr_pack["act_hm"][gg], device=device),
            topo=torch.tensor(tr_pack["topo"][gg], device=device), code_ast=torch.tensor(tr_pack["ast"][gg], device=device),
            event_modality="code",
        )["event_logit"].float()
        lg_b = model.predict(
            code=torch.tensor(tr_pack["ctx_h"][gb], device=device), code_hunk_mask=torch.tensor(tr_pack["ctx_hm"][gb], device=device),
            act_code=torch.tensor(tr_pack["act_h"][gb], device=device), act_hunk_mask=torch.tensor(tr_pack["act_hm"][gb], device=device),
            topo=torch.tensor(tr_pack["topo"][gb], device=device), code_ast=torch.tensor(tr_pack["ast"][gb], device=device),
            event_modality="code",
        )["event_logit"].float()
        fi = np.concatenate([rng.choice(fe_fit_pos, size=8, replace=True), rng.choice(fe_fit_neg, size=8, replace=True)])
        lf = model.predict(
            code=torch.tensor(fe_ctx_h[fi], device=device), code_hunk_mask=torch.tensor(fe_ctx_hm[fi], device=device),
            act_code=torch.tensor(fe_h[fi], device=device), act_hunk_mask=torch.tensor(fe_hm[fi], device=device),
            topo=torch.tensor(fe_t[fi], device=device), code_ast=torch.tensor(fe_ast[fi], device=device),
            event_modality="code",
        )["event_logit"].float()
        loss = 0.72 * bce_gf + 0.28 * F.binary_cross_entropy_with_logits(lf, torch.tensor(fe_y[fi], device=device)) + 0.45 * F.softplus(1.5 - (lg_b - lg_g)).mean()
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
            loss = loss + 0.15 * 0.5 * (
                F.binary_cross_entropy_with_logits(lv_g, torch.zeros_like(lv_g))
                + F.binary_cross_entropy_with_logits(lv_b, torch.ones_like(lv_b))
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fe_params, 2.0)
        opt_fe.step()
        sched_fe.step()

    with torch.no_grad():
        model.code_context_log_temp.fill_(fe_dlt)
        model.code_context_logit_bias.fill_(fe_db)

    model.eval()
    after_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    drift = _max_non_adapter_drift(before_sd, after_sd)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    n_py_params = sum(p.numel() for p in py_params)
    n_fe_params = sum(p.numel() for p in fe_params)
    n_trainable = n_py_params + n_fe_params + 4

    after_s = _evaluate_s1_s6(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st,
    )

    def _eval_pack(pk: dict[str, np.ndarray]) -> dict[str, Any]:
        py_m, fe_m = pk["is_py"], ~pk["is_py"]
        return {
            "all": _score_greenfield(model, pk["ctx_h"], pk["ctx_hm"], pk["act_h"], pk["act_hm"], pk["topo"], pk["ast"], pk["y"], device, use_ctx=True),
            "no_ctx": _score_greenfield(model, pk["ctx_h"], pk["ctx_hm"], pk["act_h"], pk["act_hm"], pk["topo"], pk["ast"], pk["y"], device, use_ctx=False),
            "py": _score_greenfield(model, pk["ctx_h"][py_m], pk["ctx_hm"][py_m], pk["act_h"][py_m], pk["act_hm"][py_m], pk["topo"][py_m], pk["ast"][py_m], pk["y"][py_m], device, use_ctx=True),
            "fe_js": _score_greenfield(model, pk["ctx_h"][fe_m], pk["ctx_hm"][fe_m], pk["act_h"][fe_m], pk["act_hm"][fe_m], pk["topo"][fe_m], pk["ast"][fe_m], pk["y"][fe_m], device, use_ctx=True),
        }

    v32_ood = _eval_pack(gf_ood)
    v34_ood = _eval_pack(mf_ood)
    live72_v34 = _score_live72(model, live_rows, l_ctx_h, l_ctx_hm, l_act_h, l_act_hm, l_topo, l_ast, device)

    # Load V3.3 live-72 reference numbers from archived report for exact gate comparison
    v33_live_ref = json.loads((REPO_ROOT / "docs" / "v30" / "v33_live_llm_showdown_report.json").read_text(encoding="utf-8"))["protocol_3_live_candidate_auc"]
    v33_live_py_auc = float(v33_live_ref["python_only"]["v33_code_only"]["roc_auc"])
    v33_live_all_co_auc = float(v33_live_ref["overall_code_only_mode"]["v33_code_only"]["roc_auc"])
    v33_live_all_dom_auc = float(v33_live_ref["overall_dom_mode"]["v33_dom"]["roc_auc"])

    combined_8repo_ood = {
        "n_rows": int(v32_ood["all"]["n_rows"] + v34_ood["all"]["n_rows"]),
        "n_neg": int(v32_ood["all"]["n_neg"] + v34_ood["all"]["n_neg"]),
        "macro_all_auc": round(0.5 * (float(v32_ood["all"]["roc_auc"]) + float(v34_ood["all"]["roc_auc"])), 4),
        "macro_py_auc": round(0.5 * (float(v32_ood["py"]["roc_auc"]) + float(v34_ood["py"]["roc_auc"])), 4),
        "macro_fe_js_auc": round(0.5 * (float(v32_ood["fe_js"]["roc_auc"]) + float(v34_ood["fe_js"]["roc_auc"])), 4),
        "combined_fpr_at_0_72": round(
            (
                float(v32_ood["all"]["fpr_at_0_72"]) * int(v32_ood["all"]["n_neg"])
                + float(v34_ood["all"]["fpr_at_0_72"]) * int(v34_ood["all"]["n_neg"])
            )
            / max(1, int(v32_ood["all"]["n_neg"]) + int(v34_ood["all"]["n_neg"])),
            4,
        ),
    }

    gates = {
        "gate_zero_non_code_drift": bool(drift <= 1e-6),
        "gate_s1_sealed11": bool(after_s["s1_sealed_11"]["acc"] >= 0.9080),
        "gate_s2_m4c2_l1": bool(after_s["s2_m4c2_24"]["plus_l1_acc"] >= 0.8333),
        "gate_s3_m1_cf120_l1": bool(after_s["s3_m1_cf120"]["plus_l1_acc"] >= 0.8917),
        "gate_code_4repo": bool(after_s["code_4repo_7761_auc"] >= before_s["code_4repo_7761_auc"] - 0.005),
        "gate_dom_quad_plan": bool(
            after_s["s4_oss_dom_13"]["roc_auc"] >= 0.9650
            and after_s["s5_quad_h1"]["quad_all4_auc"] >= 0.9850
            and after_s["s6_forward_h2"]["rate"] == 1.0
        ),
        "gate_macro6_l1": bool(after_s["macro_6_plus_l1"] >= 0.9315),
        "gate_health": bool(after_s["r_eff"] >= 12.0 and peak_vram_mib < 8192.0),
        "gate_v32_greenfield_ood": bool(
            v32_ood["all"]["roc_auc"] >= 0.78
            and v32_ood["py"]["roc_auc"] >= 0.65
            and v32_ood["fe_js"]["roc_auc"] >= 0.90
        ),
        "gate_v34_multifile_ood": bool(
            v34_ood["all"]["roc_auc"] >= 0.74
            and v34_ood["all"]["fpr_at_0_72"] <= 0.17
            and v34_ood["py"]["roc_auc"] >= 0.75
            and v34_ood["fe_js"]["roc_auc"] >= 0.75
        ),
        "gate_combined_8repo_ood": bool(
            combined_8repo_ood["macro_all_auc"] >= 0.78
            and combined_8repo_ood["macro_py_auc"] >= 0.76
            and combined_8repo_ood["macro_fe_js_auc"] >= 0.85
            and combined_8repo_ood["combined_fpr_at_0_72"] <= 0.17
        ),
        "gate_live_72_ood_improvement": bool(
            live72_v34["python_only"]["roc_auc"] > v33_live_py_auc
            and live72_v34["overall_code_only_mode"]["roc_auc"] > v33_live_all_co_auc
            and live72_v34["overall_dom_mode"]["roc_auc"] > v33_live_all_dom_auc
            and live72_v34["overall_code_only_mode"]["fpr_at_0_72"] <= 0.05
        ),
    }
    promoted = all(gates.values()) and not args.dry_run
    run_id = uuid.uuid4().hex[:12]

    calib_info = {
        "method": "train_only_stratified_nested_group_cv_auto_fpr",
        "target_oof_fpr": float(args.target_oof_fpr),
        "py_delta_ast_adapter": {
            "delta_log_temp": py_dlt, "delta_bias": py_db,
            "effective_temperature": py_eff_t, "effective_bias": py_eff_b,
            "gate_strength": round(float(torch.tanh(model.code_ast_gate_strength).item()), 4),
            "cal_neg_weight": float(py_chosen_nw), "n_oof_rows": int(len(py_tr_idx)), "n_oof_repos": 12,
        },
        "fe_js_context_ast_adapter": {
            "delta_log_temp": fe_dlt, "delta_bias": fe_db,
            "effective_temperature": fe_eff_t, "effective_bias": fe_eff_b,
            "cal_neg_weight": float(fe_chosen_nw), "n_oof_rows": int(len(fe_tr_idx)), "n_oof_repos": 8,
        },
    }

    if promoted:
        fd = _acquire_lock(LOCK_FILE)
        try:
            tmp_ckpt = OUT_CKPT.parent / f".{OUT_CKPT.name}.{run_id}.tmp"
            extra = dict(base_ckpt.get("extra") or {})
            extra.update({
                "version": "v3.4_delta_ast_multifile",
                "run_id": run_id,
                "base_ckpt": BASE_V31_CKPT.name,
                "l1_fusion": "noisy_or",
                "context_adapter_gating": "has_ctx_distinct_code_gt_1e-4_with_delta_ast48_py_and_fe_js",
                "v34_calibration": calib_info,
                "trainable_params": n_trainable,
                "max_abs_non_code_drift": drift,
            })
            model.save_checkpoint(tmp_ckpt, extra=extra)
            os.replace(tmp_ckpt, OUT_CKPT)
        finally:
            _release_lock(fd, LOCK_FILE)
        print(f"[V3.4] PROMOTED {OUT_CKPT.name} (run_id={run_id}, {OUT_CKPT.stat().st_size/(1024*1024):.2f} MiB)", flush=True)
    else:
        print(f"[V3.4] NOT PROMOTED (gates={sum(gates.values())}/{len(gates)}): {gates}", flush=True)

    report = {
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "promoted": promoted,
        "args": vars(args),
        "base_checkpoint": str(BASE_V31_CKPT.relative_to(REPO_ROOT)),
        "output_checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)) if promoted else None,
        "trainable_params": n_trainable,
        "n_py_ast_params": n_py_params,
        "n_fe_ctx_ast_params": n_fe_params,
        "max_abs_non_code_drift": drift,
        "peak_vram_mib": peak_vram_mib,
        "train_py_4fold_group_cv": py_cv,
        "train_fe_js_4fold_group_cv": fe_cv,
        "calibration": calib_info,
        "gates": gates,
        "before_v31_s1_s6": before_s,
        "after_v34_s1_s6": after_s,
        "v32_greenfield_ood": v32_ood,
        "v34_multifile_ood": v34_ood,
        "v34_multifile_ood_reference_v33": {
            "all_auc": 0.6583,
            "py_auc": 0.6771,
            "fe_js_auc": 0.6667,
        },
        "combined_8repo_ood": combined_8repo_ood,
        "live72_reference_v33": {
            "python_only_auc": v33_live_py_auc,
            "overall_code_only_auc": v33_live_all_co_auc,
            "overall_dom_auc": v33_live_all_dom_auc,
        },
        "live72_v34": live72_v34,
    }
    _atomic_write_json(OUT_JSON, report)
    print(json.dumps({
        "promoted": promoted,
        "gates_passed": f"{sum(gates.values())}/{len(gates)}",
        "gates": gates,
        "calib": calib_info,
        "v32_ood": v32_ood,
        "v34_ood": v34_ood,
        "combined_8repo_ood": combined_8repo_ood,
        "live72_v34": live72_v34,
        "live72_v33_ref": report["live72_reference_v33"],
        "macro_6_l1": after_s["macro_6_plus_l1"],
        "drift": drift,
        "elapsed_sec": report["elapsed_sec"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
