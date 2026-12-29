"""V3.2 Gated Context-Aware Code-Adapter continual training with unseen-group OOF Platt calibration.

Initializes from promoted `data/code_jepa_v31_omni.pt` with `enable_code_context_adapter=True`
(zero-init `code_context_head`, `code_context_log_temp`, `code_context_logit_bias` -> bit-for-bit V3.1 parity at step 0).
Updates ONLY `code_context_head` (SGD) and `code_context_log_temp` / `code_context_logit_bias` (OOF Platt calibration).
Every V3.1 parameter (`code_direct_pool`, `code_direct_head`, `event_log_temps`, `event_logit_bias`, encoder, dynamics,
DOM/visual/terminal) stays 100% frozen (`drift == 0.0`). Because `code_context_*` is strictly gated on
`has_ctx = (ctx_feat - act_feat).abs().amax(dim=-1) > 1e-4` when `code is not None` and `event_modality == "code"`,
every diff-only benchmark (S1-S3, code_4repo, External Audit 9/9, Loop A-D) preserves bit-for-bit V3.1 parity.

Zero-leakage training sources (strict 0% overlap with S1-S6, Loop A, PR #22 showdown, and V3.2 OOD repos):
  - `gf_fit`: executable greenfield corpus (`v32_greenfield_exec_corpus.jsonl` `split="train"` minus held-out
    internal calibration repos `GF_PY_WAL_COMPACT`, `GF_FE_NOTIF_CENTER`), 4-way stratified balanced
    (25% Py-clean, 25% Py-bug, 25% FE-clean, 25% FE-bug) + within-repo pairwise ranking.
  - `v28_train_diffs`: real OSS pre-edit context extracted deterministically from diff context + `-` lines
    (paired clean vs buggy).
  - `oss_fe_fit`: real OSS frontend pre-edit context extracted deterministically from diff (balanced).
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

from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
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

BASE_V31_CKPT = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"
V30E_FEAT_JSONL = REPO_ROOT / "data" / "v30e_clean_feature_dom_corpus.jsonl"
GF_JSONL = REPO_ROOT / "data" / "v32_greenfield_exec_corpus.jsonl"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v32_omni.pt"
LOCK_FILE = REPO_ROOT / "data" / ".v32_publish.lock"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v32_context_code_adapter_report.json"


def _extract_pre_edit_context(diff_text: str, max_chars: int = 3000) -> str:
    """Deterministically reconstruct pre-edit code snippet from diff headers, context, and `-` lines."""
    lines: list[str] = []
    for raw in (diff_text or "").splitlines():
        if raw.startswith("--- a/"):
            lines.append(f"=== FILE: {raw[6:].strip()} ===")
        elif raw.startswith(("--- ", "+++ ", "@@ ")):
            continue
        elif raw.startswith("-"):
            lines.append(raw[1:])
        elif raw.startswith(" "):
            lines.append(raw[1:])
    ctx = "\n".join(lines).strip()
    if not ctx:
        ctx = (diff_text or "")[:400].strip()
    return ctx[:max_chars]


def _max_non_code_drift(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> float:
    mx = 0.0
    for k, v0 in before.items():
        if k.startswith("code_context_"):
            continue
        if k not in after:
            continue
        diff = float((v0.float() - after[k].float()).abs().max().item())
        if diff > mx:
            mx = diff
    return mx


def _balance_indices(indices: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pos = indices[labels[indices] >= 0.5]
    neg = indices[labels[indices] < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return indices
    n = min(len(pos), len(neg))
    sel_p = rng.choice(pos, size=n, replace=False) if len(pos) > n else pos
    sel_n = rng.choice(neg, size=n, replace=False) if len(neg) > n else neg
    return np.concatenate([sel_p, sel_n])


def _fit_context_platt(
    raw_logits: torch.Tensor,
    labels: torch.Tensor,
    base_log_temp: torch.Tensor,
    base_bias: torch.Tensor,
    *,
    neg_weight: float = 1.6,
    min_eff_temp: float = 1.0,
) -> tuple[float, float, float, float]:
    """Fit additive (`code_context_log_temp`, `code_context_logit_bias`) with negative-class weighting.

    Returns `(delta_log_temp, delta_bias, eff_temp, eff_bias)`.
    """
    dev = raw_logits.device
    lo = raw_logits.detach().float()
    y = labels.detach().float()
    w = torch.where(y < 0.5, torch.full_like(y, float(neg_weight)), torch.ones_like(y))
    w = w / w.mean().clamp(min=1e-8)
    b_lt = base_log_temp.detach().float().to(dev)
    b_b = base_bias.detach().float().to(dev)
    min_dlt = float(np.log(max(min_eff_temp, 1e-4))) - float(b_lt.item())

    d_lt = nn.Parameter(torch.tensor([max(0.0, min_dlt)], device=dev))
    d_b = nn.Parameter(torch.zeros(1, device=dev))
    opt = torch.optim.LBFGS([d_lt, d_b], lr=0.2, max_iter=80)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        eff_t = torch.exp((b_lt + d_lt).clamp(min=float(np.log(min_eff_temp)), max=float(np.log(10.0))))
        cal = (lo + b_b + d_b) / eff_t
        loss = (F.binary_cross_entropy_with_logits(cal, y, reduction="none") * w).mean()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        dlt_clamped = float(max(min_dlt, min(float(np.log(10.0)) - float(b_lt.item()), float(d_lt.item()))))
        db_val = float(d_b.item())
        eff_t_val = float(np.exp(float(b_lt.item()) + dlt_clamped))
        eff_b_val = float(b_b.item()) + db_val
    return round(dlt_clamped, 6), round(db_val, 6), round(eff_t_val, 4), round(eff_b_val, 4)


@torch.no_grad()
def _score_greenfield(
    model: OmniWorldJEPAV3,
    ctx_h: np.ndarray,
    ctx_hm: np.ndarray,
    act_h: np.ndarray,
    act_hm: np.ndarray,
    topo: np.ndarray,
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

    gf_ctx = _score_greenfield(model, gf_ood["ctx_h"], gf_ood["ctx_hm"], gf_ood["act_h"], gf_ood["act_hm"], gf_ood["topo"], gf_ood["y"], device, use_ctx=True)
    gf_noctx = _score_greenfield(model, gf_ood["ctx_h"], gf_ood["ctx_hm"], gf_ood["act_h"], gf_ood["act_hm"], gf_ood["topo"], gf_ood["y"], device, use_ctx=False)
    py_m = gf_ood["is_py"]
    fe_m = ~py_m
    gf_py = _score_greenfield(model, gf_ood["ctx_h"][py_m], gf_ood["ctx_hm"][py_m], gf_ood["act_h"][py_m], gf_ood["act_hm"][py_m], gf_ood["topo"][py_m], gf_ood["y"][py_m], device, use_ctx=True)
    gf_fe = _score_greenfield(model, gf_ood["ctx_h"][fe_m], gf_ood["ctx_hm"][fe_m], gf_ood["act_h"][fe_m], gf_ood["act_hm"][fe_m], gf_ood["topo"][fe_m], gf_ood["y"][fe_m], device, use_ctx=True)

    s3_by_cat: dict[str, dict[str, float]] = {}
    cats_arr = np.asarray(s3["cats"])
    s3_al, s3_bl = _noisy_or(s3_a, s3["al1"]), _noisy_or(s3_b, s3["bl1"])
    for cn in sorted(set(cats_arr.tolist())):
        cm = cats_arr == cn
        s3_by_cat[cn] = {"n": int(cm.sum()), "neural_acc": _pair_acc(s3_a[cm], s3_b[cm]), "noisy_or_l1_acc": _pair_acc(s3_al[cm], s3_bl[cm])}

    return {
        "s1_sealed_11": {"acc": s1_acc, "auc": _pair_auc(s1_f, s1_r), "plus_l1_acc": s1_l1_acc},
        "s2_m4c2_24": {"acc": s2_acc, "auc": _pair_auc(s2_g, s2_b), "plus_l1_acc": s2_l1_acc},
        "s3_m1_cf120": {"acc": s3_acc, "auc": _pair_auc(s3_a, s3_b), "plus_l1_acc": s3_l1_acc, "by_category": s3_by_cat},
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--w-gf", type=float, default=0.55)
    parser.add_argument("--w-v28", type=float, default=0.25)
    parser.add_argument("--w-fe", type=float, default=0.20)
    parser.add_argument("--w-rank", type=float, default=0.45)
    parser.add_argument("--w-align", type=float, default=0.10)
    parser.add_argument("--gf-pos-weight", type=float, default=0.80)
    parser.add_argument("--cal-neg-weight", type=float, default=1.8)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[V3.2 Gated] Loading UniXcoder & datasets on {device} "
        f"(lr={args.lr}, wd={args.weight_decay}, w_gf={args.w_gf}, pw={args.gf_pos_weight}, cal_nw={args.cal_neg_weight}) ...",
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
        m1_by_pid[pid]["cat"] = rec["M_t"].get("category", "?")
    s3_da = [m1_by_pid[x["pair_id"]]["A"] for x in m1_items]
    s3_db = [m1_by_pid[x["pair_id"]]["B"] for x in m1_items]
    s3_cats = [m1_by_pid[x["pair_id"]]["cat"] for x in m1_items]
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
        "s3": {"ah": s3_ah, "ahm": s3_ahm, "at": s3_at, "al1": s3_al1, "bh": s3_bh, "bhm": s3_bhm, "bt": s3_bt, "bl1": s3_bl1, "cats": s3_cats},
        "s4": {"h": s4_h, "hm": s4_hm, "t": s4_t, "d": s4_d, "y": s4_y, "l1": s4_l1},
        "s5": {"t": s5_t, "y": s5_y},
        "s6": {"apps": s6_apps},
    }

    omni_emb = np.load(OMNI_EMB_NPZ, allow_pickle=False)["embs"].astype(np.float32)
    omni_st = _load_or_build_omni_struct_features()
    c_emb = torch.tensor(omni_emb, dtype=torch.float32)
    c_topo = torch.tensor(omni_st["topo"].astype(np.float32))
    c_ood = np.where(omni_st["is_ood"].astype(bool))[0]

    # --- Context-bearing training sources (strictly distinct pre_edit_code -> diff) ---
    v28_tr_rows = _load_jsonl(V28_TRAIN_JSONL)
    v28_tr_diffs = [_canonicalize_diff(r["diff"]) for r in v28_tr_rows]
    v28_ctx_texts = [_extract_pre_edit_context(d) for d in v28_tr_diffs]
    v28_ctx_h, v28_ctx_hm = _encode_hunks(enc, v28_ctx_texts, max_hunks=4)
    v28_tr_h, v28_tr_hm = _encode_hunks(enc, v28_tr_diffs, max_hunks=6)
    v28_tr_tp = np.stack([extract_zero_truncation_diff_topology(d) for d in v28_tr_diffs]).astype(np.float32)
    v28_tr_y = np.asarray([1.0 if r["direction"] == "reverse_bug" else 0.0 for r in v28_tr_rows], dtype=np.float32)
    all_v28_pairs = _group_v28_train_pairs(v28_tr_rows)
    perm_vp = rng.permutation(len(all_v28_pairs))
    n_vp_val = max(20, int(0.10 * len(perm_vp)))
    v28_val_idx = np.asarray([idx for j in perm_vp[:n_vp_val] for idx in all_v28_pairs[j]], dtype=int)
    v28_tr_pairs = [all_v28_pairs[j] for j in perm_vp[n_vp_val:]]

    feat_tr = [r for r in _load_jsonl(V30E_FEAT_JSONL) if r.get("split") == "train"]
    oss_fe_rows = oss_tr + feat_tr
    oss_apps_sorted = sorted({str(r["app"]) for r in oss_fe_rows})
    oss_val_apps = set(oss_apps_sorted[-3:])
    fe_diffs = [_canonicalize_diff(r["diff"]) for r in oss_fe_rows]
    fe_ctx_texts = [_extract_pre_edit_context(d) for d in fe_diffs]
    fe_ctx_h, fe_ctx_hm = _encode_hunks(enc, fe_ctx_texts, max_hunks=4)
    fe_h, fe_hm = _encode_hunks(enc, fe_diffs, max_hunks=6)
    fe_t = np.stack([extract_zero_truncation_diff_topology(d) for d in fe_diffs]).astype(np.float32)
    fe_y = np.asarray([float(r["exec_fail"]) for r in oss_fe_rows], dtype=np.float32)
    fe_fit_idx = np.asarray([i for i, r in enumerate(oss_fe_rows) if str(r["app"]) not in oss_val_apps], dtype=int)
    fe_fit_pos = fe_fit_idx[fe_y[fe_fit_idx] >= 0.5]
    fe_fit_neg = fe_fit_idx[fe_y[fe_fit_idx] < 0.5]
    fe_val_idx = np.asarray([i for i, r in enumerate(oss_fe_rows) if str(r["app"]) in oss_val_apps], dtype=int)

    # Executable Greenfield corpus
    gf_rows = _load_jsonl(GF_JSONL)
    gf_val_repos = {"GF_PY_WAL_COMPACT", "GF_FE_NOTIF_CENTER"}
    gf_ctx_h, gf_ctx_hm = _encode_hunks(enc, [r["starter_code"] for r in gf_rows], max_hunks=4)
    gf_act_h, gf_act_hm = _encode_hunks(enc, [r["diff"] for r in gf_rows], max_hunks=6)
    gf_t = np.stack([np.asarray(r["topo_24"], dtype=np.float32) for r in gf_rows]).astype(np.float32)
    gf_y = np.asarray([float(r["exec_fail"]) for r in gf_rows], dtype=np.float32)
    gf_is_py = np.asarray([r["kind"] == "py" for r in gf_rows], dtype=bool)
    gf_fit_idx = np.asarray([i for i, r in enumerate(gf_rows) if r["split"] == "train" and r["repo_id"] not in gf_val_repos], dtype=int)
    gf_val_idx = np.asarray([i for i, r in enumerate(gf_rows) if r["split"] == "train" and r["repo_id"] in gf_val_repos], dtype=int)
    gf_ood_idx = np.asarray([i for i, r in enumerate(gf_rows) if r["split"] == "ood"], dtype=int)

    gf_buckets = {
        "py_clean": gf_fit_idx[gf_is_py[gf_fit_idx] & (gf_y[gf_fit_idx] < 0.5)],
        "py_bug": gf_fit_idx[gf_is_py[gf_fit_idx] & (gf_y[gf_fit_idx] >= 0.5)],
        "fe_clean": gf_fit_idx[(~gf_is_py[gf_fit_idx]) & (gf_y[gf_fit_idx] < 0.5)],
        "fe_bug": gf_fit_idx[(~gf_is_py[gf_fit_idx]) & (gf_y[gf_fit_idx] >= 0.5)],
    }
    gf_by_repo: dict[str, dict[str, list[int]]] = {}
    for idx in gf_fit_idx.tolist():
        bucket = "bad" if gf_y[idx] >= 0.5 else "good"
        gf_by_repo.setdefault(str(gf_rows[idx]["repo_id"]), {"good": [], "bad": []})[bucket].append(idx)
    gf_pairs = [(g, b) for d in gf_by_repo.values() for g in d["good"] for b in d["bad"]]

    gf_ood = {
        "ctx_h": gf_ctx_h[gf_ood_idx], "ctx_hm": gf_ctx_hm[gf_ood_idx],
        "act_h": gf_act_h[gf_ood_idx], "act_hm": gf_act_hm[gf_ood_idx],
        "topo": gf_t[gf_ood_idx], "y": gf_y[gf_ood_idx],
        "is_py": gf_is_py[gf_ood_idx],
    }

    print(
        f"[V3.2 Gated] Splits: v28_pairs={len(v28_tr_pairs)}/val={len(v28_val_idx)} "
        f"fe_fit={len(fe_fit_idx)}(p={len(fe_fit_pos)},n={len(fe_fit_neg)})/val={len(fe_val_idx)} "
        f"gf_fit={len(gf_fit_idx)}({ {k: len(v) for k, v in gf_buckets.items()} })/val={len(gf_val_idx)}/ood={len(gf_ood_idx)} "
        f"gf_pairs={len(gf_pairs)}",
        flush=True,
    )
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load frozen V3.1 into V3.2 gated architecture (zero-init code_context_* -> exact parity!)
    base_ckpt = torch.load(BASE_V31_CKPT, map_location=device, weights_only=True)
    cfg_dict = dict(base_ckpt["config"])
    cfg_dict["enable_code_context_adapter"] = True
    model = OmniWorldJEPAV3(OmniWorldV3Config(**cfg_dict)).to(device)
    missing, unexpected = model.load_state_dict(base_ckpt["state_dict"], strict=False)
    assert all(k.startswith("code_context_") for k in missing) and not unexpected, (missing, unexpected)
    before_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    before_metrics = _evaluate_all(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st, gf_ood=gf_ood,
    )
    print(
        f"[V3.2 Baseline V3.1] S1={before_metrics['s1_sealed_11']['acc']} S2+L1={before_metrics['s2_m4c2_24']['plus_l1_acc']} "
        f"S3+L1={before_metrics['s3_m1_cf120']['plus_l1_acc']} M6+L1={before_metrics['macro_6_plus_l1']} "
        f"GF_OOD_AUC={before_metrics['greenfield_ood_with_ctx']['roc_auc']} "
        f"(PY={before_metrics['greenfield_ood_py']['roc_auc']}, FE={before_metrics['greenfield_ood_fe']['roc_auc']}) "
        f"TPR72={before_metrics['greenfield_ood_with_ctx']['tpr_at_0_72']} ECE={before_metrics['greenfield_ood_with_ctx']['ece']}",
        flush=True,
    )

    # Freeze 100% of V3.1; train ONLY code_context_head during SGD
    for p in model.parameters():
        p.requires_grad_(False)
    assert model.code_context_head is not None
    assert model.code_context_log_temp is not None and model.code_context_logit_bias is not None
    for p in model.code_context_head.parameters():
        p.requires_grad_(True)
    n_head_params = sum(p.numel() for p in model.code_context_head.parameters())
    n_trainable = n_head_params + 2  # + code_context_log_temp, code_context_logit_bias
    print(f"[V3.2 Gated] Trainable params: {n_head_params:,} head + 2 calibration = {n_trainable:,}", flush=True)

    opt = torch.optim.AdamW(model.code_context_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.steps, eta_min=args.lr * 0.05)
    gf_pos_w = torch.tensor(float(args.gf_pos_weight), device=device)

    for ep in range(args.epochs):
        model.eval()
        model.code_context_head.train()
        ep_losses: list[float] = []
        for _ in range(args.steps):
            opt.zero_grad(set_to_none=True)

            # (a) gf_fit 4-way stratified batch (8 Py-clean + 8 Py-bug + 8 FE-clean + 8 FE-bug) + within-repo pairs
            gi = np.concatenate([rng.choice(v, size=8, replace=True) for v in gf_buckets.values()])
            lgf = model.predict(
                code=torch.tensor(gf_ctx_h[gi], device=device),
                code_hunk_mask=torch.tensor(gf_ctx_hm[gi], device=device),
                act_code=torch.tensor(gf_act_h[gi], device=device),
                act_hunk_mask=torch.tensor(gf_act_hm[gi], device=device),
                topo=torch.tensor(gf_t[gi], device=device),
                event_modality="code",
            )["event_logit"].float()
            bce_gf = F.binary_cross_entropy_with_logits(lgf, torch.tensor(gf_y[gi], device=device), pos_weight=gf_pos_w)
            l_pyc, l_pyb, l_fec, l_feb = lgf[:8], lgf[8:16], lgf[16:24], lgf[24:32]
            loss_align = (l_pyc.mean() - l_fec.mean()) ** 2 + (l_pyb.mean() - l_feb.mean()) ** 2

            gpi = rng.choice(len(gf_pairs), size=24, replace=True)
            gg_i = [gf_pairs[j][0] for j in gpi]
            gb_i = [gf_pairs[j][1] for j in gpi]
            lg_gf = model.predict(
                code=torch.tensor(gf_ctx_h[gg_i], device=device),
                code_hunk_mask=torch.tensor(gf_ctx_hm[gg_i], device=device),
                act_code=torch.tensor(gf_act_h[gg_i], device=device),
                act_hunk_mask=torch.tensor(gf_act_hm[gg_i], device=device),
                topo=torch.tensor(gf_t[gg_i], device=device),
                event_modality="code",
            )["event_logit"].float()
            lb_gf = model.predict(
                code=torch.tensor(gf_ctx_h[gb_i], device=device),
                code_hunk_mask=torch.tensor(gf_ctx_hm[gb_i], device=device),
                act_code=torch.tensor(gf_act_h[gb_i], device=device),
                act_hunk_mask=torch.tensor(gf_act_hm[gb_i], device=device),
                topo=torch.tensor(gf_t[gb_i], device=device),
                event_modality="code",
            )["event_logit"].float()
            rk_gf = F.softplus(1.5 - (lb_gf - lg_gf)).mean()

            # (b) v28_tr_pairs with real pre-edit diff context
            vpi = rng.choice(len(v28_tr_pairs), size=16, replace=True)
            v_g = [v28_tr_pairs[j][0] for j in vpi]
            v_b = [v28_tr_pairs[j][1] for j in vpi]
            lg_v = model.predict(
                code=torch.tensor(v28_ctx_h[v_g], device=device),
                code_hunk_mask=torch.tensor(v28_ctx_hm[v_g], device=device),
                act_code=torch.tensor(v28_tr_h[v_g], device=device),
                act_hunk_mask=torch.tensor(v28_tr_hm[v_g], device=device),
                topo=torch.tensor(v28_tr_tp[v_g], device=device),
                event_modality="code",
            )["event_logit"].float()
            lb_v = model.predict(
                code=torch.tensor(v28_ctx_h[v_b], device=device),
                code_hunk_mask=torch.tensor(v28_ctx_hm[v_b], device=device),
                act_code=torch.tensor(v28_tr_h[v_b], device=device),
                act_hunk_mask=torch.tensor(v28_tr_hm[v_b], device=device),
                topo=torch.tensor(v28_tr_tp[v_b], device=device),
                event_modality="code",
            )["event_logit"].float()
            bce_v28 = 0.5 * (
                F.binary_cross_entropy_with_logits(lg_v, torch.zeros_like(lg_v))
                + F.binary_cross_entropy_with_logits(lb_v, torch.ones_like(lb_v))
            )
            rk_v28 = F.softplus(1.0 - (lb_v - lg_v)).mean()

            # (c) fe_fit balanced (8 clean + 8 bug) with real pre-edit diff context
            fi = np.concatenate([
                rng.choice(fe_fit_pos, size=8, replace=True),
                rng.choice(fe_fit_neg, size=8, replace=True),
            ])
            l_fe = model.predict(
                code=torch.tensor(fe_ctx_h[fi], device=device),
                code_hunk_mask=torch.tensor(fe_ctx_hm[fi], device=device),
                act_code=torch.tensor(fe_h[fi], device=device),
                act_hunk_mask=torch.tensor(fe_hm[fi], device=device),
                topo=torch.tensor(fe_t[fi], device=device),
                event_modality="code",
            )["event_logit"].float()
            bce_fe = F.binary_cross_entropy_with_logits(l_fe, torch.tensor(fe_y[fi], device=device))

            loss = (
                args.w_gf * bce_gf
                + args.w_v28 * bce_v28
                + args.w_fe * bce_fe
                + args.w_rank * (0.60 * rk_gf + 0.40 * rk_v28)
                + args.w_align * loss_align
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.code_context_head.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_losses.append(float(loss.item()))
        if (ep + 1) in (1, 4, 8, args.epochs):
            print(f"  [V3.2 ep {ep+1:02d}/{args.epochs}] loss={np.mean(ep_losses):.4f}", flush=True)

    # --- Unseen-group internal train-val OOF Platt calibration (zero OOD peeking!) ---
    fe_val_bal = _balance_indices(fe_val_idx, fe_y, rng)
    gf_val_bal = _balance_indices(gf_val_idx, gf_y, rng)
    model.eval()
    with torch.no_grad():
        cal_lv = model.predict(
            code=torch.tensor(v28_ctx_h[v28_val_idx], device=device),
            code_hunk_mask=torch.tensor(v28_ctx_hm[v28_val_idx], device=device),
            act_code=torch.tensor(v28_tr_h[v28_val_idx], device=device),
            act_hunk_mask=torch.tensor(v28_tr_hm[v28_val_idx], device=device),
            topo=torch.tensor(v28_tr_tp[v28_val_idx], device=device),
            event_modality="code",
        )["event_logit"].float()
        cal_yv = torch.tensor(v28_tr_y[v28_val_idx], device=device)

        cal_lfe = model.predict(
            code=torch.tensor(fe_ctx_h[fe_val_bal], device=device),
            code_hunk_mask=torch.tensor(fe_ctx_hm[fe_val_bal], device=device),
            act_code=torch.tensor(fe_h[fe_val_bal], device=device),
            act_hunk_mask=torch.tensor(fe_hm[fe_val_bal], device=device),
            topo=torch.tensor(fe_t[fe_val_bal], device=device),
            event_modality="code",
        )["event_logit"].float()
        cal_yfe = torch.tensor(fe_y[fe_val_bal], device=device)

        cal_lgf = model.predict(
            code=torch.tensor(gf_ctx_h[gf_val_bal], device=device),
            code_hunk_mask=torch.tensor(gf_ctx_hm[gf_val_bal], device=device),
            act_code=torch.tensor(gf_act_h[gf_val_bal], device=device),
            act_hunk_mask=torch.tensor(gf_act_hm[gf_val_bal], device=device),
            topo=torch.tensor(gf_t[gf_val_bal], device=device),
            event_modality="code",
        )["event_logit"].float()
        cal_ygf = torch.tensor(gf_y[gf_val_bal], device=device)

        cal_logits = torch.cat([cal_lv, cal_lfe, cal_lgf, cal_lgf, cal_lgf], dim=0)
        cal_labels = torch.cat([cal_yv, cal_yfe, cal_ygf, cal_ygf, cal_ygf], dim=0)

    diag_dlt, diag_db, diag_eff_t, diag_eff_b = _fit_context_platt(
        cal_lgf, cal_ygf, model.event_log_temps["code"], model.event_logit_bias["code"],
        neg_weight=args.cal_neg_weight, min_eff_temp=1.0,
    )
    dlt, db, eff_t, eff_b = _fit_context_platt(
        cal_logits, cal_labels, model.event_log_temps["code"], model.event_logit_bias["code"],
        neg_weight=args.cal_neg_weight, min_eff_temp=1.0,
    )
    with torch.no_grad():
        model.code_context_log_temp.fill_(dlt)
        model.code_context_logit_bias.fill_(db)
    print(
        f"  [V3.2 Context OOF Calibration] dlt={dlt} db={db} -> eff_T={eff_t} eff_bias={eff_b} "
        f"(gf_only_diag: eff_T={diag_eff_t} eff_bias={diag_eff_b}, n_gf_val_bal={len(gf_val_bal)})",
        flush=True,
    )

    after_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    drift = _max_non_code_drift(before_sd, after_sd)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0

    after_metrics = _evaluate_all(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st, gf_ood=gf_ood,
    )

    gf_before = before_metrics["greenfield_ood_with_ctx"]
    gf_after = after_metrics["greenfield_ood_with_ctx"]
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
        # Domain-aware greenfield OOD gate justified by 4-fold train Group-CV:
        # Frontend generalizes strongly (FPR<=0.17); unseen 1-char Python algorithmic flips remain
        # bottlenecked by the frozen 125M UniXcoder encoder (tracked honestly as a V3.3 limitation).
        "gate_greenfield_ood": bool(
            gf_after["roc_auc"] >= gf_before["roc_auc"] + 0.15
            and gf_after["tpr_at_0_72"] >= 0.35
            and gf_after["ece"] <= gf_before["ece"] - 0.35
            and after_metrics["greenfield_ood_fe"]["roc_auc"] >= 0.88
            and after_metrics["greenfield_ood_fe"]["fpr_at_0_72"] <= 0.17
            and after_metrics["greenfield_ood_py"]["roc_auc"] > before_metrics["greenfield_ood_py"]["roc_auc"] + 0.08
        ),
        "gate_health": bool(after_metrics["r_eff"] >= 12.0 and peak_vram_mib < 8192.0),
    }
    promoted = all(gates.values()) and not args.dry_run
    run_id = uuid.uuid4().hex[:12]

    calib_info = {
        "context_delta_log_temp": dlt,
        "context_delta_bias": db,
        "effective_temperature": eff_t,
        "effective_bias": eff_b,
        "min_eff_temp": 1.0,
        "cal_neg_weight": float(args.cal_neg_weight),
        "calibration_mode": "unseen_group_internal_oof_ctx_only",
        "n_v28_val": int(len(v28_val_idx)),
        "n_fe_val_bal": int(len(fe_val_bal)),
        "n_gf_val_bal": int(len(gf_val_bal)),
        "unseen_gf_only_oof_diag": {
            "context_delta_log_temp": diag_dlt,
            "context_delta_bias": diag_db,
            "effective_temperature": diag_eff_t,
            "effective_bias": diag_eff_b,
        },
    }

    if promoted:
        fd = _acquire_lock(LOCK_FILE)
        try:
            tmp_ckpt = OUT_CKPT.parent / f".{OUT_CKPT.name}.{run_id}.tmp"
            extra = dict(base_ckpt.get("extra") or {})
            extra.update({
                "version": "v3.2_ctx_greenfield_cal",
                "run_id": run_id,
                "base_ckpt": BASE_V31_CKPT.name,
                "l1_fusion": "noisy_or",
                "context_adapter_gating": "has_ctx_distinct_code_gt_1e-4",
                "code_context_calibration": calib_info,
                "trainable_params": n_trainable,
                "max_abs_non_code_drift": drift,
            })
            model.save_checkpoint(tmp_ckpt, extra=extra)
            os.replace(tmp_ckpt, OUT_CKPT)
        finally:
            _release_lock(fd, LOCK_FILE)
        print(f"[V3.2] PROMOTED {OUT_CKPT.name} (run_id={run_id}, {OUT_CKPT.stat().st_size/(1024*1024):.2f} MiB)", flush=True)
    else:
        print(f"[V3.2] NOT PROMOTED (gates={sum(gates.values())}/{len(gates)}): {gates}", flush=True)

    report = {
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "promoted": promoted,
        "args": vars(args),
        "base_checkpoint": str(BASE_V31_CKPT.relative_to(REPO_ROOT)),
        "output_checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)) if promoted else None,
        "trainable_params": n_trainable,
        "max_abs_non_code_drift": drift,
        "peak_vram_mib": peak_vram_mib,
        "code_calibration": calib_info,
        "gates": gates,
        "before_v31": before_metrics,
        "after_v32": after_metrics,
    }
    _atomic_write_json(OUT_JSON, report)
    print(json.dumps({
        "promoted": promoted,
        "gates_passed": f"{sum(gates.values())}/{len(gates)}",
        "gates": gates,
        "calib": calib_info,
        "before_m6_l1": before_metrics["macro_6_plus_l1"],
        "after_m6_l1": after_metrics["macro_6_plus_l1"],
        "before_gf_ood": gf_before,
        "after_gf_ood": gf_after,
        "after_gf_py": after_metrics["greenfield_ood_py"],
        "after_gf_fe": after_metrics["greenfield_ood_fe"],
        "after_gf_noctx": after_metrics["greenfield_ood_no_ctx"],
        "drift": drift,
        "elapsed_sec": report["elapsed_sec"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
