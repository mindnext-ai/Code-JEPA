"""V3.1 Surgical Code-Adapter Continual Training with Probabilistic Noisy-OR L1 Fusion.

Initializes from frozen `data/code_jepa_v30e_omni.pt` and updates ONLY
`model.code_direct_pool` + `model.code_direct_head` (+ train-only Platt calibration
on `event_log_temps["code"]` / `event_logit_bias["code"]` with `min_temp=1.0`).
Every other parameter (DOM-Adapter, Terminal-Adapter, Visual-Encoder, Backbone,
`event_heads["code"]`, EMA) stays 100% frozen (`max_abs_non_code_drift == 0.0`).

Zero-leakage training sources (strict 0% overlap with S1–S6, Loop A, and the 10 showdown repos):
  (a) `omni_4repo` train split (`c_tr`) random BCE + `omni_tr_pairs` pairwise rank
  (b) `v28_train_diffs` multi-hunk pairs (trains `code_direct_pool` multi-hunk attention)
  (c) Train-split real OSS frontend diffs (`v29c_real_oss_dom_corpus.jsonl` 16 train apps, 128 rows)
      + `v30e_clean_feature_dom_corpus.jsonl` (16 train apps, 96 clean feature rows) in
      code-only mode (`dom=None`, `event_modality="code"`) + clean-vs-buggy pairwise rank
  (d) `quad_modal` train split (`h1_tr`) in code-only mode (`dom=None`, `event_modality="code"`)

Outputs:
  - `data/code_jepa_v31_omni.pt` (promoted atomically only if all 8 gates PASS)
  - `docs/v30/v31_code_adapter_report.json`
"""

from __future__ import annotations

import argparse
import copy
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
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_world_model import LatentKNNOODDetector, evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3, OmniWorldV3BeamPlanner, OmniWorldV3Config  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v27_m3c import _eval_code_pair_acc, _load_or_build_omni_struct_features  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    V28_SEALED_JSONL,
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
    _encode_hunks,
    _pad_dom_to_20,
    _validate_quad_cache,
)
from train_v30d_term_code_adapters import (  # noqa: E402
    V28_TRAIN_JSONL,
    _fit_platt_on_train,
    _group_omni_train_pairs,
    _group_v28_train_pairs,
    _score_hunks,
)

BASE_V30E_CKPT = REPO_ROOT / "data" / "code_jepa_v30e_omni.pt"
V30E_FEAT_JSONL = REPO_ROOT / "data" / "v30e_clean_feature_dom_corpus.jsonl"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"
LOCK_FILE = REPO_ROOT / "data" / ".v31_publish.lock"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v31_code_adapter_report.json"


def _noisy_or(neural: np.ndarray, l1_pen: np.ndarray) -> np.ndarray:
    n = np.clip(neural, 0.0, 1.0)
    l = np.clip(l1_pen, 0.0, 1.0)
    return np.clip(1.0 - (1.0 - n) * (1.0 - l), 0.0, 1.0)


def _acquire_lock(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(30):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}:{uuid.uuid4().hex}".encode("utf-8"))
            return fd
        except FileExistsError:
            time.sleep(0.2)
    raise RuntimeError(f"Could not acquire publish lock: {path}")


def _release_lock(fd: int, path: Path) -> None:
    try:
        os.close(fd)
    finally:
        try:
            path.unlink()
        except OSError:
            pass


def _max_non_code_drift(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> float:
    mx = 0.0
    for k, v0 in before.items():
        if k.startswith(("code_direct_pool.", "code_direct_head.")):
            continue
        if k in ("event_log_temps.code", "event_logit_bias.code"):
            continue
        if k not in after:
            continue
        diff = float((v0.float() - after[k].float()).abs().max().item())
        if diff > mx:
            mx = diff
    return mx


@torch.no_grad()
def _evaluate_all(
    model: OmniWorldJEPAV3,
    *,
    device: torch.device,
    eval_data: dict[str, Any],
    quad: Any,
    q_png: torch.Tensor,
    h1_tr: np.ndarray,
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
            horizon=2,
            beam_width=4,
            allow_repeat=False,
            top_k=4,
            event_modality="dom",
            use_l1_gate=True,
        )
        if plans and all(a in CLEAN_MUTS for a in plans[0]["actions"]):
            s6_ok += 1

    # 4-repo 7,761 OOD retention (code-only)
    c_y_np = omni_st["y_logic"][c_ood].astype(np.float32)
    r_code_parts = []
    for s in range(0, len(c_ood), 256):
        bi = c_ood[s : s + 256]
        ce = c_emb[bi].to(device)
        tp = c_topo[bi].to(device)
        o = model.predict(code=ce, act_code=ce, topo=tp, event_modality="code")
        r_code_parts.append(o["event_risk"].detach().cpu().numpy())
    r_code = np.concatenate(r_code_parts)
    code_auc = round(float(roc_auc_score(c_y_np, r_code)), 4)

    # r_eff health on full quad OOD z_shared via online_enc (matches train_v30d / external audit)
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

    m4_n = round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc])), 4)
    m4_l = round(float(np.mean([s1_l1_acc, s2_l1_acc, s3_l1_acc, s4_l1_auc])), 4)
    m6_n = round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc, s5_q_auc, s6_rate])), 4)
    m6_l = round(float(np.mean([s1_l1_acc, s2_l1_acc, s3_l1_acc, s4_l1_auc, s5_q_auc, s6_rate])), 4)

    # Breakdown S3 by category
    s3_by_cat: dict[str, dict[str, float]] = {}
    cats_arr = np.asarray(s3["cats"])
    s3_al = _noisy_or(s3_a, s3["al1"])
    s3_bl = _noisy_or(s3_b, s3["bl1"])
    for cn in sorted(set(cats_arr.tolist())):
        cm = cats_arr == cn
        s3_by_cat[cn] = {
            "n": int(cm.sum()),
            "neural_acc": _pair_acc(s3_a[cm], s3_b[cm]),
            "noisy_or_l1_acc": _pair_acc(s3_al[cm], s3_bl[cm]),
        }

    return {
        "s1_sealed_11": {"acc": s1_acc, "auc": _pair_auc(s1_f, s1_r), "plus_l1_acc": s1_l1_acc},
        "s2_m4c2_24": {"acc": s2_acc, "auc": _pair_auc(s2_g, s2_b), "plus_l1_acc": s2_l1_acc},
        "s3_m1_cf120": {"acc": s3_acc, "auc": _pair_auc(s3_a, s3_b), "plus_l1_acc": s3_l1_acc, "by_category": s3_by_cat},
        "s4_oss_dom_13": {"roc_auc": s4_auc, "plus_l1_roc_auc": s4_l1_auc},
        "s5_quad_h1": {"quad_all4_auc": s5_q_auc, "ece": _compute_ece(r_s5_q, s5["y"])},
        "s6_forward_h2": {"quad_safe_h2": f"{s6_ok}/{len(s6['apps'])}", "rate": s6_rate},
        "code_4repo_7761_auc": code_auc,
        "r_eff": r_eff,
        "macro_4_neural": m4_n,
        "macro_4_plus_l1": m4_l,
        "macro_6_neural": m6_n,
        "macro_6_plus_l1": m6_l,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--w-oss", type=float, default=0.35)
    parser.add_argument("--w-rank", type=float, default=0.45)
    parser.add_argument("--w-distill", type=float, default=0.60)
    parser.add_argument("--l2-sp", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[V3.1] Loading UniXcoder & datasets on {device} (lr={args.lr}, epochs={args.epochs}, w_oss={args.w_oss}) ...", flush=True)
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device)

    # Zero-leakage evaluation data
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
    h1_ood_mask = quad["h1_ood"].astype(bool)
    h1_tr = np.where(~h1_ood_mask)[0]
    h1_ood = np.where(h1_ood_mask)[0]
    q_png = torch.tensor(quad["png_patches"].astype(np.float32))
    s5_t = quad["h1_topo"][h1_ood].astype(np.float32)
    s5_y = quad["h1_y"][h1_ood].astype(np.float32)

    h1_idx_map = {(h1_rows[i]["app"], h1_rows[i]["mutation"]): i for i in range(len(h1_rows))}
    ood_apps = sorted({h1_rows[i]["app"] for i in h1_ood})
    s6_apps = []
    for app in ood_apps:
        c_idxs = [h1_idx_map[(app, m)] for m in CAND_MUTS]
        cands = [
            {
                "name": CAND_MUTS[k],
                "diff": _canonicalize_diff(h1_rows[c_idxs[k]]["diff"]),
                "act_code": torch.tensor(quad["h1_code"][c_idxs[k]].astype(np.float32)),
                "act_hunk_mask": torch.tensor(quad["h1_cmask"][c_idxs[k]].astype(bool)),
                "topo": torch.tensor(np.asarray(h1_rows[c_idxs[k]]["topo_24"], dtype=np.float32)),
            }
            for k in range(4)
        ]
        s6_apps.append({"app": app, "cands": cands, "dom0": quad["h1_dom0"][c_idxs[0]], "t0": quad["h1_t0"][c_idxs[0]], "p0": quad["h1_p0"][c_idxs[0]]})

    eval_data = {
        "s1": {"fh": s1_fh, "fhm": s1_fhm, "ft": s1_ft, "fl1": s1_fl1, "rh": s1_rh, "rhm": s1_rhm, "rt": s1_rt, "rl1": s1_rl1},
        "s2": {"gh": s2_gh, "ghm": s2_ghm, "gt": s2_gt, "gl1": s2_gl1, "bh": s2_bh, "bhm": s2_bhm, "bt": s2_bt, "bl1": s2_bl1},
        "s3": {"ah": s3_ah, "ahm": s3_ahm, "at": s3_at, "al1": s3_al1, "bh": s3_bh, "bhm": s3_bhm, "bt": s3_bt, "bl1": s3_bl1, "cats": s3_cats},
        "s4": {"h": s4_h, "hm": s4_hm, "t": s4_t, "d": s4_d, "y": s4_y, "l1": s4_l1},
        "s5": {"t": s5_t, "y": s5_y},
        "s6": {"apps": s6_apps},
    }

    # --- Strictly train-split data ---
    omni_emb = np.load(OMNI_EMB_NPZ, allow_pickle=False)["embs"].astype(np.float32)
    omni_st = _load_or_build_omni_struct_features()
    c_emb = torch.tensor(omni_emb, dtype=torch.float32)
    c_topo = torch.tensor(omni_st["topo"].astype(np.float32))
    c_y = torch.tensor(omni_st["y_logic"].astype(np.float32))
    c_ood_mask = omni_st["is_ood"].astype(bool)
    c_tr = np.where(~c_ood_mask)[0]
    c_ood = np.where(c_ood_mask)[0]
    omni_tr_pairs = _group_omni_train_pairs(c_tr, omni_st["pair_ids"], omni_st["directions"])

    v28_tr_rows = _load_jsonl(V28_TRAIN_JSONL)
    v28_tr_diffs = [_canonicalize_diff(r["diff"]) for r in v28_tr_rows]
    v28_tr_h, v28_tr_hm = _encode_hunks(enc, v28_tr_diffs, max_hunks=6)
    v28_tr_tp = np.stack([extract_zero_truncation_diff_topology(d) for d in v28_tr_diffs]).astype(np.float32)
    v28_tr_pairs = _group_v28_train_pairs(v28_tr_rows)

    # Train-split real OSS frontend diffs + V3.0e clean feature diffs in code-only mode (dom=None)
    feat_tr = [r for r in _load_jsonl(V30E_FEAT_JSONL) if r.get("split") == "train"]
    oss_fe_rows = oss_tr + feat_tr
    fe_diffs = [_canonicalize_diff(r["diff"]) for r in oss_fe_rows]
    fe_h, fe_hm = _encode_hunks(enc, fe_diffs, max_hunks=6)
    fe_t = np.stack([extract_zero_truncation_diff_topology(d) for d in fe_diffs]).astype(np.float32)
    fe_y = np.asarray([float(r["exec_fail"]) for r in oss_fe_rows], dtype=np.float32)
    # Build within-app clean vs buggy pairs for OSS frontend train apps
    fe_by_app: dict[str, dict[str, list[int]]] = {}
    for idx, r in enumerate(oss_fe_rows):
        bucket = "bad" if float(r["exec_fail"]) >= 0.5 else "good"
        fe_by_app.setdefault(str(r["app"]), {"good": [], "bad": []})[bucket].append(idx)
    fe_pairs: list[tuple[int, int]] = [
        (g, b) for d in fe_by_app.values() for g in d["good"] for b in d["bad"]
    ]
    print(f"[V3.1] Train sources: c_tr={len(c_tr)} omni_pairs={len(omni_tr_pairs)} v28_pairs={len(v28_tr_pairs)} "
          f"oss_fe={len(oss_fe_rows)} (pos={int(fe_y.sum())}, neg={int((fe_y==0).sum())}, pairs={len(fe_pairs)}) quad_tr={len(h1_tr)}", flush=True)

    q_tr_t = np.stack([np.asarray(h1_rows[i]["topo_24"], dtype=np.float32) for i in h1_tr]).astype(np.float32)
    q_tr_y = np.asarray([float(h1_rows[i]["exec_fail"]) for i in h1_tr], dtype=np.float32)
    q_tr_h = quad["h1_code"][h1_tr].astype(np.float32)
    q_tr_hm = quad["h1_cmask"][h1_tr].astype(bool)

    # Free encoder VRAM before training
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load frozen V3.0e checkpoint
    base_ckpt = torch.load(BASE_V30E_CKPT, map_location=device, weights_only=True)
    model = OmniWorldJEPAV3(OmniWorldV3Config(**dict(base_ckpt["config"]))).to(device)
    model.load_state_dict(base_ckpt["state_dict"], strict=True)
    before_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    before_metrics = _evaluate_all(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_tr=h1_tr, h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st,
    )
    print(f"[V3.1 Baseline V3.0e+NoisyOR] S1={before_metrics['s1_sealed_11']['acc']} S2+L1={before_metrics['s2_m4c2_24']['plus_l1_acc']} "
          f"S3+L1={before_metrics['s3_m1_cf120']['plus_l1_acc']} S4={before_metrics['s4_oss_dom_13']['roc_auc']} "
          f"M6+L1={before_metrics['macro_6_plus_l1']}", flush=True)

    # Freeze everything except pure residual Code-Adapter (code_direct_pool + code_direct_head)
    teacher = copy.deepcopy(model).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    for p in model.parameters():
        p.requires_grad_(False)
    code_mods = [model.code_direct_pool, model.code_direct_head]
    for mod in code_mods:
        assert mod is not None
        for p in mod.parameters():
            p.requires_grad_(True)
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    p0_map = {n: p.detach().clone() for n, p in trainable_named}
    n_trainable = sum(p.numel() for _, p in trainable_named)
    print(f"[V3.1] Trainable Code-Adapter params: {n_trainable:,} (L2-SP={args.l2_sp}, w_distill={args.w_distill})", flush=True)

    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.steps, eta_min=args.lr * 0.05)

    for ep in range(args.epochs):
        model.eval()
        for mod in code_mods:
            mod.train()
        ep_losses: list[float] = []
        for st_i in range(args.steps):
            opt.zero_grad(set_to_none=True)

            # (a) Full c_tr BCE + omni_tr_pairs rank (matching V3.0d code=None mixture)
            ci = rng.choice(c_tr, size=64, replace=True)
            use_sf = (st_i % 5 >= 2)  # 60% code=ht / 40% code=None
            ce_f = c_emb[ci].to(device)
            tp_f = c_topo[ci].to(device)
            y_f = c_y[ci].to(device).float()
            l_full = model.predict(code=ce_f if use_sf else None, act_code=ce_f, topo=tp_f, event_modality="code")["event_logit"].float()
            bce_full = F.binary_cross_entropy_with_logits(l_full, y_f)

            opi = rng.choice(len(omni_tr_pairs), size=24, replace=True)
            o_g = [omni_tr_pairs[j][0] for j in opi]
            o_b = [omni_tr_pairs[j][1] for j in opi]
            use_so = (st_i % 5 >= 2)  # 60% code=ht / 40% code=None
            oe_g, oe_b = c_emb[o_g].to(device), c_emb[o_b].to(device)
            ot_g, ot_b = c_topo[o_g].to(device), c_topo[o_b].to(device)
            lg_o = model.predict(code=oe_g if use_so else None, act_code=oe_g, topo=ot_g, event_modality="code")["event_logit"].float()
            lb_o = model.predict(code=oe_b if use_so else None, act_code=oe_b, topo=ot_b, event_modality="code")["event_logit"].float()
            bce_o = 0.5 * (F.binary_cross_entropy_with_logits(lg_o, torch.zeros_like(lg_o)) + F.binary_cross_entropy_with_logits(lb_o, torch.ones_like(lb_o)))
            rk_o = F.softplus(1.0 - (lb_o - lg_o)).mean()

            # (b) v28_train_diffs multi-hunk pairs
            vpi = rng.choice(len(v28_tr_pairs), size=16, replace=True)
            v_g = [v28_tr_pairs[j][0] for j in vpi]
            v_b = [v28_tr_pairs[j][1] for j in vpi]
            use_sv = (st_i % 5 >= 2)  # 60% code=ht / 40% code=None
            vh_g = torch.tensor(v28_tr_h[v_g], dtype=torch.float32, device=device)
            vhm_g = torch.tensor(v28_tr_hm[v_g], dtype=torch.bool, device=device)
            vt_g = torch.tensor(v28_tr_tp[v_g], dtype=torch.float32, device=device)
            vh_b = torch.tensor(v28_tr_h[v_b], dtype=torch.float32, device=device)
            vhm_b = torch.tensor(v28_tr_hm[v_b], dtype=torch.bool, device=device)
            vt_b = torch.tensor(v28_tr_tp[v_b], dtype=torch.float32, device=device)
            lg_v = model.predict(code=vh_g if use_sv else None, code_hunk_mask=vhm_g if use_sv else None, act_code=vh_g, act_hunk_mask=vhm_g, topo=vt_g, event_modality="code")["event_logit"].float()
            lb_v = model.predict(code=vh_b if use_sv else None, code_hunk_mask=vhm_b if use_sv else None, act_code=vh_b, act_hunk_mask=vhm_b, topo=vt_b, event_modality="code")["event_logit"].float()
            bce_v = 0.5 * (F.binary_cross_entropy_with_logits(lg_v, torch.zeros_like(lg_v)) + F.binary_cross_entropy_with_logits(lb_v, torch.ones_like(lb_v)))
            rk_v = F.softplus(1.0 - (lb_v - lg_v)).mean()

            # (c) Train-split OSS frontend + V3.0e clean feature diffs in code-only mode (dom=None)
            fi = rng.choice(len(oss_fe_rows), size=32, replace=True)
            use_sf2 = (st_i % 5 >= 2)
            fh_t = torch.tensor(fe_h[fi], dtype=torch.float32, device=device)
            fhm_t = torch.tensor(fe_hm[fi], dtype=torch.bool, device=device)
            ft_t = torch.tensor(fe_t[fi], dtype=torch.float32, device=device)
            fy_t = torch.tensor(fe_y[fi], dtype=torch.float32, device=device)
            lf_all = model.predict(code=fh_t if use_sf2 else None, code_hunk_mask=fhm_t if use_sf2 else None, act_code=fh_t, act_hunk_mask=fhm_t, topo=ft_t, event_modality="code")["event_logit"].float()
            bce_fe = F.binary_cross_entropy_with_logits(lf_all, fy_t)

            fpi = rng.choice(len(fe_pairs), size=16, replace=True)
            fg_i = [fe_pairs[j][0] for j in fpi]
            fb_i = [fe_pairs[j][1] for j in fpi]
            fgh = torch.tensor(fe_h[fg_i], dtype=torch.float32, device=device)
            fghm = torch.tensor(fe_hm[fg_i], dtype=torch.bool, device=device)
            fgt = torch.tensor(fe_t[fg_i], dtype=torch.float32, device=device)
            fbh = torch.tensor(fe_h[fb_i], dtype=torch.float32, device=device)
            fbhm = torch.tensor(fe_hm[fb_i], dtype=torch.bool, device=device)
            fbt = torch.tensor(fe_t[fb_i], dtype=torch.float32, device=device)
            lg_fe = model.predict(code=fgh if use_sf2 else None, code_hunk_mask=fghm if use_sf2 else None, act_code=fgh, act_hunk_mask=fghm, topo=fgt, event_modality="code")["event_logit"].float()
            lb_fe = model.predict(code=fbh if use_sf2 else None, code_hunk_mask=fbhm if use_sf2 else None, act_code=fbh, act_hunk_mask=fbhm, topo=fbt, event_modality="code")["event_logit"].float()
            rk_fe = F.softplus(1.5 - (lb_fe - lg_fe)).mean()

            # (d) Quad-modal train rows in code-only mode (dom=None)
            qi = rng.choice(len(h1_tr), size=24, replace=True)
            qh_t = torch.tensor(q_tr_h[qi], dtype=torch.float32, device=device)
            qhm_t = torch.tensor(q_tr_hm[qi], dtype=torch.bool, device=device)
            qt_t = torch.tensor(q_tr_t[qi], dtype=torch.float32, device=device)
            qy_t = torch.tensor(q_tr_y[qi], dtype=torch.float32, device=device)
            lq = model.predict(code=qh_t if use_sf2 else None, code_hunk_mask=qhm_t if use_sf2 else None, act_code=qh_t, act_hunk_mask=qhm_t, topo=qt_t, event_modality="code")["event_logit"].float()
            bce_q = F.binary_cross_entropy_with_logits(lq, qy_t)

            # (e) Train-only frozen-V3.0e logit distillation on c_tr, omni_tr_pairs & v28_tr + L2-SP anchor
            with torch.no_grad():
                tl_full = teacher.predict(code=ce_f if use_sf else None, act_code=ce_f, topo=tp_f, event_modality="code")["event_logit"].float()
                tlg_o = teacher.predict(code=oe_g if use_so else None, act_code=oe_g, topo=ot_g, event_modality="code")["event_logit"].float()
                tlb_o = teacher.predict(code=oe_b if use_so else None, act_code=oe_b, topo=ot_b, event_modality="code")["event_logit"].float()
                tlg_v = teacher.predict(code=vh_g if use_sv else None, code_hunk_mask=vhm_g if use_sv else None, act_code=vh_g, act_hunk_mask=vhm_g, topo=vt_g, event_modality="code")["event_logit"].float()
                tlb_v = teacher.predict(code=vh_b if use_sv else None, code_hunk_mask=vhm_b if use_sv else None, act_code=vh_b, act_hunk_mask=vhm_b, topo=vt_b, event_modality="code")["event_logit"].float()
            distill_loss = (
                0.50 * F.mse_loss(l_full, tl_full)
                + 0.25 * (F.mse_loss(lg_o, tlg_o) + F.mse_loss(lb_o, tlb_o))
                + 0.25 * (F.mse_loss(lg_v, tlg_v) + F.mse_loss(lb_v, tlb_v))
            )
            l2_sp_loss = sum(((p - p0_map[n]) ** 2).sum() for n, p in trainable_named)

            bce_code = 0.50 * bce_full + 0.22 * bce_o + 0.28 * bce_v
            bce_oss_q = 0.72 * bce_fe + 0.28 * bce_q
            rk = 0.30 * rk_o + 0.40 * rk_v + 0.30 * rk_fe
            loss = (
                (1.0 - args.w_oss) * bce_code
                + args.w_oss * bce_oss_q
                + args.w_rank * rk
                + args.w_distill * distill_loss
                + args.l2_sp * l2_sp_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_losses.append(float(loss.item()))
        if (ep + 1) in (1, 4, 8, 12, args.epochs):
            print(f"  [V3.1 ep {ep+1:02d}/{args.epochs}] loss={np.mean(ep_losses):.4f}", flush=True)

    # Post-hoc train-only Platt calibration strictly on code=None + class-balanced oss_fe (min_temp=1.0)
    model.eval()
    with torch.no_grad():
        cal_ci = rng.choice(c_tr, size=min(2048, len(c_tr)), replace=False)
        cal_lc = model.predict(code=None, act_code=c_emb[cal_ci].to(device), topo=c_topo[cal_ci].to(device), event_modality="code")["event_logit"].float()
        cal_yc = c_y[cal_ci].to(device).float()

        cal_lv_parts: list[torch.Tensor] = []
        for s in range(0, len(v28_tr_rows), 64):
            e = s + 64
            cal_lv_parts.append(
                model.predict(
                    code=None,
                    act_code=torch.tensor(v28_tr_h[s:e], device=device),
                    act_hunk_mask=torch.tensor(v28_tr_hm[s:e], device=device),
                    topo=torch.tensor(v28_tr_tp[s:e], device=device),
                    event_modality="code",
                )["event_logit"].float()
            )
        cal_lv = torch.cat(cal_lv_parts, dim=0)
        cal_yv = torch.tensor([1.0 if r["direction"] == "reverse_bug" else 0.0 for r in v28_tr_rows], device=device)

        fe_pos_idx = np.where(fe_y >= 0.5)[0]
        fe_neg_idx = np.where(fe_y < 0.5)[0]
        n_bal = min(len(fe_pos_idx), len(fe_neg_idx))
        cal_fe_idx = np.concatenate([
            rng.choice(fe_pos_idx, size=n_bal, replace=False),
            rng.choice(fe_neg_idx, size=n_bal, replace=False),
        ])
        cal_lfe = model.predict(
            code=None,
            act_code=torch.tensor(fe_h[cal_fe_idx], device=device),
            act_hunk_mask=torch.tensor(fe_hm[cal_fe_idx], device=device),
            topo=torch.tensor(fe_t[cal_fe_idx], device=device),
            event_modality="code",
        )["event_logit"].float()
        cal_yfe = torch.tensor(fe_y[cal_fe_idx], device=device)

        cal_logits = torch.cat([cal_lc, cal_lv, cal_lfe], dim=0)
        cal_labels = torch.cat([cal_yc, cal_yv, cal_yfe], dim=0)

    c_temp, c_bias = _fit_platt_on_train(model, "code", cal_logits, cal_labels, fit_bias=True, min_temp=1.0)
    print(f"  [V3.1 Code Calibration (code_none_balanced_train)] T={c_temp} bias={c_bias}", flush=True)

    after_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    drift = _max_non_code_drift(before_sd, after_sd)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0

    after_metrics = _evaluate_all(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_tr=h1_tr, h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st,
    )

    gates = {
        "gate_zero_non_code_drift": bool(drift <= 1e-6),
        "gate_s1_sealed11": bool(after_metrics["s1_sealed_11"]["acc"] >= 0.9080),
        "gate_s2_m4c2_l1": bool(after_metrics["s2_m4c2_24"]["plus_l1_acc"] >= 0.8333),
        "gate_s3_m1_cf120_l1": bool(after_metrics["s3_m1_cf120"]["plus_l1_acc"] >= 0.8800),
        "gate_code_4repo": bool(after_metrics["code_4repo_7761_auc"] >= before_metrics["code_4repo_7761_auc"] - 0.005),
        "gate_dom_quad_plan": bool(
            after_metrics["s4_oss_dom_13"]["roc_auc"] >= 0.9660
            and after_metrics["s5_quad_h1"]["quad_all4_auc"] >= 0.9850
            and after_metrics["s6_forward_h2"]["rate"] == 1.0
        ),
        "gate_macro6_l1": bool(after_metrics["macro_6_plus_l1"] >= 0.9200),
        "gate_health": bool(after_metrics["r_eff"] >= 12.0 and peak_vram_mib < 8192.0),
    }
    promoted = all(gates.values()) and not args.dry_run
    run_id = uuid.uuid4().hex[:12]

    if promoted:
        fd = _acquire_lock(LOCK_FILE)
        try:
            tmp_ckpt = OUT_CKPT.parent / f".{OUT_CKPT.name}.{run_id}.tmp"
            extra = dict(base_ckpt.get("extra") or {})
            extra.update({
                "version": "v3.1_code_cal_noisy_or",
                "run_id": run_id,
                "base_ckpt": BASE_V30E_CKPT.name,
                "l1_fusion": "noisy_or",
                "code_calibration": {"temperature": c_temp, "bias": c_bias, "min_temp": 1.0, "calibration_mode": "code_none_balanced_train"},
                "trainable_params": n_trainable,
                "max_abs_non_code_drift": drift,
            })
            model.save_checkpoint(tmp_ckpt, extra=extra)
            os.replace(tmp_ckpt, OUT_CKPT)
        finally:
            _release_lock(fd, LOCK_FILE)
        print(f"[V3.1] PROMOTED {OUT_CKPT.name} (run_id={run_id}, {OUT_CKPT.stat().st_size / (1024*1024):.2f} MiB)", flush=True)
    else:
        print(f"[V3.1] NOT PROMOTED (gates={sum(gates.values())}/{len(gates)}): {gates}", flush=True)

    report = {
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "promoted": promoted,
        "args": vars(args),
        "base_checkpoint": str(BASE_V30E_CKPT.relative_to(REPO_ROOT)),
        "output_checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)) if promoted else None,
        "trainable_params": n_trainable,
        "max_abs_non_code_drift": drift,
        "peak_vram_mib": peak_vram_mib,
        "code_calibration": {"temperature": c_temp, "bias": c_bias, "min_temp": 1.0, "calibration_mode": "code_none_balanced_train"},
        "gates": gates,
        "before_v30e_noisy_or": before_metrics,
        "after_v31_noisy_or": after_metrics,
    }
    _atomic_write_json(OUT_JSON, report)
    print(json.dumps({
        "promoted": promoted,
        "gates_passed": f"{sum(gates.values())}/{len(gates)}",
        "gates": gates,
        "before_m6_l1": before_metrics["macro_6_plus_l1"],
        "after_m6_l1": after_metrics["macro_6_plus_l1"],
        "after_s1": after_metrics["s1_sealed_11"],
        "after_s2": after_metrics["s2_m4c2_24"],
        "after_s3": {k: v for k, v in after_metrics["s3_m1_cf120"].items() if k != "by_category"},
        "after_s3_cats": after_metrics["s3_m1_cf120"]["by_category"],
        "after_code4repo_auc": after_metrics["code_4repo_7761_auc"],
        "drift": drift,
        "elapsed_sec": report["elapsed_sec"],
    }, indent=2, ensure_ascii=False), flush=True)


def compute_unified_diff_nl(a: str, b: str, fname: str) -> str:
    """Match legacy M4-C2 diff format cleanly."""
    from jepa_world_model.v27_observer import compute_unified_diff
    return compute_unified_diff(a, b, fname)


if __name__ == "__main__":
    main()
