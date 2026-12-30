"""V3.5 Spec/Contract-Aware Context Modality (`Spec-Contract-24` + Gated Code/DOM Spec Adapter).

Initializes cleanly from promoted `data/code_jepa_v34_omni.pt` with
`enable_code_spec_adapter=True, code_spec_dim=24` (zero-init -> bit-for-bit V3.4 parity at step 0
and whenever `spec_text=""` / `code_spec=None`).
Every V3.4 parameter stays 100% frozen (`max_abs_v34_drift == 0.0`).

Stage 1 (`code_spec_head`): All 28 train repos (12 GF + 8 MF + 8 new SC repos, n=296)
  -> strictly train-only 4-fold stratified Group-CV Platt auto-cal (`--target-oof-fpr 0.125`).
Stage 2 (`code_spec_dom_head`): 4 real Edge-CDP-probed `SC_FE_*` HTML train repos (n=40 real `dom_0`)
  -> strictly train-only 4-fold LORO Group-CV Platt auto-cal (`--target-oof-fpr 0.125`).

Evaluates ONCE on:
  1. `S1-S6` + `code_4repo` (`no_spec`, `Macro-6+L1 >= 0.9315`, `drift == 0.0`)
  2. `V3.2` single-file OOD (`no_spec` parity vs `with_spec`)
  3. `V3.4` multi-file OOD (`no_spec` parity vs `with_spec`)
  4. Combined 8-repo OOD (`with_spec` vs `V3.4`)
  5. Strictly held-out `Live72` archived real LLM candidates (`no_spec` parity vs `with_spec`
     using verbatim `ALL_V31_TASKS[i]["prompt"]`, 0 paid APIs).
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
    extract_code_spec_contract_telemetry,
    extract_zero_truncation_diff_topology,
)
from jepa_world_model.v27_world_model import evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import (  # noqa: E402
    OmniWorldJEPAV3,
    OmniWorldV3Config,
    _MonotonicSpecResidualHead,
    score_with_orthogonal_l1,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v27_m3c import _load_or_build_omni_struct_features  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import V28_SEALED_JSONL, _group_sealed_pairs, _load_jsonl  # noqa: E402
from train_v30b_oss_dom_continual import (  # noqa: E402
    CAND_MUTS,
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
from train_v31_code_adapter import _acquire_lock, _release_lock, compute_unified_diff_nl  # noqa: E402
from train_v33_ast_context_adapter import _auto_fit_platt_on_oof  # noqa: E402
from train_v34_delta_ast_multifile import _evaluate_s1_s6  # noqa: E402
from v31_live_showdown_tasks import ALL_V31_TASKS  # noqa: E402

BASE_V34_CKPT = REPO_ROOT / "data" / "code_jepa_v34_omni.pt"
SC_JSONL = REPO_ROOT / "data" / "v35_spec_contract_exec_corpus.jsonl"
LIVE72_JSONL = REPO_ROOT / "data" / "v33_live_showdown_candidates.jsonl"
V34_REPORT_JSON = REPO_ROOT / "docs" / "v30" / "v34_delta_ast_multifile_report.json"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v35_omni.pt"
LOCK_FILE = REPO_ROOT / "data" / ".v35_publish.lock"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v35_spec_contract_report.json"


def _max_v34_drift(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> float:
    mx = 0.0
    for k, v0 in before.items():
        if k.startswith("code_spec_"):
            continue
        if k not in after:
            continue
        diff = float((v0.float() - after[k].float()).abs().max().item())
        if diff > mx:
            mx = diff
    return mx


def _stratified_4folds_v35(rows: list[dict[str, Any]], idx: np.ndarray) -> list[set[str]]:
    buckets: dict[str, list[str]] = {}
    for i in idx:
        r = rows[i]
        rid = str(r["repo_id"])
        pfx = rid.split("_", 2)[:2]
        bkey = "_".join(pfx)
        buckets.setdefault(bkey, [])
        if rid not in buckets[bkey]:
            buckets[bkey].append(rid)
    folds: list[set[str]] = [set() for _ in range(4)]
    k = 0
    for bk in sorted(buckets.keys()):
        for rid in sorted(buckets[bk]):
            folds[k % 4].add(rid)
            k += 1
    return folds


def _make_pairs(rows: list[dict[str, Any]], idxs: np.ndarray, y: np.ndarray) -> list[tuple[int, int]]:
    by_r: dict[str, dict[int, list[int]]] = {}
    for j in idxs:
        by_r.setdefault(str(rows[j]["repo_id"]), {0: [], 1: []})[int(y[j])].append(int(j))
    return [(g, b) for d in by_r.values() for g in d[0] for b in d[1]]


def _run_spec_4fold_cv(
    rows: list[dict[str, Any]],
    tr_idx: np.ndarray,
    base_cal_logits: torch.Tensor,
    x27_t: torch.Tensor,
    y_all: np.ndarray,
    *,
    scale_base: bool,
    steps: int,
    lr: float,
    wd: float,
    pos_weight: float,
    w_rank: float,
    rank_margin: float,
    device: torch.device,
    seed: int = 2027,
) -> tuple[np.ndarray, list[list[str]]]:
    folds = _stratified_4folds_v35(rows, tr_idx)
    repos = np.asarray([str(rows[i]["repo_id"]) for i in tr_idx])
    oof_raw = np.zeros(len(tr_idx), dtype=np.float32)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pw = torch.tensor(float(pos_weight), device=device)

    for vs in folds:
        vm = np.asarray([r in vs for r in repos])
        fi, vi = tr_idx[~vm], tr_idx[vm]
        f_clean, f_bug = fi[y_all[fi] < 0.5], fi[y_all[fi] >= 0.5]
        pairs = _make_pairs(rows, fi, y_all)

        head = _MonotonicSpecResidualHead(scale_base=scale_base).to(device)
        with torch.no_grad():
            head.out_scale.fill_(1.0)
        head.out_scale.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

        for _ in range(steps):
            head.train()
            opt.zero_grad(set_to_none=True)
            bi = np.concatenate([rng.choice(f_clean, size=16, replace=True), rng.choice(f_bug, size=16, replace=True)])
            lg = head(base_cal_logits[bi], x27_t[bi])
            bce = F.binary_cross_entropy_with_logits(lg, torch.tensor(y_all[bi], device=device), pos_weight=pw)
            loss = bce
            if pairs:
                pi = rng.choice(len(pairs), size=24, replace=True)
                gg = [pairs[j][0] for j in pi]
                gb = [pairs[j][1] for j in pi]
                rk = F.softplus(rank_margin - (head(base_cal_logits[gb], x27_t[gb]) - head(base_cal_logits[gg], x27_t[gg]))).mean()
                loss = loss + w_rank * rk
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            sched.step()
        head.eval()
        with torch.no_grad():
            oof_raw[vm] = head(base_cal_logits[vi], x27_t[vi]).cpu().numpy()
    return oof_raw, [sorted(f) for f in folds]


def _metrics_from_risks(sc: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    yi = (y >= 0.5).astype(int)
    return {
        "n_rows": int(len(y)),
        "n_pos": int((yi == 1).sum()),
        "n_neg": int((yi == 0).sum()),
        "roc_auc": round(float(roc_auc_score(yi, sc)), 4) if len(set(yi.tolist())) == 2 else 0.0,
        "acc_at_0_5": round(float(np.mean((sc >= 0.5) == (yi == 1))), 4),
        "tpr_at_0_72": round(float(np.mean(sc[yi == 1] >= 0.72)), 4),
        "fpr_at_0_72": round(float(np.mean(sc[yi == 0] >= 0.72)), 4),
        "mean_risk_clean": round(float(sc[yi == 0].mean()), 4),
        "mean_risk_bug": round(float(sc[yi == 1].mean()), 4),
        "ece": _compute_ece(sc, y),
    }


@torch.no_grad()
def _score_pack_v35(
    model: OmniWorldJEPAV3,
    pk: dict[str, np.ndarray],
    device: torch.device,
    *,
    use_spec: bool,
) -> dict[str, Any]:
    model.eval()
    risks = np.zeros(len(pk["y"]), dtype=np.float64)
    for s in range(0, len(pk["y"]), 64):
        e = s + 64
        sp = torch.tensor(pk["spec"][s:e], device=device) if use_spec else None
        se = torch.tensor(pk["spec_emb"][s:e], device=device) if use_spec else None
        o = model.predict(
            code=torch.tensor(pk["ctx_h"][s:e], device=device),
            code_hunk_mask=torch.tensor(pk["ctx_hm"][s:e], device=device),
            act_code=torch.tensor(pk["act_h"][s:e], device=device),
            act_hunk_mask=torch.tensor(pk["act_hm"][s:e], device=device),
            topo=torch.tensor(pk["topo"][s:e], device=device),
            code_ast=torch.tensor(pk["ast"][s:e], device=device),
            code_spec=sp,
            spec_emb=se,
            event_modality="code",
        )
        risks[s:e] = o["event_risk"].cpu().numpy().astype(np.float64)
    pm = pk["is_py"]
    fm = ~pm
    return {
        "all": _metrics_from_risks(risks, pk["y"]),
        "py": _metrics_from_risks(risks[pm], pk["y"][pm]),
        "fe_js": _metrics_from_risks(risks[fm], pk["y"][fm]),
    }


@torch.no_grad()
def _score_live72_v35(
    model: OmniWorldJEPAV3,
    live_rows: list[dict[str, Any]],
    l_pk: dict[str, np.ndarray],
    device: torch.device,
    *,
    use_spec: bool,
) -> dict[str, Any]:
    model.eval()
    y_fail = l_pk["y"]
    is_py = l_pk["is_py"]
    co_risks = np.zeros(len(live_rows), dtype=np.float64)
    dom_risks = np.zeros(len(live_rows), dtype=np.float64)

    for i, r in enumerate(live_rows):
        ch = torch.tensor(l_pk["ctx_h"][i : i + 1], device=device)
        chm = torch.tensor(l_pk["ctx_hm"][i : i + 1], device=device)
        ah = torch.tensor(l_pk["act_h"][i : i + 1], device=device)
        ahm = torch.tensor(l_pk["act_hm"][i : i + 1], device=device)
        tp = torch.tensor(l_pk["topo"][i : i + 1], device=device)
        av = torch.tensor(l_pk["ast"][i : i + 1], device=device)
        sp = torch.tensor(l_pk["spec"][i : i + 1], device=device) if use_spec else None
        se = torch.tensor(l_pk["spec_emb"][i : i + 1], device=device) if use_spec else None

        o_co = model.predict(code=ch, code_hunk_mask=chm, act_code=ah, act_hunk_mask=ahm, topo=tp, code_ast=av, code_spec=sp, spec_emb=se, event_modality="code")
        co_risks[i] = float(score_with_orthogonal_l1(float(o_co["event_risk"].item()), r["diff"])["combined_risk"])
        if r.get("dom_0") is not None:
            dom_t = torch.tensor(np.asarray(r["dom_0"], dtype=np.float32)[None, :], device=device)
            o_d = model.predict(code=ch, code_hunk_mask=chm, dom=dom_t, act_code=ah, act_hunk_mask=ahm, topo=tp, code_ast=av, code_spec=sp, spec_emb=se, event_modality="dom")
            dom_risks[i] = float(score_with_orthogonal_l1(float(o_d["event_risk"].item()), r["diff"])["combined_risk"])
        else:
            dom_risks[i] = co_risks[i]

    def _s(mask: np.ndarray, sc: np.ndarray) -> dict[str, Any]:
        yy = y_fail[mask]
        ss = sc[mask]
        yi = (yy >= 0.5).astype(int)
        return {
            "n_candidates": int(len(yy)),
            "n_pass": int((yi == 0).sum()),
            "n_fail": int((yi == 1).sum()),
            "roc_auc": round(float(roc_auc_score(yi, ss)), 4),
            "acc_at_0_5": round(float(np.mean((ss >= 0.5) == (yi == 1))), 4),
            "tpr_at_0_72": round(float(np.mean(ss[yi == 1] >= 0.72)), 4),
            "fpr_at_0_72": round(float(np.mean(ss[yi == 0] >= 0.72)), 4),
            "ece": _compute_ece(ss, yy),
            "mean_risk_pass": round(float(ss[yi == 0].mean()), 4),
            "mean_risk_fail": round(float(ss[yi == 1].mean()), 4),
        }

    groups: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(live_rows):
        groups.setdefault((r["model"], r["id"]), []).append(i)
    bo3_dom = sum(1 for idxs in groups.values() if live_rows[min(idxs, key=lambda j: (dom_risks[j], live_rows[j]["ck"]))]["pass"]) / max(1, len(groups))
    bo3_co = sum(1 for idxs in groups.values() if live_rows[min(idxs, key=lambda j: (co_risks[j], live_rows[j]["ck"]))]["pass"]) / max(1, len(groups))
    all_m = np.ones(len(live_rows), dtype=bool)
    return {
        "overall_dom_mode": _s(all_m, dom_risks),
        "overall_code_only_mode": _s(all_m, co_risks),
        "python_only": _s(is_py, co_risks),
        "html_code_only_no_dom": _s(~is_py, co_risks),
        "html_dom_probed": _s(~is_py, dom_risks),
        "best_of_3_dom": round(float(bo3_dom), 4),
        "best_of_3_code_only": round(float(bo3_co), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-steps", type=int, default=260)
    parser.add_argument("--code-lr", type=float, default=4e-2)
    parser.add_argument("--code-wd", type=float, default=1e-2)
    parser.add_argument("--code-pos-weight", type=float, default=0.70)
    parser.add_argument("--dom-steps", type=int, default=200)
    parser.add_argument("--dom-lr", type=float, default=5e-2)
    parser.add_argument("--dom-wd", type=float, default=1e-2)
    parser.add_argument("--dom-pos-weight", type=float, default=0.70)
    parser.add_argument("--target-oof-fpr", type=float, default=0.125)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[V3.5 Spec-Contract-24] Loading UniXcoder & datasets on {device} (target_oof_fpr={args.target_oof_fpr}) ...", flush=True)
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

    oss_ood = [r for r in _load_jsonl(OSS_JSONL) if r["split"] == "ood"]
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

    # --- Load V3.5 Spec-Contract Corpus & Strictly Held-Out Live72 ---
    sc_all = _load_jsonl(SC_JSONL)
    tr_rows = [r for r in sc_all if r["split"] == "train"]
    v32_oo_rows = [r for r in sc_all if r["split"] == "ood" and r["source"] == "v32_greenfield_exec_corpus.jsonl"]
    v34_oo_rows = [r for r in sc_all if r["split"] == "ood" and r["source"] == "v34_multifile_fullstack_exec_corpus.jsonl"]
    dom_tr_rows = [r for r in tr_rows if r.get("dom_0") is not None]

    def _pack_sc(rs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        ch, chm = _encode_hunks(enc, [r["starter_code"] for r in rs], max_hunks=4)
        ah, ahm = _encode_hunks(enc, [r["diff"] or "empty" for r in rs], max_hunks=6)
        se = _encode_hunks(enc, [r["spec_text"] for r in rs], max_hunks=1)[0][:, 0, :].astype(np.float32)
        return {
            "ctx_h": ch, "ctx_hm": chm, "act_h": ah, "act_hm": ahm,
            "topo": np.stack([np.asarray(r["topo_24"], dtype=np.float32) for r in rs]).astype(np.float32),
            "ast": np.stack([extract_code_delta_ast_telemetry(r["diff"], current_code=r["starter_code"]) for r in rs]).astype(np.float32),
            "spec": np.stack([extract_code_spec_contract_telemetry(r["spec_text"], r["diff"], current_code=r["starter_code"]) for r in rs]).astype(np.float32),
            "spec_emb": se,
            "y": np.asarray([float(r["exec_fail"]) for r in rs], dtype=np.float32),
            "is_py": np.asarray([r["kind"] == "py" for r in rs], dtype=bool),
        }

    tr_pk = _pack_sc(tr_rows)
    v32_oo_pk = _pack_sc(v32_oo_rows)
    v34_oo_pk = _pack_sc(v34_oo_rows)
    dom_tr_pk = _pack_sc(dom_tr_rows)
    dom_tr_d = _pad_dom_to_20(np.stack([np.asarray(r["dom_0"], dtype=np.float32) for r in dom_tr_rows]))

    task_prompts = {t["id"]: t["prompt"] for t in ALL_V31_TASKS}
    live_rows = _load_jsonl(LIVE72_JSONL)
    l_ch, l_chm = _encode_hunks(enc, [r["starter_bundle"] for r in live_rows], max_hunks=4)
    l_ah, l_ahm = _encode_hunks(enc, [r["diff"] or "empty" for r in live_rows], max_hunks=6)
    l_tp = np.stack([extract_zero_truncation_diff_topology(r["diff"]) for r in live_rows]).astype(np.float32)
    l_ast = np.stack([extract_code_delta_ast_telemetry(r["diff"], current_code=r["starter_bundle"]) for r in live_rows]).astype(np.float32)
    l_spec = np.stack([extract_code_spec_contract_telemetry(task_prompts[r["id"]], r["diff"], current_code=r["starter_bundle"]) for r in live_rows]).astype(np.float32)
    l_spec_emb = _encode_hunks(enc, [task_prompts[r["id"]] for r in live_rows], max_hunks=1)[0][:, 0, :].astype(np.float32)
    l_pk = {
        "ctx_h": l_ch, "ctx_hm": l_chm, "act_h": l_ah, "act_hm": l_ahm,
        "topo": l_tp, "ast": l_ast, "spec": l_spec, "spec_emb": l_spec_emb,
        "y": np.asarray([0.0 if r["pass"] else 1.0 for r in live_rows], dtype=np.float32),
        "is_py": np.asarray([r["kind"] == "py" for r in live_rows], dtype=bool),
    }

    print(
        f"[V3.5] Train: code_repos={len({r['repo_id'] for r in tr_rows})} (n={len(tr_rows)}), "
        f"dom_repos={len({r['repo_id'] for r in dom_tr_rows})} (n={len(dom_tr_rows)}) | "
        f"Held-out OOD: V3.2={len(v32_oo_rows)}, V3.4={len(v34_oo_rows)}, Live72={len(live_rows)}",
        flush=True,
    )
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load promoted V3.4 checkpoint with zero-init V3.5 spec adapters
    base_ckpt = torch.load(BASE_V34_CKPT, map_location=device, weights_only=True)
    cfg_dict = dict(base_ckpt["config"])
    cfg_dict["enable_code_spec_adapter"] = True
    cfg_dict["code_spec_dim"] = 24
    model = OmniWorldJEPAV3(OmniWorldV3Config(**cfg_dict)).to(device)
    missing, unexpected = model.load_state_dict(base_ckpt["state_dict"], strict=False)
    assert all(k.startswith("code_spec_") for k in missing) and not unexpected, (missing, unexpected)
    before_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()

    # Check baseline V3.4 no_spec metrics
    before_s = _evaluate_s1_s6(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st,
    )
    v34_ref_v32 = _score_pack_v35(model, v32_oo_pk, device, use_spec=False)
    v34_ref_v34 = _score_pack_v35(model, v34_oo_pk, device, use_spec=False)
    v34_ref_l72 = _score_live72_v35(model, live_rows, l_pk, device, use_spec=False)

    # Precompute frozen V3.4 calibrated logits on train sets (code + DOM)
    with torch.no_grad():
        code_bl_list = []
        for s in range(0, len(tr_rows), 64):
            e = s + 64
            o = model.predict(
                code=torch.tensor(tr_pk["ctx_h"][s:e], device=device),
                code_hunk_mask=torch.tensor(tr_pk["ctx_hm"][s:e], device=device),
                act_code=torch.tensor(tr_pk["act_h"][s:e], device=device),
                act_hunk_mask=torch.tensor(tr_pk["act_hm"][s:e], device=device),
                topo=torch.tensor(tr_pk["topo"][s:e], device=device),
                code_ast=torch.tensor(tr_pk["ast"][s:e], device=device),
                event_modality="code",
            )
            code_bl_list.append(o["calibrated_logit"].float())
        tr_code_bl = torch.cat(code_bl_list)
        tr_spec_t = torch.tensor(tr_pk["spec"], device=device)
        tr_sem_t = OmniWorldJEPAV3._compute_spec_semantic_alignment(
            torch.tensor(tr_pk["spec_emb"], device=device),
            torch.tensor(tr_pk["act_h"], device=device),
            torch.tensor(tr_pk["act_hm"], device=device),
            torch.tensor(tr_pk["ctx_h"], device=device),
            torch.tensor(tr_pk["ctx_hm"], device=device),
        )
        tr_x27_t = torch.cat([tr_spec_t, tr_sem_t], dim=-1)

        dom_bl_list = []
        for s in range(0, len(dom_tr_rows), 64):
            e = s + 64
            o = model.predict(
                code=torch.tensor(dom_tr_pk["ctx_h"][s:e], device=device),
                code_hunk_mask=torch.tensor(dom_tr_pk["ctx_hm"][s:e], device=device),
                dom=torch.tensor(dom_tr_d[s:e], device=device),
                act_code=torch.tensor(dom_tr_pk["act_h"][s:e], device=device),
                act_hunk_mask=torch.tensor(dom_tr_pk["act_hm"][s:e], device=device),
                topo=torch.tensor(dom_tr_pk["topo"][s:e], device=device),
                event_modality="dom",
            )
            dom_bl_list.append(o["calibrated_logit"].float())
        dom_tr_bl = torch.cat(dom_bl_list)
        dom_tr_spec_t = torch.tensor(dom_tr_pk["spec"], device=device)
        dom_tr_sem_t = OmniWorldJEPAV3._compute_spec_semantic_alignment(
            torch.tensor(dom_tr_pk["spec_emb"], device=device),
            torch.tensor(dom_tr_pk["act_h"], device=device),
            torch.tensor(dom_tr_pk["act_hm"], device=device),
            torch.tensor(dom_tr_pk["ctx_h"], device=device),
            torch.tensor(dom_tr_pk["ctx_hm"], device=device),
        )
        dom_tr_x27_t = torch.cat([dom_tr_spec_t, dom_tr_sem_t], dim=-1)

    tr_all_idx = np.arange(len(tr_rows))
    dom_all_idx = np.arange(len(dom_tr_rows))
    v34_tr_auc = round(float(roc_auc_score(tr_pk["y"], tr_code_bl.cpu().numpy())), 4)
    v34_dom_tr_auc = round(float(roc_auc_score(dom_tr_pk["y"], dom_tr_bl.cpu().numpy())), 4)

    # Strictly train-only 4-fold stratified Group-CV auto-calibration
    code_oof, code_folds = _run_spec_4fold_cv(
        tr_rows, tr_all_idx, tr_code_bl, tr_x27_t, tr_pk["y"],
        scale_base=False, steps=args.code_steps, lr=args.code_lr, wd=args.code_wd,
        pos_weight=args.code_pos_weight, w_rank=0.45, rank_margin=1.2,
        device=device, seed=args.seed,
    )
    zero_p = torch.zeros(1, device=device)
    code_dlt, code_db, code_eff_t, code_eff_b, code_nw, code_cv = _auto_fit_platt_on_oof(
        code_oof, tr_pk["y"], zero_p, zero_p, target_oof_fpr=args.target_oof_fpr,
    )
    code_cv["v34_no_spec_train_auc"] = v34_tr_auc
    code_cv["n_train_repos"] = len({r["repo_id"] for r in tr_rows})
    code_cv["folds"] = code_folds
    print(f"[V3.5 Code Spec 4-Fold Stratified Group-CV] { {k: v for k, v in code_cv.items() if k not in ('sweep', 'folds')} }", flush=True)

    dom_oof, dom_folds = _run_spec_4fold_cv(
        dom_tr_rows, dom_all_idx, dom_tr_bl, dom_tr_x27_t, dom_tr_pk["y"],
        scale_base=True, steps=args.dom_steps, lr=args.dom_lr, wd=args.dom_wd,
        pos_weight=args.dom_pos_weight, w_rank=0.45, rank_margin=1.2,
        device=device, seed=args.seed,
    )
    dom_dlt, dom_db, dom_eff_t, dom_eff_b, dom_nw, dom_cv = _auto_fit_platt_on_oof(
        dom_oof, dom_tr_pk["y"], zero_p, zero_p, target_oof_fpr=args.target_oof_fpr,
    )
    dom_cv["v34_no_spec_dom_train_auc"] = v34_dom_tr_auc
    dom_cv["n_train_dom_repos"] = len({r["repo_id"] for r in dom_tr_rows})
    dom_cv["folds"] = dom_folds
    print(f"[V3.5 DOM Spec 4-Fold LORO Group-CV] { {k: v for k, v in dom_cv.items() if k not in ('sweep', 'folds')} }", flush=True)

    # Final Stage 1 fit: code_spec_head (_MonotonicSpecResidualHead, scale_base=False)
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        model.code_spec_head.out_scale.fill_(1.0)
    model.code_spec_head.out_scale.requires_grad_(False)
    for name, p in model.code_spec_head.named_parameters():
        if name != "out_scale":
            p.requires_grad_(True)
    opt_c = torch.optim.AdamW([p for p in model.code_spec_head.parameters() if p.requires_grad], lr=args.code_lr, weight_decay=args.code_wd)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=args.code_steps, eta_min=args.code_lr * 0.05)
    c_clean = np.where(tr_pk["y"] < 0.5)[0]
    c_bug = np.where(tr_pk["y"] >= 0.5)[0]
    c_pairs = _make_pairs(tr_rows, tr_all_idx, tr_pk["y"])
    c_pw = torch.tensor(float(args.code_pos_weight), device=device)
    model.eval()
    model.code_spec_head.train()
    for _ in range(args.code_steps):
        opt_c.zero_grad(set_to_none=True)
        bi = np.concatenate([rng.choice(c_clean, size=16, replace=True), rng.choice(c_bug, size=16, replace=True)])
        lg = model.code_spec_head(tr_code_bl[bi], tr_x27_t[bi])
        bce = F.binary_cross_entropy_with_logits(lg, torch.tensor(tr_pk["y"][bi], device=device), pos_weight=c_pw)
        pi = rng.choice(len(c_pairs), size=24, replace=True)
        gg = [c_pairs[j][0] for j in pi]
        gb = [c_pairs[j][1] for j in pi]
        rk = F.softplus(1.2 - (model.code_spec_head(tr_code_bl[gb], tr_x27_t[gb]) - model.code_spec_head(tr_code_bl[gg], tr_x27_t[gg]))).mean()
        (bce + 0.45 * rk).backward()
        torch.nn.utils.clip_grad_norm_(model.code_spec_head.parameters(), 2.0)
        opt_c.step()
        sched_c.step()
    with torch.no_grad():
        model.code_spec_log_temp.fill_(code_dlt)
        model.code_spec_logit_bias.fill_(code_db)

    # Final Stage 2 fit: code_spec_dom_head (_MonotonicSpecResidualHead, scale_base=True)
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        model.code_spec_dom_head.out_scale.fill_(1.0)
    model.code_spec_dom_head.out_scale.requires_grad_(False)
    for name, p in model.code_spec_dom_head.named_parameters():
        if name != "out_scale":
            p.requires_grad_(True)
    opt_d = torch.optim.AdamW([p for p in model.code_spec_dom_head.parameters() if p.requires_grad], lr=args.dom_lr, weight_decay=args.dom_wd)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.dom_steps, eta_min=args.dom_lr * 0.05)
    d_clean = np.where(dom_tr_pk["y"] < 0.5)[0]
    d_bug = np.where(dom_tr_pk["y"] >= 0.5)[0]
    d_pairs = _make_pairs(dom_tr_rows, dom_all_idx, dom_tr_pk["y"])
    d_pw = torch.tensor(float(args.dom_pos_weight), device=device)
    model.eval()
    model.code_spec_dom_head.train()
    for _ in range(args.dom_steps):
        opt_d.zero_grad(set_to_none=True)
        bi = np.concatenate([rng.choice(d_clean, size=16, replace=True), rng.choice(d_bug, size=16, replace=True)])
        lg = model.code_spec_dom_head(dom_tr_bl[bi], dom_tr_x27_t[bi])
        bce = F.binary_cross_entropy_with_logits(lg, torch.tensor(dom_tr_pk["y"][bi], device=device), pos_weight=d_pw)
        pi = rng.choice(len(d_pairs), size=24, replace=True)
        gg = [d_pairs[j][0] for j in pi]
        gb = [d_pairs[j][1] for j in pi]
        rk = F.softplus(1.2 - (model.code_spec_dom_head(dom_tr_bl[gb], dom_tr_x27_t[gb]) - model.code_spec_dom_head(dom_tr_bl[gg], dom_tr_x27_t[gg]))).mean()
        (bce + 0.45 * rk).backward()
        torch.nn.utils.clip_grad_norm_(model.code_spec_dom_head.parameters(), 2.0)
        opt_d.step()
        sched_d.step()
    with torch.no_grad():
        model.code_spec_dom_log_temp.fill_(dom_dlt)
        model.code_spec_dom_logit_bias.fill_(dom_db)

    model.eval()
    after_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    drift = _max_v34_drift(before_sd, after_sd)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    n_code_p = sum(p.numel() for p in model.code_spec_head.parameters())
    n_dom_p = sum(p.numel() for p in model.code_spec_dom_head.parameters())
    n_trainable = n_code_p + n_dom_p + 4

    after_s = _evaluate_s1_s6(
        model, device=device, eval_data=eval_data, quad=quad, q_png=q_png,
        h1_ood=h1_ood, c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, omni_st=omni_st,
    )
    v32_ns = _score_pack_v35(model, v32_oo_pk, device, use_spec=False)
    v32_sp = _score_pack_v35(model, v32_oo_pk, device, use_spec=True)
    v34_ns = _score_pack_v35(model, v34_oo_pk, device, use_spec=False)
    v34_sp = _score_pack_v35(model, v34_oo_pk, device, use_spec=True)
    l72_ns = _score_live72_v35(model, live_rows, l_pk, device, use_spec=False)
    l72_sp = _score_live72_v35(model, live_rows, l_pk, device, use_spec=True)

    comb_sp = {
        "n_rows": int(v32_sp["all"]["n_rows"] + v34_sp["all"]["n_rows"]),
        "n_neg": int(v32_sp["all"]["n_neg"] + v34_sp["all"]["n_neg"]),
        "macro_all_auc": round(0.5 * (float(v32_sp["all"]["roc_auc"]) + float(v34_sp["all"]["roc_auc"])), 4),
        "macro_py_auc": round(0.5 * (float(v32_sp["py"]["roc_auc"]) + float(v34_sp["py"]["roc_auc"])), 4),
        "macro_fe_js_auc": round(0.5 * (float(v32_sp["fe_js"]["roc_auc"]) + float(v34_sp["fe_js"]["roc_auc"])), 4),
        "combined_fpr_at_0_72": round(
            (v32_sp["all"]["fpr_at_0_72"] * v32_sp["all"]["n_neg"] + v34_sp["all"]["fpr_at_0_72"] * v34_sp["all"]["n_neg"])
            / max(1, v32_sp["all"]["n_neg"] + v34_sp["all"]["n_neg"]),
            4,
        ),
    }

    v34_rep = json.loads(V34_REPORT_JSON.read_text(encoding="utf-8"))
    v34_l_dom = float(v34_rep["live72_v34"]["overall_dom_mode"]["roc_auc"])
    v34_l_co = float(v34_rep["live72_v34"]["overall_code_only_mode"]["roc_auc"])
    v34_l_py = float(v34_rep["live72_v34"]["python_only"]["roc_auc"])
    v34_l_hc = float(v34_rep["live72_v34"]["html_code_only_no_dom"]["roc_auc"])

    parity_ok = (
        abs(after_s["macro_6_plus_l1"] - before_s["macro_6_plus_l1"]) <= 1e-4
        and abs(v32_ns["all"]["roc_auc"] - v34_ref_v32["all"]["roc_auc"]) <= 1e-4
        and abs(v34_ns["all"]["roc_auc"] - v34_ref_v34["all"]["roc_auc"]) <= 1e-4
        and abs(l72_ns["overall_dom_mode"]["roc_auc"] - v34_ref_l72["overall_dom_mode"]["roc_auc"]) <= 1e-4
        and abs(l72_ns["overall_code_only_mode"]["roc_auc"] - v34_ref_l72["overall_code_only_mode"]["roc_auc"]) <= 1e-4
    )

    gates = {
        "gate_zero_v34_drift": bool(drift <= 1e-6),
        "gate_no_spec_parity": bool(parity_ok),
        "gate_macro6_l1": bool(after_s["macro_6_plus_l1"] >= 0.9315),
        "gate_health": bool(after_s["r_eff"] >= 12.0 and peak_vram_mib < 8192.0),
        "gate_train_spec_cv_improves_over_v34": bool(code_cv["roc_auc"] > v34_tr_auc and dom_cv["roc_auc"] > v34_dom_tr_auc),
        "gate_v32_ood_with_spec": bool(
            v32_sp["all"]["roc_auc"] > v34_ref_v32["all"]["roc_auc"]
            and v32_sp["py"]["roc_auc"] > v34_ref_v32["py"]["roc_auc"]
            and v32_sp["fe_js"]["roc_auc"] >= v34_ref_v32["fe_js"]["roc_auc"]
            and v32_sp["all"]["fpr_at_0_72"] <= 0.125
        ),
        "gate_v34_ood_with_spec": bool(
            v34_sp["all"]["roc_auc"] > v34_ref_v34["all"]["roc_auc"]
            and v34_sp["py"]["roc_auc"] >= v34_ref_v34["py"]["roc_auc"]
            and v34_sp["all"]["ece"] < v34_ref_v34["all"]["ece"]
            and v34_sp["all"]["fpr_at_0_72"] <= 0.125
        ),
        "gate_combined_8repo_ood_with_spec": bool(
            comb_sp["macro_all_auc"] >= 0.805
            and comb_sp["combined_fpr_at_0_72"] <= 0.125
        ),
        "gate_live72_with_spec_beats_v34": bool(
            l72_sp["overall_dom_mode"]["roc_auc"] > v34_l_dom
            and l72_sp["overall_code_only_mode"]["roc_auc"] > v34_l_co
            and l72_sp["python_only"]["roc_auc"] > v34_l_py
            and l72_sp["overall_code_only_mode"]["fpr_at_0_72"] <= 0.05
        ),
    }

    promoted = all(gates.values()) and not args.dry_run
    run_id = uuid.uuid4().hex[:12]

    calib_info = {
        "method": "train_only_stratified_nested_group_cv_auto_fpr",
        "target_oof_fpr": float(args.target_oof_fpr),
        "code_spec_adapter": {
            "log_temp": code_dlt, "logit_bias": code_db,
            "effective_temperature": code_eff_t, "effective_bias": code_eff_b,
            "cal_neg_weight": float(code_nw), "n_oof_rows": int(len(tr_rows)),
            "n_oof_repos": int(code_cv["n_train_repos"]),
        },
        "dom_spec_adapter": {
            "log_temp": dom_dlt, "logit_bias": dom_db,
            "effective_temperature": dom_eff_t, "effective_bias": dom_eff_b,
            "cal_neg_weight": float(dom_nw), "n_oof_rows": int(len(dom_tr_rows)),
            "n_oof_repos": int(dom_cv["n_train_dom_repos"]),
        },
    }

    if promoted:
        fd = _acquire_lock(LOCK_FILE)
        try:
            tmp_ckpt = OUT_CKPT.parent / f".{OUT_CKPT.name}.{run_id}.tmp"
            extra = dict(base_ckpt.get("extra") or {})
            extra.update({
                "version": "v3.5_spec_contract_aware",
                "run_id": run_id,
                "base_ckpt": BASE_V34_CKPT.name,
                "spec_adapter": "spec_contract_24_plus_sem3_monotonic_code_and_dom_residual",
                "v35_calibration": calib_info,
                "trainable_params": n_trainable,
                "max_abs_v34_drift": drift,
            })
            model.save_checkpoint(tmp_ckpt, extra=extra)
            os.replace(tmp_ckpt, OUT_CKPT)
        finally:
            _release_lock(fd, LOCK_FILE)
        print(f"[V3.5] PROMOTED {OUT_CKPT.name} (run_id={run_id}, {OUT_CKPT.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)
    else:
        print(f"[V3.5] NOT PROMOTED (gates={sum(gates.values())}/{len(gates)}): {gates}", flush=True)

    report = {
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "promoted": promoted,
        "args": vars(args),
        "base_checkpoint": str(BASE_V34_CKPT.relative_to(REPO_ROOT)),
        "output_checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)) if promoted else None,
        "trainable_params": n_trainable,
        "n_code_spec_params": n_code_p,
        "n_dom_spec_params": n_dom_p,
        "max_abs_v34_drift": drift,
        "peak_vram_mib": peak_vram_mib,
        "train_code_spec_4fold_group_cv": code_cv,
        "train_dom_spec_4fold_loro_cv": dom_cv,
        "calibration": calib_info,
        "gates": gates,
        "before_v34_s1_s6": before_s,
        "after_v35_s1_s6": after_s,
        "v32_ood_no_spec": v32_ns,
        "v32_ood_with_spec": v32_sp,
        "v34_ood_no_spec": v34_ns,
        "v34_ood_with_spec": v34_sp,
        "combined_8repo_ood_with_spec": comb_sp,
        "live72_reference_v34": {
            "overall_dom_auc": v34_l_dom,
            "overall_code_only_auc": v34_l_co,
            "python_only_auc": v34_l_py,
            "html_code_only_auc": v34_l_hc,
        },
        "live72_no_spec": l72_ns,
        "live72_with_spec": l72_sp,
    }
    _atomic_write_json(OUT_JSON, report)
    print(json.dumps({
        "promoted": promoted,
        "gates_passed": f"{sum(gates.values())}/{len(gates)}",
        "gates": gates,
        "train_code_cv": {k: v for k, v in code_cv.items() if k not in ("sweep", "folds")},
        "train_dom_cv": {k: v for k, v in dom_cv.items() if k not in ("sweep", "folds")},
        "v32_ood_no_spec": v32_ns,
        "v32_ood_with_spec": v32_sp,
        "v34_ood_no_spec": v34_ns,
        "v34_ood_with_spec": v34_sp,
        "combined_8repo_with_spec": comb_sp,
        "live72_no_spec": l72_ns,
        "live72_with_spec": l72_sp,
        "drift": drift,
        "macro_6_l1": after_s["macro_6_plus_l1"],
        "elapsed_sec": report["elapsed_sec"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
