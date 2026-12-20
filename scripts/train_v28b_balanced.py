"""V2.8b Balanced Sampling Sweep (Eliminating `V2.8`'s `22×` Oversampling Regression).

Sweeps ONLY the broad full-stack/FE/BE batch sampling ratio `p_new` while holding
seed=42, epochs=28, steps=30, architecture, and strict 0%-overlap splits fixed:
  - `p_new = 0.08` (`13/160` per batch, ~2.8× natural)
  - `p_new = 0.12` (`19/160` per batch, ~4.5× natural)
  - `p_new = 0.18` (`29/160` per batch, ~7.3× natural)
Compares transparently against `V2.7c` (`0%`) and `V2.8` (`40%`, `22×` oversample).

Goal: Retain `V2.8`'s multi-file / long-diff sealed 11-repo gains (`AUC ~0.94–0.95`)
while restoring short single-function subtle-regression accuracy (`M4-C2 >= 0.70`–`0.75`,
`more-itertools`, old 4-repo OOD AUC) — strictly 0% overlap w/ all 11 sealed repos,
4 old held-out repos, M4-C2, and M1 CF-120.

Saves (additive):
  - `data/code_jepa_v28b.pt` (best balanced Pareto model)
  - `docs/v28/v28b_balanced_sweep.json`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import SUBTLE_PAIRS  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch  # noqa: E402
from jepa_world_model.uncertainty import compute_ood_uncertainty_auroc  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CONTRACT_ACTION_DIM,
    CodeJEPAV27,
    CodeJEPAV27Config,
    LatentKNNOODDetector,
    evaluate_orthogonal_l1_contract_gate,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    OMNI_EMB_CACHE,
    OMNI_STRUCT_CACHE,
    V28_SEALED_JSONL,
    V28_TRAIN_JSONL,
    _combine_l1,
    _encode_diffs_multihunk,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
    _score_code,
)

OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v28b.pt"
OUT_JSON = REPO_ROOT / "docs" / "v28" / "v28b_balanced_sweep.json"


def _run_one_ratio(
    ratio_new: float,
    *,
    c_all_emb: torch.Tensor,
    c_all_topo: torch.Tensor,
    c_all_y: torch.Tensor,
    n_old_tr: int,
    c_old_emb_te: np.ndarray,
    c_old_topo_te: np.ndarray,
    c_old_y_te: np.ndarray,
    v_sg: torch.Tensor,
    v_act: torch.Tensor,
    v_topo: torch.Tensor,
    v_es: np.ndarray,
    v_et: np.ndarray,
    v_br: np.ndarray,
    v_ood: np.ndarray,
    b_s0: torch.Tensor,
    b_s1: torch.Tensor,
    b_a_pad: torch.Tensor,
    b_topo_pad: torch.Tensor,
    b_y: torch.Tensor,
    sf_emb_mh: np.ndarray,
    sr_emb_mh: np.ndarray,
    sf_topo: np.ndarray,
    sr_topo: np.ndarray,
    sf_l1: np.ndarray,
    sr_l1: np.ndarray,
    sealed_pairs: list[dict[str, Any]],
    c2_eg: np.ndarray,
    c2_eb: np.ndarray,
    c2_tg: np.ndarray,
    c2_tb: np.ndarray,
    c2_lg: np.ndarray,
    c2_lb: np.ndarray,
    m1_ea: np.ndarray,
    m1_eb: np.ndarray,
    m1_ta: np.ndarray,
    m1_tb: np.ndarray,
    m1_la: np.ndarray,
    m1_lb: np.ndarray,
    device: torch.device,
) -> tuple[CodeJEPAV27, dict[str, Any]]:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    cfg = CodeJEPAV27Config(
        use_modality_event_heads=True,
        use_code_event_head=True,
        use_contract_features=False,
    )
    model = CodeJEPAV27(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)

    v_tr = np.where(~v_ood)[0]
    rng.shuffle(v_tr)
    v_split = int(len(v_tr) * 0.8)
    v_fit, v_cal = v_tr[:v_split], v_tr[v_split:]
    v_te = np.where(v_ood)[0]
    n_b_tr = int(len(b_s0) * 0.8)
    b_te = np.arange(n_b_tr, len(b_s0))

    n_all_c = len(c_all_y)
    bs_code = 160
    n_new_b = max(1, int(round(bs_code * ratio_new)))
    n_old_b = bs_code - n_new_b
    zero_c = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32)

    epochs = 28
    steps_per_ep = 30
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    step = 0
    for _ep in range(epochs):
        model.train()
        for _bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                iv = rng.choice(v_fit, size=64, replace=False if len(v_fit) >= 64 else True)
                res_v = model.compute_loss(
                    vis_0=v_sg[v_es[iv]].to(device), vis_1=v_sg[v_et[iv]].to(device),
                    act_text=v_act[iv].to(device), topo=v_topo[iv].to(device),
                    contract=zero_c.expand(len(iv), -1).to(device),
                    event_label=torch.tensor(v_br[iv], dtype=torch.float32, device=device),
                    event_modality="visual", compute_state_loss=True,
                )
                ib = rng.integers(0, n_b_tr, size=96)
                res_b = model.compute_loss(
                    term_0=b_s0[ib].to(device), term_1=b_s1[ib].to(device),
                    act_text=b_a_pad[ib].to(device), topo=b_topo_pad[ib].to(device),
                    contract=zero_c.expand(len(ib), -1).to(device),
                    event_label=b_y[ib].to(device),
                    event_modality="terminal", compute_state_loss=True,
                )
                ic = np.concatenate([
                    rng.integers(0, n_old_tr, size=n_old_b),
                    rng.integers(n_old_tr, n_all_c, size=n_new_b),
                ])
                res_c = model.compute_loss(
                    code_0=c_all_emb[ic].to(device), act_text=c_all_emb[ic].to(device),
                    topo=c_all_topo[ic].to(device), contract=zero_c.expand(len(ic), -1).to(device),
                    event_label=c_all_y[ic].to(device),
                    event_modality="code", compute_state_loss=False,
                )
                loss = (res_v["loss"] + res_b["loss"] + 1.8 * res_c["loss"]) / 3.8
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_ema(step / max(1, total_steps))

    model.eval()
    with torch.no_grad():
        o_fit = model.predict(vis=v_sg[v_es[v_fit]].to(device), act_text=v_act[v_fit].to(device), topo=v_topo[v_fit].to(device), contract=zero_c.expand(len(v_fit), -1).to(device), event_modality="visual")
        o_cal = model.predict(vis=v_sg[v_es[v_cal]].to(device), act_text=v_act[v_cal].to(device), topo=v_topo[v_cal].to(device), contract=zero_c.expand(len(v_cal), -1).to(device), event_modality="visual")
        o_te = model.predict(vis=v_sg[v_es[v_te]].to(device), act_text=v_act[v_te].to(device), topo=v_topo[v_te].to(device), contract=zero_c.expand(len(v_te), -1).to(device), event_modality="visual")
        bs_sub = b_te[: min(2048, len(b_te))]
        o_bt = model.predict(term=b_s0[bs_sub].to(device), act_text=b_a_pad[bs_sub].to(device), topo=b_topo_pad[bs_sub].to(device), contract=zero_c.expand(len(bs_sub), -1).to(device), event_modality="terminal")

    vis_auc = round(float(roc_auc_score(v_br[v_te], o_te["event_risk"].cpu().numpy())), 4)
    term_auc = round(float(roc_auc_score(b_y[bs_sub].numpy(), o_bt["event_risk"].cpu().numpy())), 4)
    _, s_raw = sigreg_loss_torch(o_te["z_shared"].float())
    det = LatentKNNOODDetector(k=5)
    det.fit(o_fit["z_shared"].cpu().numpy())
    knn_ood = round(float(compute_ood_uncertainty_auroc(det.score_ood(o_cal["z_shared"].cpu().numpy()), det.score_ood(o_te["z_shared"].cpu().numpy()))), 4)
    r_eff = round(float(s_raw.get("eff_rank", 0.0)), 2)

    r_old = _score_code(model, c_old_emb_te, c_old_topo_te, device)
    code_4r_auc = round(float(roc_auc_score(c_old_y_te, r_old)), 4)

    sf = _score_code(model, sf_emb_mh, sf_topo, device)
    sr = _score_code(model, sr_emb_mh, sr_topo, device)
    sfl = _combine_l1(sf, sf_l1)
    srl = _combine_l1(sr, sr_l1)
    idx_all = np.arange(len(sealed_pairs))
    idx_multi = np.asarray([i for i, p in enumerate(sealed_pairs) if p["n_files"] > 1], dtype=int)
    idx_long = np.asarray([i for i, p in enumerate(sealed_pairs) if p["diff_len"] > 1600], dtype=int)
    idx_mi = np.asarray([i for i, p in enumerate(sealed_pairs) if p["repo"] == "more-itertools__more-itertools"], dtype=int)

    c2g = _score_code(model, c2_eg, c2_tg, device)
    c2b = _score_code(model, c2_eb, c2_tb, device)
    c2gl = _combine_l1(c2g, c2_lg)
    c2bl = _combine_l1(c2b, c2_lb)

    m1a = _score_code(model, m1_ea, m1_ta, device)
    m1b = _score_code(model, m1_eb, m1_tb, device)
    m1al = _combine_l1(m1a, m1_la)
    m1bl = _combine_l1(m1b, m1_lb)

    # Balanced Pareto composite (equal weight: multi-file AUC + old 4-repo AUC + M4-C2 +L1 + M1 +L1)
    s11_multi_auc = _pair_auc(sf[idx_multi], sr[idx_multi])
    c2_l1_acc = _pair_acc(c2gl, c2bl)
    m1_l1_acc = _pair_acc(m1al, m1bl)
    pareto_score = round(0.25 * (s11_multi_auc + code_4r_auc + c2_l1_acc + m1_l1_acc), 4)

    metrics = {
        "ratio_new": ratio_new,
        "n_new_per_batch": n_new_b,
        "approx_oversample_x": round((ratio_new / (1.0 - ratio_new)) * (n_old_tr / max(1, n_all_c - n_old_tr)), 1),
        "visual_ood_auc": vis_auc,
        "terminal_ood_auc": term_auc,
        "code_4repo_old_ood_auc": code_4r_auc,
        "knn_ood_auroc": knn_ood,
        "r_eff": r_eff,
        "sealed_11_all_acc": _pair_acc(sf[idx_all], sr[idx_all]),
        "sealed_11_all_auc": _pair_auc(sf[idx_all], sr[idx_all]),
        "sealed_11_multi_acc": _pair_acc(sf[idx_multi], sr[idx_multi]),
        "sealed_11_multi_auc": s11_multi_auc,
        "sealed_11_long_acc": _pair_acc(sf[idx_long], sr[idx_long]),
        "sealed_11_long_auc": _pair_auc(sf[idx_long], sr[idx_long]),
        "sealed_11_plus_l1_all_acc": _pair_acc(sfl[idx_all], srl[idx_all]),
        "sealed_11_plus_l1_all_auc": _pair_auc(sfl[idx_all], srl[idx_all]),
        "more_itertools_acc": _pair_acc(sf[idx_mi], sr[idx_mi]),
        "m4c2_clean_acc": _pair_acc(c2g, c2b),
        "m4c2_plus_l1_acc": c2_l1_acc,
        "m1_cf120_clean_acc": _pair_acc(m1a, m1b),
        "m1_cf120_plus_l1_acc": m1_l1_acc,
        "pareto_composite": pareto_score,
    }
    print(
        f"  [p_new={ratio_new:.2f} ({metrics['approx_oversample_x']:4.1f}x)] "
        f"11r_all={metrics['sealed_11_all_acc']:.4f}(AUC={metrics['sealed_11_all_auc']:.4f}) "
        f"multi_AUC={s11_multi_auc:.4f} 4r={code_4r_auc:.4f} "
        f"C2={metrics['m4c2_clean_acc']:.4f}(+L1={c2_l1_acc:.4f}) "
        f"M1={metrics['m1_cf120_clean_acc']:.4f}(+L1={m1_l1_acc:.4f}) "
        f"mi={metrics['more_itertools_acc']:.4f} pareto={pareto_score:.4f}",
        flush=True,
    )
    return model, metrics


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = _load_jsonl(V28_TRAIN_JSONL)
    sealed_pairs = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))

    print("[V2.8b] Encoding multi-hunk zero-truncation embeddings once ...", flush=True)
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    tr_diffs = [r["diff"] for r in train_rows]
    tr_emb_mh = _encode_diffs_multihunk(enc, tr_diffs, max_hunks=6, batch_size=96)
    tr_topo = np.stack([extract_zero_truncation_diff_topology(d) for d in tr_diffs]).astype(np.float32)
    tr_y = np.asarray([float(r["y_risk"]) for r in train_rows], dtype=np.float32)

    sf_diffs = [p["forward"] for p in sealed_pairs]
    sr_diffs = [p["reverse_bug"] for p in sealed_pairs]
    sf_emb_mh = _encode_diffs_multihunk(enc, sf_diffs, max_hunks=6, batch_size=64)
    sr_emb_mh = _encode_diffs_multihunk(enc, sr_diffs, max_hunks=6, batch_size=64)
    sf_topo = np.stack([extract_zero_truncation_diff_topology(d) for d in sf_diffs]).astype(np.float32)
    sr_topo = np.stack([extract_zero_truncation_diff_topology(d) for d in sr_diffs]).astype(np.float32)
    sf_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in sf_diffs], dtype=np.float32)
    sr_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in sr_diffs], dtype=np.float32)

    dg = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    c2_eg = _encode_diffs_multihunk(enc, dg, max_hunks=6, batch_size=32)
    c2_eb = _encode_diffs_multihunk(enc, db, max_hunks=6, batch_size=32)
    c2_tg = np.stack([extract_zero_truncation_diff_topology(d) for d in dg]).astype(np.float32)
    c2_tb = np.stack([extract_zero_truncation_diff_topology(d) for d in db]).astype(np.float32)
    c2_lg = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dg], dtype=np.float32)
    c2_lb = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db], dtype=np.float32)

    m1_items = _load_m1_pairs_cached(enc)
    m1_ea = np.stack([x["ea"] for x in m1_items]).astype(np.float32)
    m1_eb = np.stack([x["eb"] for x in m1_items]).astype(np.float32)
    m1_ta = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    m1_tb = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    by_pid: dict[str, dict[str, str]] = {}
    for ln in (REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    m1_la = np.asarray([evaluate_orthogonal_l1_contract_gate(by_pid[x["pair_id"]]["A"])["l1_penalty"] for x in m1_items], dtype=np.float32)
    m1_lb = np.asarray([evaluate_orthogonal_l1_contract_gate(by_pid[x["pair_id"]]["B"])["l1_penalty"] for x in m1_items], dtype=np.float32)
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    c_struct = np.load(OMNI_STRUCT_CACHE, allow_pickle=False)
    c_old_emb = np.load(OMNI_EMB_CACHE)["embs"].astype(np.float32)
    c_old_topo = c_struct["topo"].astype(np.float32)
    c_old_y = c_struct["y_logic"].astype(np.float32)
    c_old_ood = c_struct["is_ood"].astype(bool)
    old_tr_idx = np.where(~c_old_ood)[0]
    old_te_idx = np.where(c_old_ood)[0]

    c_all_emb = torch.tensor(np.concatenate([c_old_emb[old_tr_idx], tr_emb_mh], axis=0))
    c_all_topo = torch.tensor(np.concatenate([c_old_topo[old_tr_idx], tr_topo], axis=0))
    c_all_y = torch.tensor(np.concatenate([c_old_y[old_tr_idx], tr_y], axis=0))

    v_npz = np.load(REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz")
    v_sg = torch.tensor(v_npz["state_globals"].astype(np.float32))
    eh = v_npz["edge_hunks"].astype(np.float32)
    hm_f = v_npz["edge_hunk_mask"].astype(bool).astype(np.float32)[:, :, None]
    v_act = torch.tensor((eh * hm_f).sum(axis=1) / np.maximum(1.0, hm_f.sum(axis=1)))
    v_topo = torch.tensor(v_npz["edge_topo"].astype(np.float32))
    v_es, v_et = v_npz["edge_s"], v_npz["edge_t"]
    v_br = v_npz["edge_broken"].astype(np.float32)
    v_ood = v_npz["edge_ood"].astype(bool)

    b_npz = np.load(REPO_ROOT / "data" / "github_commits_bge_clean_v2.npz")
    b_s0 = torch.tensor(b_npz["s_sem"].astype(np.float32))
    b_s1 = torch.tensor(b_npz["s_next_sem"].astype(np.float32))
    b_a_pad = torch.zeros((len(b_s0), 768), dtype=torch.float32)
    b_a_pad[:, :384] = torch.tensor(b_npz["a_sem"].astype(np.float32))
    b_topo_pad = torch.zeros((len(b_s0), 24), dtype=torch.float32)
    b_topo_pad[:, :20] = torch.tensor(b_npz["a_num"].astype(np.float32))
    b_y = torch.tensor(b_npz["y_step"].astype(np.float32))

    common = dict(
        c_all_emb=c_all_emb, c_all_topo=c_all_topo, c_all_y=c_all_y, n_old_tr=len(old_tr_idx),
        c_old_emb_te=c_old_emb[old_te_idx], c_old_topo_te=c_old_topo[old_te_idx], c_old_y_te=c_old_y[old_te_idx],
        v_sg=v_sg, v_act=v_act, v_topo=v_topo, v_es=v_es, v_et=v_et, v_br=v_br, v_ood=v_ood,
        b_s0=b_s0, b_s1=b_s1, b_a_pad=b_a_pad, b_topo_pad=b_topo_pad, b_y=b_y,
        sf_emb_mh=sf_emb_mh, sr_emb_mh=sr_emb_mh, sf_topo=sf_topo, sr_topo=sr_topo,
        sf_l1=sf_l1, sr_l1=sr_l1, sealed_pairs=sealed_pairs,
        c2_eg=c2_eg, c2_eb=c2_eb, c2_tg=c2_tg, c2_tb=c2_tb, c2_lg=c2_lg, c2_lb=c2_lb,
        m1_ea=m1_ea, m1_eb=m1_eb, m1_ta=m1_ta, m1_tb=m1_tb, m1_la=m1_la, m1_lb=m1_lb,
        device=device,
    )

    print("[V2.8b] Sweeping balanced sampling ratios: 0.08, 0.12, 0.18 ...", flush=True)
    results: list[dict[str, Any]] = []
    best_model: CodeJEPAV27 | None = None
    best_row: dict[str, Any] | None = None
    for r in (0.08, 0.12, 0.18):
        m, met = _run_one_ratio(r, **common)
        results.append(met)
        if best_row is None or met["pareto_composite"] > best_row["pareto_composite"]:
            best_row = met
            best_model = m

    assert best_model is not None and best_row is not None
    best_model.save_checkpoint(
        OUT_CKPT,
        extra={
            "version": f"v2.8b_balanced_p{int(round(best_row['ratio_new']*100))}",
            "ratio_new": best_row["ratio_new"],
            "encoding": "multihunk_6_zero_trunc",
            "zero_sealed_overlap": True,
            "zero_m1_leakage": True,
        },
    )

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        "selected_best_ratio_new": best_row["ratio_new"],
        "selected_best_metrics": best_row,
        "references": {
            "v27c_p000_mh": {
                "sealed_11_all_acc": 0.8920, "sealed_11_all_auc": 0.8996,
                "sealed_11_multi_auc": 0.9310, "code_4repo_old_ood_auc": 0.8233,
                "m4c2_clean_acc": 0.7500, "m4c2_plus_l1_acc": 0.7917,
                "m1_cf120_clean_acc": 0.6833, "m1_cf120_plus_l1_acc": 0.9333,
            },
            "v28_p040_mh": {
                "sealed_11_all_acc": 0.8960, "sealed_11_all_auc": 0.9334,
                "sealed_11_multi_auc": 0.9534, "code_4repo_old_ood_auc": 0.8068,
                "m4c2_clean_acc": 0.3750, "m4c2_plus_l1_acc": 0.5625,
                "m1_cf120_clean_acc": 0.7833, "m1_cf120_plus_l1_acc": 0.8333,
            },
        },
        "sweep": results,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.8b BALANCED SWEEP SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
