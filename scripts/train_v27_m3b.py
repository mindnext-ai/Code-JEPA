"""V2.7 M3b: Train & Verify `CodeJEPAV27b` with Modality-Specific Event Heads.

Directly addresses M3's honest negative-transfer finding:
  - In M3 (`data/code_jepa_v27.pt`), sharing a single `event_head` across Visual+Code and
    Terminal+Code caused `CF-6` zero-shot accuracy to drop from `1.0000` (`terminal_only`,
    overall `0.7792`) to `0.0000` (`full_v27`, overall `0.5042`).
  - M3b (`CodeJEPAV27Config(use_modality_event_heads=True)`) keeps the exact 5-branch
    decomposable backbone + `z_shared` fusion + `L_delta` + `L_SIGReg` + `L_cal`, while
    splitting `visual_event_head` and `terminal_event_head` to isolate modality-specific
    regression semantics.

Strict Zero-Leakage Discipline:
  - Trains ONLY on `spatial_rollout_v26_corpus.npz` train split (`~edge_ood`) and
    `github_commits_bge_clean_v2.npz` first 80% (`21,916` commits).
  - ZERO rows of `data/v27_trajectories/m1_counterfactual_120pairs.jsonl` enter training.
  - Evaluates honestly across:
      A. Unseen Visual+Code OOD (363 edges, `visual_event_head`)
      B. Unseen Terminal+Code BGE OOD (last 20% = 5,479 commits, `terminal_event_head`)
      C. Locked 120-pair M1 Counterfactual Diagnostic (strict zero-shot, reporting
         `terminal` head, `visual` head, and `shared` head separately!)

Saves (additive — never overwrites M3 files):
  - `data/code_jepa_v27b.pt`
  - `docs/v27/m3b_modality_heads_summary.json`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch  # noqa: E402
from jepa_world_model.uncertainty import compute_ood_uncertainty_auroc  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CONTRACT_ACTION_DIM,
    CodeJEPAV27,
    CodeJEPAV27Config,
    LatentKNNOODDetector,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402

OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v27b.pt"
OUT_JSON = REPO_ROOT / "docs" / "v27" / "m3b_modality_heads_summary.json"
LEGACY_V27_CKPT = REPO_ROOT / "data" / "code_jepa_v27.pt"


def _eval_cf120(
    model: CodeJEPAV27,
    m1_items: list[dict[str, Any]],
    device: torch.device,
    event_modality: str,
) -> tuple[float, dict[str, float]]:
    with torch.no_grad():
        ea_t = torch.tensor(np.stack([x["ea"] for x in m1_items]), device=device)
        eb_t = torch.tensor(np.stack([x["eb"] for x in m1_items]), device=device)
        ta_t = torch.tensor(np.stack([x["ta"] for x in m1_items]), device=device)
        tb_t = torch.tensor(np.stack([x["tb"] for x in m1_items]), device=device)
        ca_t = torch.tensor(np.stack([x["ca"] for x in m1_items]), device=device)
        cb_t = torch.tensor(np.stack([x["cb"] for x in m1_items]), device=device)
        da_t = torch.tensor(np.stack([x["dom_a"] for x in m1_items]), device=device)
        db_t = torch.tensor(np.stack([x["dom_b"] for x in m1_items]), device=device)
        oa = model.predict(
            code=ea_t, dom=da_t, act_text=ea_t, topo=ta_t, contract=ca_t,
            event_modality=event_modality,
        )["event_risk"].cpu().numpy()
        ob = model.predict(
            code=eb_t, dom=db_t, act_text=eb_t, topo=tb_t, contract=cb_t,
            event_modality=event_modality,
        )["event_risk"].cpu().numpy()
    wins_all: list[float] = []
    per_cat: dict[str, list[float]] = {}
    for i, item in enumerate(m1_items):
        w = 1.0 if oa[i] < ob[i] else (0.5 if abs(oa[i] - ob[i]) < 1e-7 else 0.0)
        wins_all.append(w)
        per_cat.setdefault(item["category"], []).append(w)
    return round(float(np.mean(wins_all)), 4), {
        k: round(float(np.mean(v)), 4) for k, v in sorted(per_cat.items())
    }


def _train_and_eval(
    name: str,
    cfg: CodeJEPAV27Config,
    *,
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
    m1_items: list[dict[str, Any]],
    device: torch.device,
    epochs: int = 24,
    seed: int = 42,
) -> tuple[CodeJEPAV27, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CodeJEPAV27(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)

    v_tr = np.where(~v_ood)[0]
    rng.shuffle(v_tr)
    v_split = int(len(v_tr) * 0.8)
    v_fit = v_tr[:v_split]
    v_cal = v_tr[v_split:]
    v_te = np.where(v_ood)[0]

    n_b_tr = int(len(b_s0) * 0.8)
    b_te = np.arange(n_b_tr, len(b_s0))

    zero_c_v = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32)
    steps_per_ep = max(20, len(v_fit) // 64)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    ev_vis = "visual" if cfg.use_modality_event_heads else "shared"
    ev_term = "terminal" if cfg.use_modality_event_heads else "shared"

    step = 0
    for _ep in range(epochs):
        model.train()
        for _bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                iv = rng.choice(v_fit, size=64, replace=False if len(v_fit) >= 64 else True)
                res_v = model.compute_loss(
                    vis_0=v_sg[v_es[iv]].to(device),
                    vis_1=v_sg[v_et[iv]].to(device),
                    act_text=v_act[iv].to(device),
                    topo=v_topo[iv].to(device),
                    contract=zero_c_v.expand(len(iv), -1).to(device),
                    event_label=torch.tensor(v_br[iv], dtype=torch.float32, device=device),
                    event_modality=ev_vis,
                )
                ib = rng.integers(0, n_b_tr, size=96)
                res_b = model.compute_loss(
                    term_0=b_s0[ib].to(device),
                    term_1=b_s1[ib].to(device),
                    act_text=b_a_pad[ib].to(device),
                    topo=b_topo_pad[ib].to(device),
                    contract=zero_c_v.expand(len(ib), -1).to(device),
                    event_label=b_y[ib].to(device),
                    event_modality=ev_term,
                )
                loss = 0.5 * (res_v["loss"] + res_b["loss"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_ema(step / max(1, total_steps))

    model.eval()
    with torch.no_grad():
        o_fit = model.predict(
            vis=v_sg[v_es[v_fit]].to(device),
            act_text=v_act[v_fit].to(device),
            topo=v_topo[v_fit].to(device),
            contract=zero_c_v.expand(len(v_fit), -1).to(device),
            event_modality=ev_vis,
        )
        o_cal = model.predict(
            vis=v_sg[v_es[v_cal]].to(device),
            act_text=v_act[v_cal].to(device),
            topo=v_topo[v_cal].to(device),
            contract=zero_c_v.expand(len(v_cal), -1).to(device),
            event_modality=ev_vis,
        )
        o_te = model.predict(
            vis=v_sg[v_es[v_te]].to(device),
            act_text=v_act[v_te].to(device),
            topo=v_topo[v_te].to(device),
            contract=zero_c_v.expand(len(v_te), -1).to(device),
            event_modality=ev_vis,
        )
        z_tgt_te = model.target_enc(vis=v_sg[v_et[v_te]].to(device))["z_shared"]

        bs_sub = b_te[: min(2048, len(b_te))]
        o_bt = model.predict(
            term=b_s0[bs_sub].to(device),
            act_text=b_a_pad[bs_sub].to(device),
            topo=b_topo_pad[bs_sub].to(device),
            contract=zero_c_v.expand(len(bs_sub), -1).to(device),
            event_modality=ev_term,
        )
        z_bt_tgt = model.target_enc(term=b_s1[bs_sub].to(device))["z_shared"]

    vis_auc = float(roc_auc_score(v_br[v_te], o_te["event_risk"].cpu().numpy()))
    vis_cos = float(F.cosine_similarity(o_te["z_hat_next"], z_tgt_te, dim=-1).mean().item())
    _, s_raw = sigreg_loss_torch(o_te["z_shared"].float())
    det = LatentKNNOODDetector(k=5)
    det.fit(o_fit["z_shared"].cpu().numpy())
    ood_auroc_knn = compute_ood_uncertainty_auroc(
        det.score_ood(o_cal["z_shared"].cpu().numpy()),
        det.score_ood(o_te["z_shared"].cpu().numpy()),
    )
    ood_auroc_epi = compute_ood_uncertainty_auroc(
        o_cal["epi_std"].cpu().numpy(), o_te["epi_std"].cpu().numpy()
    )
    term_auc = float(roc_auc_score(b_y[bs_sub].numpy(), o_bt["event_risk"].cpu().numpy()))
    term_cos = float(F.cosine_similarity(o_bt["z_hat_next"], z_bt_tgt, dim=-1).mean().item())

    cf_term_acc, cf_term_cat = _eval_cf120(model, m1_items, device, ev_term)
    cf_vis_acc, cf_vis_cat = _eval_cf120(model, m1_items, device, ev_vis)

    metrics: dict[str, Any] = {
        "seed": seed,
        "use_modality_event_heads": cfg.use_modality_event_heads,
        "use_contract_features": cfg.use_contract_features,
        "trainable_params_m": round(model.count_trainable_parameters() / 1e6, 2),
        "bench_a_visual_ood_auc": round(vis_auc, 4),
        "bench_a_visual_ood_cos": round(vis_cos, 4),
        "bench_a_r_eff": round(float(s_raw.get("eff_rank", 0.0)), 2),
        "bench_a_ood_auroc_knn_maha": round(ood_auroc_knn, 4),
        "bench_a_ood_auroc_epi": round(ood_auroc_epi, 4),
        "bench_b_terminal_ood_auc": round(term_auc, 4),
        "bench_b_terminal_ood_cos": round(term_cos, 4),
        "bench_c_m1_cf120_terminal_head_acc": cf_term_acc,
        "bench_c_m1_cf120_terminal_head_per_cat": cf_term_cat,
        "bench_c_m1_cf120_visual_head_acc": cf_vis_acc,
        "bench_c_m1_cf120_visual_head_per_cat": cf_vis_cat,
    }
    print(
        f"  [{name:22s}] vis_auc={vis_auc:.4f} term_auc={term_auc:.4f} "
        f"knn_ood={ood_auroc_knn:.4f} r_eff={metrics['bench_a_r_eff']:.2f} "
        f"cf120_term={cf_term_acc:.4f} (CF-6={cf_term_cat.get('CF-6_non_ideal_trajectory', -1):.2f}) "
        f"cf120_vis={cf_vis_acc:.4f}",
        flush=True,
    )
    return model, metrics


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Verify strict=True backward compatibility with M3 checkpoint before training
    legacy_ok = False
    if LEGACY_V27_CKPT.exists():
        legacy_m, _ = CodeJEPAV27.load_checkpoint(LEGACY_V27_CKPT, map_location="cpu")
        legacy_ok = (not legacy_m.cfg.use_modality_event_heads) and (legacy_m.visual_event_head is None)
        del legacy_m

    v_npz = np.load(REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz")
    v_sg = torch.tensor(v_npz["state_globals"].astype(np.float32))
    eh = v_npz["edge_hunks"].astype(np.float32)
    ehm = v_npz["edge_hunk_mask"].astype(bool)
    hm_f = ehm.astype(np.float32)[:, :, None]
    v_act = torch.tensor((eh * hm_f).sum(axis=1) / np.maximum(1.0, hm_f.sum(axis=1)))
    v_topo = torch.tensor(v_npz["edge_topo"].astype(np.float32))
    v_es = v_npz["edge_s"]
    v_et = v_npz["edge_t"]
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

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    m1_items = _load_m1_pairs_cached(enc)
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[V2.7 M3b] Training modality-specific event heads on {device} (0% M1 leakage) ...", flush=True)
    common = dict(
        v_sg=v_sg, v_act=v_act, v_topo=v_topo, v_es=v_es, v_et=v_et, v_br=v_br, v_ood=v_ood,
        b_s0=b_s0, b_s1=b_s1, b_a_pad=b_a_pad, b_topo_pad=b_topo_pad, b_y=b_y,
        m1_items=m1_items, device=device, epochs=24, seed=42,
    )
    variants: dict[str, Any] = {}
    _, variants["shared_head_v27_ref"] = _train_and_eval(
        "shared_head_v27_ref", CodeJEPAV27Config(use_modality_event_heads=False), **common
    )
    m_v27b, variants["modality_heads_v27b"] = _train_and_eval(
        "modality_heads_v27b", CodeJEPAV27Config(use_modality_event_heads=True), **common
    )
    _, variants["v27b_no_contract"] = _train_and_eval(
        "v27b_no_contract",
        CodeJEPAV27Config(use_modality_event_heads=True, use_contract_features=False),
        **common,
    )

    peak_vram_mb = round(
        (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1
    )
    m_v27b.save_checkpoint(
        OUT_CKPT,
        extra={
            "version": "v2.7b_m3b_modality_event_heads",
            "peak_vram_mb": peak_vram_mb,
            "zero_m1_leakage": True,
        },
    )

    ref = variants["shared_head_v27_ref"]
    v27b = variants["modality_heads_v27b"]
    no_ct = variants["v27b_no_contract"]

    report = {
        "preregistration_ref": "docs/v27/preregistration.yaml (commit 831642c)",
        "m3_ref_json": "docs/v27/m3_decomposable_v27_ablation.json",
        "legacy_v27_strict_load_ok": legacy_ok,
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        "variants": variants,
        "deltas_v27b_vs_shared_v27": {
            "visual_ood_auc_delta": round(v27b["bench_a_visual_ood_auc"] - ref["bench_a_visual_ood_auc"], 4),
            "terminal_ood_auc_delta": round(v27b["bench_b_terminal_ood_auc"] - ref["bench_b_terminal_ood_auc"], 4),
            "knn_ood_auroc_delta": round(v27b["bench_a_ood_auroc_knn_maha"] - ref["bench_a_ood_auroc_knn_maha"], 4),
            "r_eff_delta": round(v27b["bench_a_r_eff"] - ref["bench_a_r_eff"], 2),
            "cf120_terminal_head_delta": round(
                v27b["bench_c_m1_cf120_terminal_head_acc"] - ref["bench_c_m1_cf120_terminal_head_acc"], 4
            ),
            "cf6_terminal_head_delta": round(
                v27b["bench_c_m1_cf120_terminal_head_per_cat"]["CF-6_non_ideal_trajectory"]
                - ref["bench_c_m1_cf120_terminal_head_per_cat"]["CF-6_non_ideal_trajectory"],
                4,
            ),
            "contract_features_cf120_lift": round(
                v27b["bench_c_m1_cf120_terminal_head_acc"] - no_ct["bench_c_m1_cf120_terminal_head_acc"], 4
            ),
        },
        "honest_checks": {
            "cf6_negative_transfer_resolved": bool(
                v27b["bench_c_m1_cf120_terminal_head_per_cat"]["CF-6_non_ideal_trajectory"] >= 0.80
            ),
            "terminal_auc_preserved_vs_shared": bool(
                v27b["bench_b_terminal_ood_auc"] >= ref["bench_b_terminal_ood_auc"] - 0.01
            ),
            "visual_auc_preserved_vs_shared": bool(
                v27b["bench_a_visual_ood_auc"] >= ref["bench_a_visual_ood_auc"] - 0.01
            ),
            "knn_ood_clears_060_gate": bool(v27b["bench_a_ood_auroc_knn_maha"] >= 0.60),
            "beats_m3_terminal_only_07792": bool(v27b["bench_c_m1_cf120_terminal_head_acc"] > 0.7792),
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.7 M3b SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
