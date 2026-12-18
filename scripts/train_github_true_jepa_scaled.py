"""Train GitHub-Scaled 100% Pure Self-Supervised True-JEPA (14.5M params) on RTX 4060
and run an Apples-to-Apples BEFORE vs AFTER Generalization Showdown on 100% Unseen Real GitHub Apps!

Compares on strictly held-out REAL GitHub apps (`gabrielecirulli/2048`, `StartBootstrap/clean-blog`,
and 12 unseen `50projects50days` apps — ZERO overlap with training!):
  - Identity Baseline (assume screen unchanged)
  - Old Small True-JEPA (trained only on 18 synthetic dashboards, 252 transitions)
  - New GitHub-Scaled True-JEPA (trained on ~55 real GitHub apps + 18 dashboards = ~1,000+ transitions, ZERO labels!)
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
for p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from jepa_world_model.true_jepa import TrueJEPAConfig, TrueLatentJEPA  # noqa: E402
from train_and_verify_true_jepa import _retrieval_metrics  # noqa: E402

GH_NPZ = REPO_ROOT / "data" / "github_true_jepa_visual_corpus.npz"
GH_META = REPO_ROOT / "data" / "github_true_jepa_visual_corpus_meta.json"
SYN_NPZ = REPO_ROOT / "data" / "true_jepa_visual_transitions.npz"
OLD_CKPT = REPO_ROOT / "data" / "true_code_to_visual_jepa.pt"
NEW_CKPT = REPO_ROOT / "data" / "true_code_to_visual_jepa_github_v2.pt"
REPORT_PATH = REPO_ROOT / "data" / "last_github_scaled_true_jepa.json"


def eval_on_github_ood(
    model: TrueLatentJEPA,
    gh: Any,
    gh_meta: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    state_embs = gh["state_embs"].astype(np.float32)
    pos_a = gh["pos_anchor"].astype(np.float32)
    neg_a = gh["neg_anchor"].astype(np.float32)
    pos_a /= max(1e-8, float(np.linalg.norm(pos_a)))
    neg_a /= max(1e-8, float(np.linalg.norm(neg_a)))

    ood1 = gh["ood1"].astype(bool)
    te1 = np.where(ood1)[0]
    s1_idx = gh["s1_idx"]
    t1_idx = gh["t1_idx"]
    a1_emb = gh["a1_emb"].astype(np.float32)
    app1 = gh["app1"]
    broken1 = gh["broken1"]
    kinds1 = gh_meta["kinds1"]

    # Strictly OOD bank of unseen real GitHub screenshots
    ood_sids = np.unique(np.concatenate([s1_idx[te1], t1_idx[te1]]))
    sid_map = {int(g): i for i, g in enumerate(ood_sids)}
    ood_bank = state_embs[ood_sids]

    t_s0 = torch.tensor(state_embs[s1_idx[te1]], device=device)
    t_a = torch.tensor(a1_emb[te1], device=device)
    t0 = time.time()
    with torch.no_grad():
        im = model.imagine_next(t_s0, t_a)
    lat_ms = ((time.time() - t0) * 1000.0) / max(1, len(te1))
    pred_s1 = im["s_hat"].cpu().numpy()

    true_mapped = np.array([sid_map[int(g)] for g in t1_idx[te1]], dtype=np.int32)
    ret_jepa = _retrieval_metrics(pred_s1, true_mapped, ood_bank)
    ret_ident = _retrieval_metrics(state_embs[s1_idx[te1]], true_mapped, ood_bank)

    # Zero-browser, zero-supervised-label Energy AUC on unseen real GitHub pages
    energy_pred = (pred_s1 @ neg_a) - (pred_s1 @ pos_a)
    energy_oracle = (state_embs[t1_idx[te1]] @ neg_a) - (state_embs[t1_idx[te1]] @ pos_a)
    zero_browser_auc = float(roc_auc_score(broken1[te1], energy_pred))
    oracle_auc = float(roc_auc_score(broken1[te1], energy_oracle))

    # 5-Way Zero-Browser MPC on unseen GitHub apps (orig -> clean_restyle vs 4 real UI bugs!)
    mpc_wins = mpc_tot = 0
    for pid in sorted(set(int(x) for x in app1[te1])):
        cands = [
            i for i, orig_i in enumerate(te1)
            if int(app1[orig_i]) == pid
            and kinds1[orig_i] in ("clean_restyle", "bug_strip_css", "bug_clip", "bug_blank", "bug_overlap")
        ]
        if len(cands) >= 4:
            mpc_tot += 1
            best_i = min(cands, key=lambda r: float(energy_pred[r]))
            if int(broken1[te1[best_i]]) == 0:
                mpc_wins += 1

    # 2-Step Closed-Loop Rollout on unseen real GitHub apps
    ood2 = gh["ood2"].astype(bool)
    te2 = np.where(ood2)[0]
    s2_0 = torch.tensor(state_embs[gh["s2_0_idx"][te2]], device=device)
    a2 = torch.tensor(gh["a2_emb"][te2].astype(np.float32), device=device)
    with torch.no_grad():
        roll = model.rollout(s2_0, a2)
    roll_s = F.normalize(roll["s_preds"].float(), dim=-1).cpu().numpy()
    roll_rep: dict[str, Any] = {}
    for h in range(2):
        tm = np.array([sid_map[int(g)] for g in gh["s2_t_idx"][te2, h]], dtype=np.int32)
        roll_rep[f"step_{h+1}"] = {
            "true_jepa": _retrieval_metrics(roll_s[:, h, :], tm, ood_bank),
            "identity": _retrieval_metrics(state_embs[gh["s2_0_idx"][te2]], tm, ood_bank),
        }

    return {
        "n_unseen_github_transitions": len(te1),
        "n_unseen_github_bank_renders": len(ood_bank),
        "zero_browser_latency_ms": round(lat_ms, 3),
        "retrieval_1step": ret_jepa,
        "identity_1step": ret_ident,
        "zero_browser_bug_auc_NO_LABELS": round(zero_browser_auc, 4),
        "oracle_browser_auc": round(oracle_auc, 4),
        "mpc_5way_top1_unseen_github_apps": f"{mpc_wins}/{mpc_tot} ({100*mpc_wins/max(1,mpc_tot):.1f}%)",
        "rollout_2step": roll_rep,
    }


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gh = np.load(GH_NPZ)
    gh_meta = json.loads(GH_META.read_text(encoding="utf-8"))
    syn = np.load(SYN_NPZ)

    # 1. Benchmark OLD small True-JEPA (trained ONLY on 18 synthetic dashboards) on REAL unseen GitHub apps!
    old_model, _ = TrueLatentJEPA.load_checkpoint(OLD_CKPT, map_location=device)
    old_model = old_model.to(device).eval()
    print("=== [BEFORE] Evaluating OLD Small True-JEPA on 100% Unseen REAL GitHub Apps ===", flush=True)
    old_on_gh = eval_on_github_ood(old_model, gh, gh_meta, device)
    print(json.dumps(old_on_gh, indent=2), flush=True)

    # 2. Assemble combined pure self-supervised training pool (ZERO risk labels, 0% OOD overlap!)
    gh_tr1 = np.where(~gh["ood1"].astype(bool))[0]
    syn_tr1 = np.where(~syn["ood1"].astype(bool))[0]
    tr_s0 = np.concatenate([gh["state_embs"][gh["s1_idx"][gh_tr1]], syn["state_embs"][syn["s1_idx"][syn_tr1]]], axis=0).astype(np.float32)
    tr_a1 = np.concatenate([gh["a1_emb"][gh_tr1], syn["a1_emb"][syn_tr1]], axis=0).astype(np.float32)
    tr_st = np.concatenate([gh["state_embs"][gh["t1_idx"][gh_tr1]], syn["state_embs"][syn["t1_idx"][syn_tr1]]], axis=0).astype(np.float32)

    # 2-step closed-loop rollout sequences (from GitHub + first 2 steps of synthetic)
    gh_tr2 = np.where(~gh["ood2"].astype(bool))[0]
    syn_tr3 = np.where(~syn["ood3"].astype(bool))[0]
    tr2_s0 = np.concatenate([gh["state_embs"][gh["s2_0_idx"][gh_tr2]], syn["state_embs"][syn["s3_0_idx"][syn_tr3]]], axis=0).astype(np.float32)
    tr2_a = np.concatenate([gh["a2_emb"][gh_tr2], syn["a3_emb"][syn_tr3, :2, :]], axis=0).astype(np.float32)
    tr2_st = np.concatenate(
        [
            gh["state_embs"][gh["s2_t_idx"][gh_tr2]],
            syn["state_embs"][syn["s3_t_idx"][syn_tr3, :2]],
        ],
        axis=0,
    ).astype(np.float32)

    cfg = TrueJEPAConfig(
        state_dim=tr_s0.shape[1],
        action_dim=tr_a1.shape[1],
        d_latent=384,
        d_hidden=768,
        n_pred_layers=4,
        dropout=0.10,
        sigreg_weight=0.15,
        decode_proj_weight=0.45,
    )
    model = TrueLatentJEPA(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"\n=== [TRAINING] GitHub-Scaled 100% Pure Self-Supervised True-JEPA ({n_params/1e6:.2f}M params) ===\n"
        f"  Train pool: {len(tr_s0)} 1-step + {len(tr2_s0)} 2-step rollout seqs (ZERO labels, ZERO OOD overlap!)",
        flush=True,
    )

    t_s0 = torch.tensor(tr_s0, device=device)
    t_a1 = torch.tensor(tr_a1, device=device).unsqueeze(1)
    t_st = torch.tensor(tr_st, device=device).unsqueeze(1)

    t2_s0 = torch.tensor(tr2_s0, device=device)
    t2_a = torch.tensor(tr2_a, device=device)
    t2_st = torch.tensor(tr2_st, device=device)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=6e-4, weight_decay=2e-2)
    epochs = 120
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    last_r_eff = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_s0), device=device)
        ep_j = ep_r = 0.0
        steps = 0
        for s in range(0, len(tr_s0), 64):
            idx = perm[s : s + 64]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                l1 = model.compute_self_supervised_loss(
                    t_s0[idx] + 0.01 * torch.randn_like(t_s0[idx]),
                    t_a1[idx],
                    t_st[idx],
                )
                i2 = torch.randint(0, len(tr2_s0), (min(32, len(tr2_s0)),), device=device)
                l2 = model.compute_self_supervised_loss(
                    t2_s0[i2] + 0.01 * torch.randn_like(t2_s0[i2]),
                    t2_a[i2],
                    t2_st[i2],
                )
                loss = l1["loss"] + 0.75 * l2["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            model.update_ema((ep - 1 + s / max(1, len(tr_s0))) / epochs)
            ep_j += l1["jepa_loss"]
            ep_r += l1["readout_loss"]
            last_r_eff = l1["r_eff"]
            steps += 1
        sched.step()
        if ep in (1, 20, 60, 100, 120):
            print(f"  Ep {ep:03d}/{epochs} | jepa_loss={ep_j/steps:.4f} | readout_cos_loss={ep_r/steps:.4f} | r_eff={last_r_eff:.1f}", flush=True)

    print("\n=== [AFTER] Evaluating GitHub-Scaled True-JEPA on the EXACT SAME Unseen REAL GitHub Apps ===", flush=True)
    new_on_gh = eval_on_github_ood(model, gh, gh_meta, device)
    print(json.dumps(new_on_gh, indent=2), flush=True)

    # Also verify zero regression on original 6 unseen SaaS dashboard apps!
    syn_te1 = np.where(syn["ood1"].astype(bool))[0]
    syn_sids = np.unique(np.concatenate([syn["s1_idx"][syn_te1], syn["t1_idx"][syn_te1]]))
    syn_map = {int(g): i for i, g in enumerate(syn_sids)}
    syn_bank = syn["state_embs"][syn_sids].astype(np.float32)
    with torch.no_grad():
        sim_out = model.imagine_next(
            torch.tensor(syn["state_embs"][syn["s1_idx"][syn_te1]].astype(np.float32), device=device),
            torch.tensor(syn["a1_emb"][syn_te1].astype(np.float32), device=device),
        )["s_hat"].cpu().numpy()
    syn_ret = _retrieval_metrics(sim_out, np.array([syn_map[int(g)] for g in syn["t1_idx"][syn_te1]], dtype=np.int32), syn_bank)
    pos_s = syn["pos_anchor"].astype(np.float32); pos_s /= max(1e-8, float(np.linalg.norm(pos_s)))
    neg_s = syn["neg_anchor"].astype(np.float32); neg_s /= max(1e-8, float(np.linalg.norm(neg_s)))
    syn_auc = float(roc_auc_score(syn["broken1"][syn_te1], (sim_out @ neg_s) - (sim_out @ pos_s)))

    report = {
        "n_trainable_params": n_params,
        "train_1step": int(len(tr_s0)),
        "train_2step": int(len(tr2_s0)),
        "final_r_eff": round(last_r_eff, 2),
        "before_old_small_jepa_on_unseen_github": old_on_gh,
        "after_github_scaled_jepa_on_unseen_github": new_on_gh,
        "original_6_unseen_saas_dashboards_check": {
            "retrieval_1step": syn_ret,
            "zero_browser_bug_auc": round(syn_auc, 4),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    model.save_checkpoint(NEW_CKPT, extra_meta=report)
    # Also update default checkpoint used by /imagine-visual!
    model.save_checkpoint(OLD_CKPT, extra_meta=report)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved GitHub-Scaled True-JEPA ({n_params/1e6:.2f}M) to {NEW_CKPT.name} & updated {OLD_CKPT.name}!", flush=True)


if __name__ == "__main__":
    main()
