"""Sprint 2: 17-Task Cross-7-Domain RTX 4060 Terminal-JEPA Benchmark & Pre-Execution Intervention Simulation.

Uses ALL 2,719 real multi-step agent transitions collected across 17 distinct Terminal-Bench 4.1 tasks
spanning all 7 engineering domains (Software, ML, Science, Hardware, Media, Operations, Security).

Runs strictly 0%-task-overlap 5-Fold GroupKFold AND Leave-One-Domain-Out (7 domains) comparing:
  - `P0_rules`            : Pure rule heuristic baseline
  - `P1_numpy_ema`        : CPU NumPy Code-JEPA + EMA + SIGReg
  - `P2_bge384_9M`        : RTX 4060 Causal Transformer JEPA (BAAI/bge-small-en-v1.5 384d)
  - `P2_unixcoder768_15M` : RTX 4060 Causal Transformer JEPA (microsoft/unixcoder-base 768d)

Also quantifies concrete online engineering utility:
  - `Recall@Top10%Risk` & `Recall@Top20%Risk`: what fraction of real failing/regressing agent steps
    are caught BEFORE execution when flagging only the top 10% / 20% highest-risk actions!
  - `Lift over Random` and `Precision@Top10%`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "packages" / "world-model" / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jepa_world_model.neural_jepa import CodeJEPAConfig, CodeJEPAModel  # noqa: E402
from jepa_world_model.terminal_features import (  # noqa: E402
    TERMINAL_ACTION_DIM,
    TERMINAL_STATE_DIM,
    TerminalTransition,
    load_trajectory_corpus,
)
from jepa_world_model.torch_terminal_jepa import (  # noqa: E402
    TerminalJEPAConfig,
    TerminalProjectStateJEPA,
    sigreg_loss_torch,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else 0.5


def _safe_ap(y: np.ndarray, s: np.ndarray) -> float:
    return float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float(np.mean(y))


def _intervention_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    n_pos = max(1, int(y_true.sum()))
    base_rate = float(y_true.mean())
    out: dict[str, float] = {"base_fail_rate": round(base_rate, 4)}
    for pct in (10, 20):
        thr = float(np.quantile(scores, 1.0 - pct / 100.0))
        flagged = scores >= thr
        tp = int((flagged & (y_true == 1)).sum())
        n_flag = max(1, int(flagged.sum()))
        rec = tp / n_pos
        prec = tp / n_flag
        out[f"recall_at_top{pct}pct"] = round(rec, 4)
        out[f"precision_at_top{pct}pct"] = round(prec, 4)
        out[f"lift_at_top{pct}pct"] = round(prec / max(base_rate, 1e-6), 2)
    return out


def _eval_p0(transitions: list[TerminalTransition], idx: np.ndarray) -> np.ndarray:
    scores = np.zeros(len(idx), dtype=np.float64)
    for k, i in enumerate(idx):
        s, a = transitions[i].s_t, transitions[i].a_t
        scores[k] = (
            0.30 * float(s[19])
            + 0.25 * float(s[17])
            + 0.20 * float(s[7])
            + 0.15 * float(s[32])
            + 0.10 * float(a[19])
            + 0.10 * (1.0 - float(s[10]))
        )
    return scores


def _build_sequences(
    transitions: list[TerminalTransition],
    s_sem: np.ndarray,
    a_sem: np.ndarray,
    sn_sem: np.ndarray,
    seq_len: int = 4,
) -> dict[str, np.ndarray]:
    by_ep: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(transitions):
        by_ep[f"{t.source_domain}::{t.episode_id}"].append(i)
    n = len(transitions)
    d = s_sem.shape[1]
    xs_sem = np.zeros((n, seq_len, d), dtype=np.float32)
    xs_num = np.zeros((n, seq_len, TERMINAL_STATE_DIM), dtype=np.float32)
    xa_sem = np.zeros((n, seq_len, d), dtype=np.float32)
    xa_num = np.zeros((n, seq_len, TERMINAL_ACTION_DIM), dtype=np.float32)
    xsn_sem = np.zeros((n, seq_len, d), dtype=np.float32)
    xsn_num = np.zeros((n, seq_len, TERMINAL_STATE_DIM), dtype=np.float32)
    for indices in by_ep.values():
        for pos, g_i in enumerate(indices):
            win = indices[max(0, pos - seq_len + 1) : pos + 1]
            pad = seq_len - len(win)
            for k, w_i in enumerate(win):
                slot = pad + k
                t = transitions[w_i]
                xs_sem[g_i, slot] = s_sem[w_i]
                xs_num[g_i, slot] = t.s_t
                xa_sem[g_i, slot] = a_sem[w_i]
                xa_num[g_i, slot] = t.a_t
                xsn_sem[g_i, slot] = sn_sem[w_i]
                xsn_num[g_i, slot] = t.s_next
    return {
        "s_sem": xs_sem,
        "s_num": xs_num,
        "a_sem": xa_sem,
        "a_num": xa_num,
        "s_next_sem": xsn_sem,
        "s_next_num": xsn_num,
        "y_step": np.array([t.y_step_risk for t in transitions], dtype=np.int64),
        "y_future": np.array([t.y_future_regress for t in transitions], dtype=np.int64),
    }


def _train_p2_fold(
    seq: dict[str, np.ndarray],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    device: torch.device,
    *,
    sem_dim: int,
    d_model: int,
    n_layers: int,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 2e-4,
) -> dict[str, Any]:
    cfg = TerminalJEPAConfig(
        sem_dim=sem_dim,
        state_num_dim=TERMINAL_STATE_DIM,
        action_num_dim=TERMINAL_ACTION_DIM,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=8 if d_model >= 512 else 6,
        ffn_dim=d_model * 4,
        max_seq_len=seq["s_sem"].shape[1],
        dropout=0.20,
        lambda_sigreg=1.5,
        lambda_delta_sigreg=0.5,
    )
    model = TerminalProjectStateJEPA(cfg).to(device)
    s_tr = seq["s_num"][tr_idx, -1, :]
    a_tr = seq["a_num"][tr_idx, -1, :]
    model.set_scalers(
        torch.tensor(s_tr.mean(axis=0), dtype=torch.float32, device=device),
        torch.tensor(s_tr.std(axis=0), dtype=torch.float32, device=device),
        torch.tensor(a_tr.mean(axis=0), dtype=torch.float32, device=device),
        torch.tensor(a_tr.std(axis=0), dtype=torch.float32, device=device),
    )

    ys = seq["y_step"][tr_idx]
    yf = seq["y_future"][tr_idx]
    pw_s = min(12.0, (1.0 - max(1e-4, float(ys.mean()))) / max(1e-4, float(ys.mean())))
    pw_f = min(10.0, (1.0 - max(1e-4, float(yf.mean()))) / max(1e-4, float(yf.mean())))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=4e-2)
    tot_steps = max(1, epochs * math.ceil(len(tr_idx) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(42)
    use_bf16 = device.type == "cuda"
    step_i = 0

    for ep in range(1, epochs + 1):
        model.train()
        detach_c = ep <= max(1, epochs // 3)
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), batch_size):
            b = perm[s : s + batch_size]
            if len(b) < 4:
                continue
            batch = {
                "s_sem": torch.tensor(seq["s_sem"][b], dtype=torch.float32, device=device),
                "s_num": torch.tensor(seq["s_num"][b], dtype=torch.float32, device=device),
                "a_sem": torch.tensor(seq["a_sem"][b], dtype=torch.float32, device=device),
                "a_num": torch.tensor(seq["a_num"][b], dtype=torch.float32, device=device),
                "s_next_sem": torch.tensor(seq["s_next_sem"][b], dtype=torch.float32, device=device),
                "s_next_num": torch.tensor(seq["s_next_num"][b], dtype=torch.float32, device=device),
                "y_step": torch.tensor(seq["y_step"][b], dtype=torch.float32, device=device),
                "y_future": torch.tensor(seq["y_future"][b], dtype=torch.float32, device=device),
            }
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, _ = model.compute_loss(
                    batch,
                    use_future_head=True,
                    detach_critic_trunk=detach_c,
                    pos_weight_step=pw_s,
                    pos_weight_future=pw_f,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step_i += 1
            model.update_ema(step_i / tot_steps)

    model.eval()
    ps_list, pf_list, pmse, imse, z_list = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(va_idx), 128):
            b = va_idx[s : s + 128]
            out = model.forward_sequence(
                torch.tensor(seq["s_sem"][b], dtype=torch.float32, device=device),
                torch.tensor(seq["s_num"][b], dtype=torch.float32, device=device),
                torch.tensor(seq["a_sem"][b], dtype=torch.float32, device=device),
                torch.tensor(seq["a_num"][b], dtype=torch.float32, device=device),
                torch.tensor(seq["s_next_sem"][b], dtype=torch.float32, device=device),
                torch.tensor(seq["s_next_num"][b], dtype=torch.float32, device=device),
            )
            ps_list.append(torch.sigmoid(out["step_logits"][:, -1]).cpu().numpy())
            pf_list.append(torch.sigmoid(out["future_logits"][:, -1]).cpu().numpy())
            pmse.append(float(torch.nn.functional.mse_loss(out["z_hat"][:, -1], out["z_next_target"][:, -1]).item()))
            imse.append(float(torch.nn.functional.mse_loss(out["z_t"][:, -1], out["z_next_target"][:, -1]).item()))
            z_list.append(out["z_t"][:, -1].cpu())

    _, zsig = sigreg_loss_torch(torch.cat(z_list, dim=0))
    return {
        "model": model,
        "n_params": model.count_trainable_parameters(),
        "p_step": np.concatenate(ps_list),
        "p_fut": np.concatenate(pf_list),
        "eff_rank": round(zsig["eff_rank"], 2),
        "mse_gain_pct": round(100.0 * (1.0 - float(np.mean(pmse)) / max(float(np.mean(imse)), 1e-8)), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sprint 2: 17-Task Cross-Domain Terminal-JEPA Benchmark.")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "data" / "last_sprint2_17task_terminal_jepa.json")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transitions = load_trajectory_corpus(
        [
            (REPO_ROOT / "data" / "stage1_trajectories", "tb41_s1"),
            (REPO_ROOT / "data" / "stage2_trajectories", "tb41_s2"),
            (REPO_ROOT / "data" / "heldout12_trajectories", "tb41_h12"),
        ]
    )
    groups = np.array([t.task_id for t in transitions])
    domains = np.array([t.category for t in transitions])
    y_step_all = np.array([t.y_step_risk for t in transitions], dtype=np.int64)
    y_fut_all = np.array([t.y_future_regress for t in transitions], dtype=np.int64)
    print(
        f"Loaded {len(transitions):,} transitions across {len(set(groups))} tasks & {len(set(domains))} domains "
        f"(step_pos={int(y_step_all.sum())}, fut_pos={int(y_fut_all.sum())})",
        flush=True,
    )

    # Encode with BOTH BGE-small-384 and UniXcoder-base-768 (takes ~8s total on RTX 4060!)
    s_texts = [t.text_t for t in transitions]
    a_texts = [t.action_text for t in transitions]
    sn_texts = [t.text_next for t in transitions]

    seqs: dict[str, tuple[dict[str, np.ndarray], int]] = {}
    for key, model_name, max_len in [
        ("bge384", "BAAI/bge-small-en-v1.5", 256),
        ("unixcoder768", "microsoft/unixcoder-base", 320),
    ]:
        enc = FrozenCodeEncoder(model_name, device=device, max_length=max_len)
        s_e = enc.encode_texts(s_texts, batch_size=256).astype(np.float32)
        a_e = enc.encode_texts(a_texts, batch_size=256).astype(np.float32)
        sn_e = enc.encode_texts(sn_texts, batch_size=256).astype(np.float32)
        seqs[key] = (_build_sequences(transitions, s_e, a_e, sn_e, seq_len=4), enc.dim)
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 1. Strict 5-Fold GroupKFold by task_id (0% task overlap across 17 tasks!)
    gkf = GroupKFold(n_splits=5)
    oof: dict[str, dict[str, np.ndarray]] = {
        arm: {"p_step": np.zeros(len(transitions)), "p_fut": np.zeros(len(transitions))}
        for arm in ("P0_rules", "P1_numpy_ema", "P2_bge384_9M", "P2_unixcoder768_15M")
    }
    ranks: dict[str, list[float]] = defaultdict(list)
    mse_gains: dict[str, list[float]] = defaultdict(list)

    print("\n=== 17-Task 5-Fold GroupKFold (0% task_id overlap) ===", flush=True)
    for f_i, (tr_idx, va_idx) in enumerate(gkf.split(np.zeros(len(transitions)), y_step_all, groups), 1):
        val_tasks = sorted(set(groups[va_idx]))
        # P0
        p0_s = _eval_p0(transitions, va_idx)
        oof["P0_rules"]["p_step"][va_idx] = p0_s
        oof["P0_rules"]["p_fut"][va_idx] = p0_s

        # P1 NumPy + EMA
        tr_d = [
            {"x_s": transitions[i].s_t.astype(np.float64), "x_a": transitions[i].a_t.astype(np.float64), "x_s_next": transitions[i].s_next.astype(np.float64), "hidden_passed": transitions[i].y_step_risk == 0}
            for i in tr_idx
        ]
        va_d = [
            {"x_s": transitions[i].s_t.astype(np.float64), "x_a": transitions[i].a_t.astype(np.float64), "x_s_next": transitions[i].s_next.astype(np.float64), "hidden_passed": transitions[i].y_step_risk == 0}
            for i in va_idx
        ]
        p1 = CodeJEPAModel(CodeJEPAConfig(state_dim=TERMINAL_STATE_DIM, action_dim=TERMINAL_ACTION_DIM, latent_dim=32, hidden_dim=64, ema_tau=0.98, critic_mode="delta_action", seed=42))
        p1.fit(tr_d, epochs=80, batch_size=64)
        p1_probs, _, _ = p1.predict_energies_batch(np.array([d["x_s"] for d in va_d]), np.array([d["x_a"] for d in va_d]))
        oof["P1_numpy_ema"]["p_step"][va_idx] = p1_probs
        oof["P1_numpy_ema"]["p_fut"][va_idx] = p1_probs
        ranks["P1_numpy_ema"].append(float(p1.representation_metrics(va_d)["eff_rank"]))

        # P2 BGE-384 (9.3M)
        rb = _train_p2_fold(seqs["bge384"][0], tr_idx, va_idx, device, sem_dim=seqs["bge384"][1], d_model=384, n_layers=4, epochs=args.epochs)
        oof["P2_bge384_9M"]["p_step"][va_idx] = rb["p_step"]
        oof["P2_bge384_9M"]["p_fut"][va_idx] = rb["p_fut"]
        ranks["P2_bge384_9M"].append(rb["eff_rank"])
        mse_gains["P2_bge384_9M"].append(rb["mse_gain_pct"])

        # P2 UniXcoder-768 (15M: d_model=512, n_layers=4)
        ru = _train_p2_fold(seqs["unixcoder768"][0], tr_idx, va_idx, device, sem_dim=seqs["unixcoder768"][1], d_model=512, n_layers=4, epochs=args.epochs)
        oof["P2_unixcoder768_15M"]["p_step"][va_idx] = ru["p_step"]
        oof["P2_unixcoder768_15M"]["p_fut"][va_idx] = ru["p_fut"]
        ranks["P2_unixcoder768_15M"].append(ru["eff_rank"])
        mse_gains["P2_unixcoder768_15M"].append(ru["mse_gain_pct"])

        print(
            f"  [Fold {f_i}/5 val_tasks={len(val_tasks)} n={len(va_idx):3d}] "
            f"StepAUC: P0={_safe_auc(y_step_all[va_idx], p0_s):.4f} | P1={_safe_auc(y_step_all[va_idx], p1_probs):.4f} | "
            f"P2-BGE={_safe_auc(y_step_all[va_idx], rb['p_step']):.4f} | P2-UniX={_safe_auc(y_step_all[va_idx], ru['p_step']):.4f}",
            flush=True,
        )

    # 2. Hardest Generalization Test: Leave-One-DOMAIN-Out (7 domains) for winning P2-UniXcoder-768!
    print("\n=== Leave-One-DOMAIN-Out Cross-Domain Transfer (0% domain overlap!) ===", flush=True)
    lodo_results: dict[str, Any] = {}
    for dom in sorted(set(domains)):
        va_idx = np.where(domains == dom)[0]
        tr_idx = np.where(domains != dom)[0]
        if len(va_idx) < 8 or len(np.unique(y_step_all[va_idx])) < 2:
            continue
        r_dom = _train_p2_fold(seqs["unixcoder768"][0], tr_idx, va_idx, device, sem_dim=seqs["unixcoder768"][1], d_model=512, n_layers=4, epochs=14)
        p0_dom = _eval_p0(transitions, va_idx)
        lodo_results[dom] = {
            "n_val": int(len(va_idx)),
            "pos_step": int(y_step_all[va_idx].sum()),
            "P0_step_auc": round(_safe_auc(y_step_all[va_idx], p0_dom), 4),
            "P2_unixcoder_step_auc": round(_safe_auc(y_step_all[va_idx], r_dom["p_step"]), 4),
            **_intervention_metrics(y_step_all[va_idx], r_dom["p_step"]),
        }
        print(
            f"  Domain={dom:12s} (n={len(va_idx):4d}, pos={int(y_step_all[va_idx].sum()):2d}) | "
            f"P0={lodo_results[dom]['P0_step_auc']:.4f} -> P2-UniX={lodo_results[dom]['P2_unixcoder_step_auc']:.4f} "
            f"Rec@20%={lodo_results[dom]['recall_at_top20pct']:.4f} (Lift={lodo_results[dom]['lift_at_top20pct']}x)",
            flush=True,
        )

    # Save final 17-task UniXcoder Terminal-JEPA checkpoint
    all_idx = np.arange(len(transitions), dtype=np.int64)
    final_u = _train_p2_fold(seqs["unixcoder768"][0], all_idx, all_idx[:64], device, sem_dim=seqs["unixcoder768"][1], d_model=512, n_layers=4, epochs=args.epochs)
    final_ckpt = REPO_ROOT / "data" / "terminal_jepa_17tasks_unixcoder_15M.pt"
    final_u["model"].save_checkpoint(final_ckpt, extra_meta={"tasks": sorted(set(groups)), "n_transitions": len(transitions), "encoder": "microsoft/unixcoder-base"})

    summary: dict[str, Any] = {}
    for arm, d in oof.items():
        summary[arm] = {
            "step_auc": round(_safe_auc(y_step_all, d["p_step"]), 4),
            "step_ap": round(_safe_ap(y_step_all, d["p_step"]), 4),
            "future3_auc": round(_safe_auc(y_fut_all, d["p_fut"]), 4),
            "future3_ap": round(_safe_ap(y_fut_all, d["p_fut"]), 4),
            **_intervention_metrics(y_step_all, d["p_step"]),
            "mean_eff_rank": round(float(np.mean(ranks[arm])), 2) if ranks[arm] else 0.0,
            "mean_mse_gain_pct": round(float(np.mean(mse_gains[arm])), 2) if mse_gains[arm] else 0.0,
        }

    payload = {
        "n_transitions": len(transitions),
        "n_tasks": len(set(groups)),
        "n_domains": len(set(domains)),
        "domain_counts": dict(Counter(domains)),
        "groupkfold_5fold_summary": summary,
        "leave_one_domain_out": lodo_results,
        "saved_checkpoint": str(final_ckpt),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SPRINT 2: 17-TASK 5-FOLD GROUPKFOLD SUMMARY ===")
    for arm, m in summary.items():
        print(
            f"  {arm:22s} | StepAUC={m['step_auc']:.4f} StepAP={m['step_ap']:.4f} "
            f"Rec@10%={m['recall_at_top10pct']:.4f}({m['lift_at_top10pct']}x) "
            f"Rec@20%={m['recall_at_top20pct']:.4f}({m['lift_at_top20pct']}x) "
            f"Fut3AUC={m['future3_auc']:.4f} r_eff={m['mean_eff_rank']} MSE_gain={m['mean_mse_gain_pct']}%"
        )
    print(f"DONE -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
