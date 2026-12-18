"""Code-JEPA V5 Scientific Ablation Suite (Delta-SIGReg + Translation-Invariant Delta Critic).

Runs four falsifiable, zero-leakage experiments strictly inside the local workspace on the exact same
grounded V5 corpus across all 10 Frontier & Frontier-Ultra repositories:
  - Exp A: State-SIGReg vs Delta-SIGReg Anti-Collapse on V5-Struct features (32/28)
  - Exp B: Apples-to-Apples 5-Fold Leave-Repos-Out Cross-Validation (0% repo overlap):
           1. v4_baseline_fixed_sigreg (V4 28/24, critic_mode='v4_full', fixed SIGReg=0.6)
           2. v5_no_sigreg_delta_critic (V5-Struct 32/28, critic_mode='delta_action', no SIGReg)
           3. v5_struct_delta_sigreg (V5-Struct 32/28, Delta-SIGReg + RMSNorm Delta Critic)
           4. v5_core_delta_sigreg (V4-Core 28/24, Delta-SIGReg + RMSNorm Delta Critic)
  - Exp C: Winning V5 Latent Pre-Pruning Compute-Accuracy Pareto Frontier
  - Exp D: Strict 0%-Leakage Online Surprise-Driven Hard-Negative Consolidation (adapt R_adapt -> eval R_eval)

Saves winning V5 weights (`data/code_jepa_v5_weights.npz`) & JSON report (`data/last_v5_ablations.json`).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "packages" / "world-model" / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from jepa_world_model.dataset import build_v5_corpus, load_v5_corpus
from jepa_world_model.features import (
    V4_ACTION_DIM,
    V4_STATE_DIM,
    V5_STRUCT_ACTION_DIM,
    V5_STRUCT_STATE_DIM,
)
from jepa_world_model.neural_jepa import CodeJEPAConfig, CodeJEPAModel
from run_v4_ablations import _make_repo_folds, compute_roc_auc


def _summarize_v5_corpus(transitions: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    repos = sorted({t["repo_name"] for t in transitions})
    n_pos = sum(1 for t in transitions if t["hidden_passed"])
    n_pub = sum(1 for t in transitions if t["pub_passed"])
    n_mirage = sum(1 for t in transitions if t["is_public_mirage"])
    n_hard_pairs = sum(1 for p in pairs if p.get("is_hard_mirage_pair"))
    hybrid_mirages = sum(1 for t in transitions if t["is_public_mirage"] and "partial_merge_initial" in t["candidate_kind"])
    multisite_mirages = sum(
        1
        for t in transitions
        if t["is_public_mirage"]
        and any(tag in t["candidate_kind"] for tag in ("strip_finally", "multi_drop_guards", "neuter_raise"))
    )
    return {
        "num_repos": len(repos),
        "repos": repos,
        "total_transitions": len(transitions),
        "hidden_passed": n_pos,
        "hidden_failed": len(transitions) - n_pos,
        "public_passed": n_pub,
        "public_mirages": n_mirage,
        "hybrid_public_mirages": hybrid_mirages,
        "multisite_public_mirages": multisite_mirages,
        "paired_forks": len(pairs),
        "hard_mirage_pairs": n_hard_pairs,
    }


def _view_as_v4(
    transitions: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    v4_t = [
        {**t, "x_s": t["x_s_v4"], "x_a": t["x_a_v4"], "x_s_next": t["x_s_next_v4"]}
        for t in transitions
    ]
    v4_p = [
        {**p, "x_s": p["x_s_v4"], "x_a_pos": p["x_a_pos_v4"], "x_a_neg": p["x_a_neg_v4"]}
        for p in pairs
    ]
    return v4_t, v4_p


def _view_as_v5_struct(
    transitions: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    s_t = [
        {
            **t,
            "x_s": t["x_s"][:V5_STRUCT_STATE_DIM],
            "x_a": t["x_a"][:V5_STRUCT_ACTION_DIM],
            "x_s_next": t["x_s_next"][:V5_STRUCT_STATE_DIM],
        }
        for t in transitions
    ]
    s_p = [
        {
            **p,
            "x_s": p["x_s"][:V5_STRUCT_STATE_DIM],
            "x_a_pos": p["x_a_pos"][:V5_STRUCT_ACTION_DIM],
            "x_a_neg": p["x_a_neg"][:V5_STRUCT_ACTION_DIM],
        }
        for p in pairs
    ]
    return s_t, s_p


def run_exp_a_v5_sigreg(transitions: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    s_t, s_p = _view_as_v5_struct(transitions, pairs)
    regimes = [
        (
            "no_sg_no_sigreg",
            CodeJEPAConfig(
                state_dim=V5_STRUCT_STATE_DIM,
                action_dim=V5_STRUCT_ACTION_DIM,
                latent_dim=24,
                hidden_dim=48,
                lr=5e-3,
                lambda_sigreg=0.0,
                lambda_delta_sigreg=0.0,
                lambda_bce=0.0,
                lambda_rank=0.0,
                use_stop_grad=False,
                weight_decay=0.0,
                seed=42,
            ),
        ),
        (
            "sg_no_sigreg",
            CodeJEPAConfig(
                state_dim=V5_STRUCT_STATE_DIM,
                action_dim=V5_STRUCT_ACTION_DIM,
                latent_dim=24,
                hidden_dim=48,
                lr=3e-3,
                lambda_sigreg=0.0,
                lambda_delta_sigreg=0.0,
                lambda_bce=0.5,
                lambda_rank=1.2,
                use_stop_grad=True,
                critic_grad_to_encoder=False,
                critic_mode="delta_action",
                hard_mirage_weight=2.0,
                weight_decay=2e-3,
                seed=42,
            ),
        ),
        (
            "state_sigreg_only",
            CodeJEPAConfig(
                state_dim=V5_STRUCT_STATE_DIM,
                action_dim=V5_STRUCT_ACTION_DIM,
                latent_dim=24,
                hidden_dim=48,
                lr=3e-3,
                lambda_sigreg=0.6,
                lambda_delta_sigreg=0.0,
                lambda_bce=0.5,
                lambda_rank=1.2,
                use_stop_grad=True,
                critic_grad_to_encoder=False,
                critic_mode="delta_action",
                hard_mirage_weight=2.0,
                weight_decay=2e-3,
                seed=42,
            ),
        ),
        (
            "v5_state_plus_delta_sigreg",
            CodeJEPAConfig(
                state_dim=V5_STRUCT_STATE_DIM,
                action_dim=V5_STRUCT_ACTION_DIM,
                latent_dim=24,
                hidden_dim=48,
                lr=3e-3,
                lambda_sigreg=0.25,
                lambda_delta_sigreg=0.35,
                lambda_bce=0.5,
                lambda_rank=1.2,
                use_stop_grad=True,
                critic_grad_to_encoder=False,
                critic_mode="delta_action",
                hard_mirage_weight=2.0,
                weight_decay=2e-3,
                seed=42,
            ),
        ),
    ]

    results: dict[str, Any] = {}
    for name, cfg in regimes:
        model = CodeJEPAModel(cfg)
        hist = model.fit(s_t, s_p if cfg.lambda_rank > 0 else None, epochs=180, batch_size=32)
        rep = model.representation_metrics(s_t)
        results[name] = {
            "final_eff_rank": round(rep["eff_rank"], 4),
            "final_delta_eff_rank": round(rep["delta_eff_rank"], 4),
            "max_possible_rank": cfg.latent_dim,
            "mean_var": round(rep["mean_var"], 4),
            "offdiag_rms": round(rep["offdiag_rms"], 4),
            "pred_mse": round(rep["pred_mse"], 6),
            "eff_rank_curve": [round(h["eff_rank"], 3) for h in hist[::30]] + ([round(hist[-1]["eff_rank"], 3)] if hist else []),
        }
    return results


def _within_repo_mirage_auroc(scored_rows: list[dict[str, Any]]) -> tuple[float, list[dict[str, Any]]]:
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for row in scored_rows:
        if row["pub_passed"]:
            by_repo.setdefault(row["repo_name"], []).append(row)

    repo_aucs: list[dict[str, Any]] = []
    for rname in sorted(by_repo):
        rows = by_repo[rname]
        y = [0 if r["hidden_passed"] else 1 for r in rows]
        if len(set(y)) < 2:
            continue
        s = [float(r["pred_energy"]) for r in rows]
        auc = compute_roc_auc(y, s)
        repo_aucs.append({"repo": rname, "n_pub_pass": len(rows), "n_mirage": int(sum(y)), "auroc": auc})
    mean_auc = round(float(np.mean([r["auroc"] for r in repo_aucs])), 6) if repo_aucs else 0.5
    return mean_auc, repo_aucs


def _score_eval_subset(
    model: CodeJEPAModel,
    eval_t: list[dict[str, Any]],
    eval_p: list[dict[str, Any]],
) -> dict[str, float]:
    Xs = np.array([t["x_s"] for t in eval_t], dtype=np.float64)
    Xa = np.array([t["x_a"] for t in eval_t], dtype=np.float64)
    preds, _, _ = model.predict_energies_batch(Xs, Xa)
    y_all = [0 if t["hidden_passed"] else 1 for t in eval_t]
    s_all = [float(x) for x in preds]
    y_mir = [0 if t["hidden_passed"] else 1 for t in eval_t if t["pub_passed"]]
    s_mir = [float(sc) for t, sc in zip(eval_t, s_all) if t["pub_passed"]]
    hard_p = [p for p in eval_p if p.get("is_hard_mirage_pair")]
    if hard_p:
        P_xs = np.array([p["x_s"] for p in hard_p], dtype=np.float64)
        P_xap = np.array([p["x_a_pos"] for p in hard_p], dtype=np.float64)
        P_xan = np.array([p["x_a_neg"] for p in hard_p], dtype=np.float64)
        ep, _, _ = model.predict_energies_batch(P_xs, P_xap)
        en, _, _ = model.predict_energies_batch(P_xs, P_xan)
        hard_acc = float(np.mean(ep < en))
    else:
        hard_acc = 0.5
    rep = model.representation_metrics(eval_t)
    return {
        "blind_hidden_auroc": compute_roc_auc(y_all, s_all),
        "blind_public_mirage_auroc": compute_roc_auc(y_mir, s_mir),
        "hard_mirage_pair_acc": round(hard_acc, 6),
        "eff_rank": round(float(rep["eff_rank"]), 4),
        "delta_eff_rank": round(float(rep["delta_eff_rank"]), 4),
        "pred_mse": round(float(rep["pred_mse"]), 6),
    }


def run_exp_b_c_d(
    transitions: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    k_folds: int = 5,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    folds = _make_repo_folds(transitions, k_folds=k_folds)
    v4_t, v4_p = _view_as_v4(transitions, pairs)
    v5s_t, v5s_p = _view_as_v5_struct(transitions, pairs)

    def _eval_regime(
        name: str,
        reg_t: list[dict[str, Any]],
        reg_p: list[dict[str, Any]],
        cfg_kwargs: dict[str, Any],
        collect_fold_models: bool = False,
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], list[Any]]:
        all_y_fail: list[int] = []
        all_scores: list[float] = []
        mirage_y_fail: list[int] = []
        mirage_scores: list[float] = []
        clean_mir_y: list[int] = []
        clean_mir_s: list[float] = []
        pair_correct = 0
        pair_total = 0
        hard_pair_correct = 0
        hard_pair_total = 0
        fold_rows: list[dict[str, Any]] = []
        scored_by_repo: dict[str, list[dict[str, Any]]] = {}
        all_scored_flat: list[dict[str, Any]] = []
        infer_ms_samples: list[float] = []
        eff_ranks: list[float] = []
        delta_eff_ranks: list[float] = []
        pred_mses: list[float] = []
        saved_folds: list[Any] = []

        for f_idx, test_repos in enumerate(folds):
            test_set = set(test_repos)
            train_t = [t for t in reg_t if t["repo_name"] not in test_set]
            test_t = [t for t in reg_t if t["repo_name"] in test_set]
            train_p = [p for p in reg_p if p["repo_name"] not in test_set]
            test_p = [p for p in reg_p if p["repo_name"] in test_set]

            cfg = CodeJEPAConfig(seed=42 + f_idx, **cfg_kwargs)
            model = CodeJEPAModel(cfg)
            model.fit(train_t, train_p, epochs=180, batch_size=32, fit_scalers=True)

            t_inf0 = time.perf_counter()
            Xs_te = np.array([t["x_s"] for t in test_t], dtype=np.float64)
            Xa_te = np.array([t["x_a"] for t in test_t], dtype=np.float64)
            preds_e, _, _ = model.predict_energies_batch(Xs_te, Xa_te)
            infer_ms_samples.append((time.perf_counter() - t_inf0) * 1000.0)

            rep_te = model.representation_metrics(test_t)
            eff_ranks.append(float(rep_te["eff_rank"]))
            delta_eff_ranks.append(float(rep_te["delta_eff_rank"]))
            pred_mses.append(float(rep_te["pred_mse"]))

            f_y = [0 if t["hidden_passed"] else 1 for t in test_t]
            f_s = [float(x) for x in preds_e]
            all_y_fail.extend(f_y)
            all_scores.extend(f_s)

            f_mir_y: list[int] = []
            f_mir_s: list[float] = []
            f_scored: list[dict[str, Any]] = []
            for t, sc in zip(test_t, f_s):
                row = {**t, "pred_energy": sc}
                scored_by_repo.setdefault(t["repo_name"], []).append(row)
                all_scored_flat.append(row)
                f_scored.append(row)
                if t["pub_passed"]:
                    mir_lbl = 0 if t["hidden_passed"] else 1
                    mirage_y_fail.append(mir_lbl)
                    mirage_scores.append(sc)
                    f_mir_y.append(mir_lbl)
                    f_mir_s.append(sc)
                    if t["candidate_kind"].startswith("golden_") or (
                        not t["hidden_passed"] and not t["candidate_kind"].startswith("ast_flip")
                    ):
                        clean_mir_y.append(mir_lbl)
                        clean_mir_s.append(sc)

            f_within_mir, _ = _within_repo_mirage_auroc(f_scored)

            f_pair_ok = 0
            f_hard_ok = 0
            f_hard_tot = 0
            if test_p:
                P_xs = np.array([p["x_s"] for p in test_p], dtype=np.float64)
                P_xap = np.array([p["x_a_pos"] for p in test_p], dtype=np.float64)
                P_xan = np.array([p["x_a_neg"] for p in test_p], dtype=np.float64)
                ep, _, _ = model.predict_energies_batch(P_xs, P_xap)
                en, _, _ = model.predict_energies_batch(P_xs, P_xan)
                ok_mask = ep < en
                f_pair_ok = int(np.sum(ok_mask))
                pair_correct += f_pair_ok
                pair_total += len(test_p)

                hard_mask = np.array([bool(p.get("is_hard_mirage_pair")) for p in test_p], dtype=bool)
                f_hard_tot = int(np.sum(hard_mask))
                if f_hard_tot > 0:
                    f_hard_ok = int(np.sum(ok_mask[hard_mask]))
                    hard_pair_correct += f_hard_ok
                    hard_pair_total += f_hard_tot

            fold_rows.append(
                {
                    "fold": f_idx + 1,
                    "held_out_repos": test_repos,
                    "n_test_transitions": len(test_t),
                    "blind_hidden_auroc": compute_roc_auc(f_y, f_s),
                    "blind_public_mirage_auroc": compute_roc_auc(f_mir_y, f_mir_s),
                    "within_repo_public_mirage_auroc": f_within_mir,
                    "hard_mirage_pair_acc": round(f_hard_ok / max(1, f_hard_tot), 4) if f_hard_tot > 0 else 0.5,
                    "all_pair_acc": round(f_pair_ok / max(1, len(test_p)), 4),
                    "eff_rank": round(float(rep_te["eff_rank"]), 4),
                    "delta_eff_rank": round(float(rep_te["delta_eff_rank"]), 4),
                    "pred_mse": round(float(rep_te["pred_mse"]), 6),
                }
            )
            if collect_fold_models:
                saved_folds.append((f_idx + 1, test_repos, model, train_t, test_t, test_p))

        mean_within_mir, per_repo_mir = _within_repo_mirage_auroc(all_scored_flat)
        summary = {
            "regime": name,
            "blind_hidden_failure_auroc": compute_roc_auc(all_y_fail, all_scores),
            "blind_public_mirage_auroc": compute_roc_auc(mirage_y_fail, mirage_scores),
            "mean_within_repo_public_mirage_auroc": mean_within_mir,
            "clean_non_flip_public_mirage_auroc": compute_roc_auc(clean_mir_y, clean_mir_s),
            "per_repo_public_mirage_auroc": per_repo_mir,
            "n_public_passing_eval": len(mirage_y_fail),
            "n_public_mirages_eval": int(sum(mirage_y_fail)),
            "unseen_hard_mirage_pair_acc": round(hard_pair_correct / max(1, hard_pair_total), 6),
            "hard_mirage_pair_correct": hard_pair_correct,
            "hard_mirage_pair_total": hard_pair_total,
            "unseen_all_pair_acc": round(pair_correct / max(1, pair_total), 6),
            "pair_correct": pair_correct,
            "pair_total": pair_total,
            "mean_eff_rank": round(float(np.mean(eff_ranks)), 4),
            "mean_delta_eff_rank": round(float(np.mean(delta_eff_ranks)), 4),
            "mean_pred_mse": round(float(np.mean(pred_mses)), 6),
            "mean_fold_batch_infer_ms": round(float(np.mean(infer_ms_samples)), 4),
            "folds": fold_rows,
        }
        return summary, scored_by_repo, saved_folds

    v4_cfg = {
        "state_dim": V4_STATE_DIM,
        "action_dim": V4_ACTION_DIM,
        "latent_dim": 32,
        "hidden_dim": 64,
        "lr": 3e-3,
        "lambda_sigreg": 0.6,
        "lambda_delta_sigreg": 0.0,
        "lambda_bce": 0.6,
        "lambda_rank": 1.0,
        "use_stop_grad": True,
        "critic_grad_to_encoder": False,
        "critic_mode": "v4_full",
    }
    v5_nosig_cfg = {
        "state_dim": V5_STRUCT_STATE_DIM,
        "action_dim": V5_STRUCT_ACTION_DIM,
        "latent_dim": 24,
        "hidden_dim": 48,
        "lr": 3e-3,
        "lambda_sigreg": 0.0,
        "lambda_delta_sigreg": 0.0,
        "lambda_bce": 0.5,
        "lambda_rank": 1.2,
        "use_stop_grad": True,
        "critic_grad_to_encoder": False,
        "critic_mode": "delta_action",
        "hard_mirage_weight": 2.0,
        "weight_decay": 2e-3,
    }
    v5_struct_cfg = {
        "state_dim": V5_STRUCT_STATE_DIM,
        "action_dim": V5_STRUCT_ACTION_DIM,
        "latent_dim": 24,
        "hidden_dim": 48,
        "lr": 3e-3,
        "lambda_sigreg": 0.25,
        "lambda_delta_sigreg": 0.35,
        "lambda_bce": 0.5,
        "lambda_rank": 1.2,
        "use_stop_grad": True,
        "critic_grad_to_encoder": False,
        "critic_mode": "delta_action",
        "hard_mirage_weight": 2.0,
        "weight_decay": 2e-3,
    }
    v5_core_cfg = {
        "state_dim": V4_STATE_DIM,
        "action_dim": V4_ACTION_DIM,
        "latent_dim": 24,
        "hidden_dim": 48,
        "lr": 3e-3,
        "lambda_sigreg": 0.25,
        "lambda_delta_sigreg": 0.35,
        "lambda_bce": 0.5,
        "lambda_rank": 1.2,
        "use_stop_grad": True,
        "critic_grad_to_encoder": False,
        "critic_mode": "delta_action",
        "hard_mirage_weight": 2.0,
        "weight_decay": 2e-3,
    }

    v4_summary, _, _ = _eval_regime("v4_baseline_fixed_sigreg", v4_t, v4_p, v4_cfg)
    v5_nosig_summary, _, _ = _eval_regime("v5_no_sigreg_delta_critic", v5s_t, v5s_p, v5_nosig_cfg)
    v5_struct_summary, v5_struct_scored, v5_struct_folds = _eval_regime(
        "v5_struct_delta_sigreg", v5s_t, v5s_p, v5_struct_cfg, collect_fold_models=True
    )
    v5_core_summary, v5_core_scored, v5_core_folds = _eval_regime(
        "v5_core_delta_sigreg", v4_t, v4_p, v5_core_cfg, collect_fold_models=True
    )

    def _mean_key_metrics(s: dict[str, Any]) -> float:
        return (
            s["blind_hidden_failure_auroc"]
            + s["blind_public_mirage_auroc"]
            + s["mean_within_repo_public_mirage_auroc"]
        ) / 3.0

    if _mean_key_metrics(v5_core_summary) >= _mean_key_metrics(v5_struct_summary):
        winner_name = "v5_core_delta_sigreg"
        winner_cfg = v5_core_cfg
        winner_scored = v5_core_scored
        winner_folds = v5_core_folds
    else:
        winner_name = "v5_struct_delta_sigreg"
        winner_cfg = v5_struct_cfg
        winner_scored = v5_struct_scored
        winner_folds = v5_struct_folds

    # Experiment C: Winning V5 Latent Pre-Pruning Pareto Frontier
    pareto_rows: list[dict[str, Any]] = []
    for keep_frac in (0.20, 0.25, 0.40, 0.50, 0.75, 1.0):
        repos_retained_hidden_pass = 0
        total_kept = 0
        total_all = 0
        best_true_energies: list[float] = []
        for _, cands in winner_scored.items():
            ranked = sorted(cands, key=lambda c: c["pred_energy"])
            k_keep = max(1, int(round(len(ranked) * keep_frac)))
            kept = ranked[:k_keep]
            total_kept += len(kept)
            total_all += len(ranked)
            if any(c["hidden_passed"] for c in kept):
                repos_retained_hidden_pass += 1
            best_true_energies.append(min(c["true_energy"] for c in kept))
        pareto_rows.append(
            {
                "keep_fraction": keep_frac,
                "sandbox_compute_saved_pct": round(100.0 * (1.0 - total_kept / max(1, total_all)), 2),
                "repos_retaining_hidden_pass": f"{repos_retained_hidden_pass}/{len(winner_scored)}",
                "hidden_pass_retention_pct": round(100.0 * repos_retained_hidden_pass / max(1, len(winner_scored)), 1),
                "mean_best_true_energy": round(float(np.mean(best_true_energies)), 6),
            }
        )

    # Experiment D: Strict 0%-Future-Leakage Online Surprise Consolidation
    consol_folds: list[dict[str, Any]] = []
    for fold_num, test_repos, fold_model, train_t, test_t, test_p in winner_folds:
        if len(test_repos) < 2:
            continue
        r_adapt, r_eval = test_repos[0], test_repos[1]
        adapt_t = [t for t in test_t if t["repo_name"] == r_adapt]
        eval_t = [t for t in test_t if t["repo_name"] == r_eval]
        eval_p = [p for p in test_p if p["repo_name"] == r_eval]

        model_copy = copy.deepcopy(fold_model)
        before_eval = _score_eval_subset(model_copy, eval_t, eval_p)
        consol_stats = model_copy.consolidate_surprise(
            observed_transitions=adapt_t,
            replay_transitions=train_t,
            surprise_quantile=0.55,
            steps=25,
            lr_scale=0.25,
        )
        after_eval = _score_eval_subset(model_copy, eval_t, eval_p)
        consol_folds.append(
            {
                "fold": fold_num,
                "r_adapt": r_adapt,
                "r_eval": r_eval,
                "adapt_surprise_before": consol_stats["mean_surprise_before"],
                "adapt_surprise_after": consol_stats["mean_surprise_after"],
                "eval_hidden_auroc_before": before_eval["blind_hidden_auroc"],
                "eval_hidden_auroc_after": after_eval["blind_hidden_auroc"],
                "eval_mirage_auroc_before": before_eval["blind_public_mirage_auroc"],
                "eval_mirage_auroc_after": after_eval["blind_public_mirage_auroc"],
                "eval_hard_pair_acc_before": before_eval["hard_mirage_pair_acc"],
                "eval_hard_pair_acc_after": after_eval["hard_mirage_pair_acc"],
                "eval_eff_rank_before": before_eval["eff_rank"],
                "eval_eff_rank_after": after_eval["eff_rank"],
                "eval_delta_eff_rank_before": before_eval["delta_eff_rank"],
                "eval_delta_eff_rank_after": after_eval["delta_eff_rank"],
            }
        )

    exp_d = {
        "winner_regime": winner_name,
        "mean_adapt_surprise_before": round(float(np.mean([f["adapt_surprise_before"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_adapt_surprise_after": round(float(np.mean([f["adapt_surprise_after"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_hidden_auroc_before": round(float(np.mean([f["eval_hidden_auroc_before"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_hidden_auroc_after": round(float(np.mean([f["eval_hidden_auroc_after"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_mirage_auroc_before": round(float(np.mean([f["eval_mirage_auroc_before"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_mirage_auroc_after": round(float(np.mean([f["eval_mirage_auroc_after"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_hard_pair_acc_before": round(float(np.mean([f["eval_hard_pair_acc_before"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_hard_pair_acc_after": round(float(np.mean([f["eval_hard_pair_acc_after"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_eff_rank_before": round(float(np.mean([f["eval_eff_rank_before"] for f in consol_folds])), 4) if consol_folds else 0.0,
        "mean_eval_eff_rank_after": round(float(np.mean([f["eval_eff_rank_after"] for f in consol_folds])), 4) if consol_folds else 0.0,
        "mean_eval_delta_eff_rank_before": round(float(np.mean([f["eval_delta_eff_rank_before"] for f in consol_folds])), 4) if consol_folds else 0.0,
        "mean_eval_delta_eff_rank_after": round(float(np.mean([f["eval_delta_eff_rank_after"] for f in consol_folds])), 4) if consol_folds else 0.0,
        "folds": consol_folds,
    }

    exp_b = {
        "v4_baseline_fixed_sigreg": v4_summary,
        "v5_no_sigreg_delta_critic": v5_nosig_summary,
        "v5_struct_delta_sigreg": v5_struct_summary,
        "v5_core_delta_sigreg": v5_core_summary,
        "random_baseline": {
            "blind_hidden_failure_auroc": 0.5,
            "blind_public_mirage_auroc": 0.5,
            "mean_within_repo_public_mirage_auroc": 0.5,
            "clean_non_flip_public_mirage_auroc": 0.5,
            "unseen_hard_mirage_pair_acc": 0.5,
            "unseen_all_pair_acc": 0.5,
        },
    }
    exp_c = {"winner_regime": winner_name, "pareto_frontier": pareto_rows}
    return exp_b, exp_c, exp_d, winner_name, winner_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Code-JEPA V5 Scientific Ablation Suite")
    parser.add_argument("--corpus-dir", default="e:/Desktop/software/jepa-agent/data/v5_corpus")
    parser.add_argument("--reuse-corpus", action="store_true")
    parser.add_argument("--max-mutants-per-repo", type=int, default=38)
    parser.add_argument("--weights-out", default="e:/Desktop/software/jepa-agent/data/code_jepa_v5_weights.npz")
    parser.add_argument("--report-out", default="e:/Desktop/software/jepa-agent/data/last_v5_ablations.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    corpus_dir = Path(args.corpus_dir)
    if args.reuse_corpus and (corpus_dir / "v5_corpus.jsonl").is_file():
        print(f"Loading cached V5 corpus from {corpus_dir} ...", flush=True)
        transitions, pairs = load_v5_corpus(corpus_dir)
    else:
        print(f"Building grounded V5 corpus across 10 Frontier repos (mutants/repo={args.max_mutants_per_repo}) ...", flush=True)
        transitions, pairs = build_v5_corpus(output_dir=corpus_dir, max_mutants_per_repo=args.max_mutants_per_repo)

    c_stats = _summarize_v5_corpus(transitions, pairs)
    print(
        f"V5 Corpus ready: {c_stats['total_transitions']} transitions across {c_stats['num_repos']} repos "
        f"(hidden_pass={c_stats['hidden_passed']}, public_mirages={c_stats['public_mirages']} "
        f"[hybrid={c_stats['hybrid_public_mirages']}, multisite={c_stats['multisite_public_mirages']}], "
        f"paired_forks={c_stats['paired_forks']}, hard_mirage_pairs={c_stats['hard_mirage_pairs']})",
        flush=True,
    )

    print("\n--- Experiment A: State-SIGReg vs Delta-SIGReg Anti-Collapse on V5-Struct ---", flush=True)
    exp_a = run_exp_a_v5_sigreg(transitions, pairs)
    for rname, metrics in exp_a.items():
        print(
            f"  {rname:<26} | StateEffRank={metrics['final_eff_rank']:>5.2f} | "
            f"DeltaEffRank={metrics['final_delta_eff_rank']:>5.2f}/{metrics['max_possible_rank']} | "
            f"MeanVar={metrics['mean_var']:.4f} | OffDiagRMS={metrics['offdiag_rms']:.4f} | PredMSE={metrics['pred_mse']:.5f}"
        )

    print("\n--- Experiment B: Apples-to-Apples 5-Fold Leave-Repos-Out CV (0% Repo Overlap) ---", flush=True)
    exp_b, exp_c, exp_d, winner_name, winner_cfg = run_exp_b_c_d(transitions, pairs, k_folds=5)
    for rkey in (
        "v4_baseline_fixed_sigreg",
        "v5_no_sigreg_delta_critic",
        "v5_struct_delta_sigreg",
        "v5_core_delta_sigreg",
    ):
        r = exp_b[rkey]
        print(
            f"  {r['regime']:<27} | Hid={r['blind_hidden_failure_auroc']:.4f} | "
            f"RawMir={r['blind_public_mirage_auroc']:.4f} | "
            f"WinMir={r['mean_within_repo_public_mirage_auroc']:.4f} | "
            f"CleanMir={r['clean_non_flip_public_mirage_auroc']:.4f} | "
            f"HardP={r['unseen_hard_mirage_pair_acc']:.4f} | "
            f"AllP={r['unseen_all_pair_acc']:.4f} | "
            f"dRank={r['mean_delta_eff_rank']:.2f} | MSE={r['mean_pred_mse']:.3f}"
        )

    print(f"\n--- Per-Fold Comparison (V4 Baseline vs V5-Struct vs V5-Core) [winner={winner_name}] ---", flush=True)
    for f4, f5s, f5c in zip(
        exp_b["v4_baseline_fixed_sigreg"]["folds"],
        exp_b["v5_struct_delta_sigreg"]["folds"],
        exp_b["v5_core_delta_sigreg"]["folds"],
    ):
        print(
            f"  Fold {f5s['fold']} {f5s['held_out_repos']}: "
            f"Hid {f4['blind_hidden_auroc']:.3f} -> S={f5s['blind_hidden_auroc']:.3f} / C={f5c['blind_hidden_auroc']:.3f} | "
            f"WinMir {f4['within_repo_public_mirage_auroc']:.3f} -> S={f5s['within_repo_public_mirage_auroc']:.3f} / C={f5c['within_repo_public_mirage_auroc']:.3f}"
        )

    print(f"\n--- Experiment C: Winning V5 ({winner_name}) Latent Pre-Pruning Pareto Frontier ---", flush=True)
    for row in exp_c["pareto_frontier"]:
        print(
            f"  keep={row['keep_fraction']*100:>5.1f}% | Sandbox Saved={row['sandbox_compute_saved_pct']:>5.1f}% | "
            f"Repos Retaining Passing Fix={row['repos_retaining_hidden_pass']} ({row['hidden_pass_retention_pct']:>5.1f}%) | "
            f"MeanBestTrueEnergy={row['mean_best_true_energy']:.4f}"
        )

    print(f"\n--- Experiment D: Online Surprise Consolidation ({winner_name}) ---", flush=True)
    print(
        f"  Adapt Surprise: {exp_d['mean_adapt_surprise_before']:.4f} -> {exp_d['mean_adapt_surprise_after']:.4f} | "
        f"Eval HidAUROC: {exp_d['mean_eval_hidden_auroc_before']:.4f} -> {exp_d['mean_eval_hidden_auroc_after']:.4f} | "
        f"Eval MirAUROC: {exp_d['mean_eval_mirage_auroc_before']:.4f} -> {exp_d['mean_eval_mirage_auroc_after']:.4f} | "
        f"Eval HardP: {exp_d['mean_eval_hard_pair_acc_before']:.4f} -> {exp_d['mean_eval_hard_pair_acc_after']:.4f} | "
        f"dRank: {exp_d['mean_eval_delta_eff_rank_before']:.2f} -> {exp_d['mean_eval_delta_eff_rank_after']:.2f}"
    )

    if winner_name == "v5_core_delta_sigreg":
        fit_t, fit_p = _view_as_v4(transitions, pairs)
    else:
        fit_t, fit_p = _view_as_v5_struct(transitions, pairs)

    full_v5 = CodeJEPAModel(CodeJEPAConfig(**winner_cfg, seed=42))
    full_v5.fit(fit_t, fit_p, epochs=200, batch_size=32, fit_scalers=True)
    full_v5.save(args.weights_out)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "corpus_summary": c_stats,
        "experiment_a_sigreg_anti_collapse": exp_a,
        "experiment_b_leave_repos_out_cv": exp_b,
        "experiment_c_latent_pre_pruning_pareto": exp_c,
        "experiment_d_online_surprise_consolidation": exp_d,
        "winner_regime": winner_name,
        "winner_config": winner_cfg,
        "weights_path": str(args.weights_out),
        "elapsed_sec": elapsed,
    }
    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved winning V5 weights ({winner_name}) to: {args.weights_out}")
    print(f"Saved JSON ablation report to: {out_path} (total time {elapsed}s)")


if __name__ == "__main__":
    main()
