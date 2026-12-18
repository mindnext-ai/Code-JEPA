"""Code-JEPA V6 Scientific Ablation Suite (Semantic AST-Diff + Delta-SIGReg + Stress Gate Readiness).

Runs falsifiable, zero-leakage 5-fold Leave-Repos-Out CV experiments strictly inside the local workspace
on the grounded V6 corpus across all 10 Frontier & Frontier-Ultra repositories:
  1. v4_baseline_fixed_sigreg (28/24, critic_mode='v4_full', State SIGReg=0.6)
  2. v5_core_delta_sigreg (28/24, critic_mode='delta_action', State+Delta SIGReg)
  3. v6_semantic_diff_no_sigreg (32/36, critic_mode='delta_action', No SIGReg)
  4. v6_semantic_diff_delta_sigreg (32/36, critic_mode='delta_action', State+Delta SIGReg)

Specifically measures `ast_flip_public_mirage_auroc` alongside Hidden-Fail AUROC, Pooled Public-Mirage AUROC,
Mean Within-Repo Public-Mirage AUROC, Hard-Mirage Pair Acc, DeltaEffRank, PredMSE, Pareto Frontier,
and Online Surprise Consolidation. Saves `data/code_jepa_v6_weights.npz` & `data/last_v6_ablations.json`.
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

from jepa_world_model.dataset import build_v6_corpus, load_v6_corpus
from jepa_world_model.features import V4_ACTION_DIM, V4_STATE_DIM, V6_ACTION_DIM, V6_STATE_DIM
from jepa_world_model.neural_jepa import CodeJEPAConfig, CodeJEPAModel
from run_v4_ablations import _make_repo_folds, compute_roc_auc
from run_v5_ablations import _score_eval_subset, _summarize_v5_corpus, _view_as_v4, _within_repo_mirage_auroc


def run_v6_ablations(
    transitions: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    k_folds: int = 5,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    folds = _make_repo_folds(transitions, k_folds=k_folds)
    v4_t, v4_p = _view_as_v4(transitions, pairs)

    def _eval_regime(
        name: str,
        reg_t: list[dict[str, Any]],
        reg_p: list[dict[str, Any]],
        cfg_kwargs: dict[str, Any],
        collect_folds: bool = False,
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], list[Any]]:
        all_y: list[int] = []
        all_s: list[float] = []
        mir_y: list[int] = []
        mir_s: list[float] = []
        flip_y: list[int] = []
        flip_s: list[float] = []
        all_scored_flat: list[dict[str, Any]] = []
        scored_by_repo: dict[str, list[dict[str, Any]]] = {}
        pair_ok = 0
        pair_tot = 0
        hard_ok = 0
        hard_tot = 0
        eff_ranks: list[float] = []
        delta_ranks: list[float] = []
        mses: list[float] = []
        fold_rows: list[dict[str, Any]] = []
        saved_folds: list[Any] = []

        for f_idx, test_repos in enumerate(folds):
            ts = set(test_repos)
            train_t = [t for t in reg_t if t["repo_name"] not in ts]
            test_t = [t for t in reg_t if t["repo_name"] in ts]
            train_p = [p for p in reg_p if p["repo_name"] not in ts]
            test_p = [p for p in reg_p if p["repo_name"] in ts]

            model = CodeJEPAModel(CodeJEPAConfig(seed=42 + f_idx, **cfg_kwargs))
            model.fit(train_t, train_p, epochs=180, batch_size=32, fit_scalers=True)

            Xs_te = np.array([t["x_s"] for t in test_t], dtype=np.float64)
            Xa_te = np.array([t["x_a"] for t in test_t], dtype=np.float64)
            preds_e, _, _ = model.predict_energies_batch(Xs_te, Xa_te)
            rep_te = model.representation_metrics(test_t)
            eff_ranks.append(float(rep_te["eff_rank"]))
            delta_ranks.append(float(rep_te["delta_eff_rank"]))
            mses.append(float(rep_te["pred_mse"]))

            f_y = [0 if t["hidden_passed"] else 1 for t in test_t]
            f_s = [float(x) for x in preds_e]
            all_y.extend(f_y)
            all_s.extend(f_s)

            f_mir_y: list[int] = []
            f_mir_s: list[float] = []
            f_scored: list[dict[str, Any]] = []
            for t, sc in zip(test_t, f_s):
                row = {**t, "pred_energy": sc}
                scored_by_repo.setdefault(t["repo_name"], []).append(row)
                all_scored_flat.append(row)
                f_scored.append(row)
                if t["pub_passed"]:
                    lbl = 0 if t["hidden_passed"] else 1
                    mir_y.append(lbl)
                    mir_s.append(sc)
                    f_mir_y.append(lbl)
                    f_mir_s.append(sc)
                    # Isolate ast_flip mirages vs hidden_passed fixes
                    if t["hidden_passed"] or t["candidate_kind"].startswith("ast_flip"):
                        flip_y.append(lbl)
                        flip_s.append(sc)

            f_win_mir, _ = _within_repo_mirage_auroc(f_scored)

            f_p_ok = 0
            f_h_ok = 0
            f_h_tot = 0
            if test_p:
                ep, _, _ = model.predict_energies_batch(
                    np.array([p["x_s"] for p in test_p], dtype=np.float64),
                    np.array([p["x_a_pos"] for p in test_p], dtype=np.float64),
                )
                en, _, _ = model.predict_energies_batch(
                    np.array([p["x_s"] for p in test_p], dtype=np.float64),
                    np.array([p["x_a_neg"] for p in test_p], dtype=np.float64),
                )
                ok_mask = ep < en
                f_p_ok = int(np.sum(ok_mask))
                pair_ok += f_p_ok
                pair_tot += len(test_p)
                hm = np.array([bool(p.get("is_hard_mirage_pair")) for p in test_p], dtype=bool)
                f_h_tot = int(np.sum(hm))
                if f_h_tot > 0:
                    f_h_ok = int(np.sum(ok_mask[hm]))
                    hard_ok += f_h_ok
                    hard_tot += f_h_tot

            fold_rows.append(
                {
                    "fold": f_idx + 1,
                    "held_out_repos": test_repos,
                    "blind_hidden_auroc": compute_roc_auc(f_y, f_s),
                    "blind_public_mirage_auroc": compute_roc_auc(f_mir_y, f_mir_s),
                    "within_repo_public_mirage_auroc": f_win_mir,
                    "hard_mirage_pair_acc": round(f_h_ok / max(1, f_h_tot), 4) if f_h_tot > 0 else 0.5,
                    "all_pair_acc": round(f_p_ok / max(1, len(test_p)), 4),
                    "delta_eff_rank": round(float(rep_te["delta_eff_rank"]), 4),
                    "pred_mse": round(float(rep_te["pred_mse"]), 6),
                }
            )
            if collect_folds:
                saved_folds.append((f_idx + 1, test_repos, model, train_t, test_t, test_p))

        mean_within, per_repo = _within_repo_mirage_auroc(all_scored_flat)
        summary = {
            "regime": name,
            "blind_hidden_failure_auroc": compute_roc_auc(all_y, all_s),
            "blind_public_mirage_auroc": compute_roc_auc(mir_y, mir_s),
            "mean_within_repo_public_mirage_auroc": mean_within,
            "ast_flip_only_public_mirage_auroc": compute_roc_auc(flip_y, flip_s),
            "per_repo_public_mirage_auroc": per_repo,
            "unseen_hard_mirage_pair_acc": round(hard_ok / max(1, hard_tot), 6),
            "hard_mirage_pair_correct": hard_ok,
            "hard_mirage_pair_total": hard_tot,
            "unseen_all_pair_acc": round(pair_ok / max(1, pair_tot), 6),
            "pair_correct": pair_ok,
            "pair_total": pair_tot,
            "mean_eff_rank": round(float(np.mean(eff_ranks)), 4),
            "mean_delta_eff_rank": round(float(np.mean(delta_ranks)), 4),
            "mean_pred_mse": round(float(np.mean(mses)), 6),
            "folds": fold_rows,
        }
        return summary, scored_by_repo, saved_folds

    v4_sum, _, _ = _eval_regime(
        "v4_baseline_fixed_sigreg",
        v4_t,
        v4_p,
        {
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
        },
    )
    v5_sum, _, _ = _eval_regime(
        "v5_core_delta_sigreg",
        v4_t,
        v4_p,
        {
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
        },
    )
    v6_nosig_sum, _, _ = _eval_regime(
        "v6_semantic_diff_no_sigreg",
        transitions,
        pairs,
        {
            "state_dim": V6_STATE_DIM,
            "action_dim": V6_ACTION_DIM,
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
        },
    )
    v6_full_sum, v6_scored, v6_folds = _eval_regime(
        "v6_semantic_diff_delta_sigreg",
        transitions,
        pairs,
        {
            "state_dim": V6_STATE_DIM,
            "action_dim": V6_ACTION_DIM,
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
        },
        collect_folds=True,
    )

    # Experiment C: V6 Latent Pre-Pruning Pareto Frontier
    pareto_rows: list[dict[str, Any]] = []
    for keep_frac in (0.20, 0.25, 0.40, 0.50, 1.0):
        repos_ok = 0
        kept_tot = 0
        all_tot = 0
        best_e: list[float] = []
        for _, cands in v6_scored.items():
            ranked = sorted(cands, key=lambda c: c["pred_energy"])
            k_keep = max(1, int(round(len(ranked) * keep_frac)))
            kept = ranked[:k_keep]
            kept_tot += len(kept)
            all_tot += len(ranked)
            if any(c["hidden_passed"] for c in kept):
                repos_ok += 1
            best_e.append(min(c["true_energy"] for c in kept))
        pareto_rows.append(
            {
                "keep_fraction": keep_frac,
                "sandbox_compute_saved_pct": round(100.0 * (1.0 - kept_tot / max(1, all_tot)), 2),
                "repos_retaining_hidden_pass": f"{repos_ok}/{len(v6_scored)}",
                "hidden_pass_retention_pct": round(100.0 * repos_ok / max(1, len(v6_scored)), 1),
                "mean_best_true_energy": round(float(np.mean(best_e)), 6),
            }
        )

    # Experiment D: V6 Online Surprise Consolidation
    consol_folds: list[dict[str, Any]] = []
    for fold_num, test_repos, fold_model, train_t, test_t, test_p in v6_folds:
        if len(test_repos) < 2:
            continue
        r_adapt, r_eval = test_repos[0], test_repos[1]
        adapt_t = [t for t in test_t if t["repo_name"] == r_adapt]
        eval_t = [t for t in test_t if t["repo_name"] == r_eval]
        eval_p = [p for p in test_p if p["repo_name"] == r_eval]
        model_copy = copy.deepcopy(fold_model)
        before = _score_eval_subset(model_copy, eval_t, eval_p)
        cs = model_copy.consolidate_surprise(adapt_t, replay_transitions=train_t, surprise_quantile=0.55, steps=25, lr_scale=0.25)
        after = _score_eval_subset(model_copy, eval_t, eval_p)
        consol_folds.append(
            {
                "fold": fold_num,
                "r_adapt": r_adapt,
                "r_eval": r_eval,
                "adapt_surprise_before": cs["mean_surprise_before"],
                "adapt_surprise_after": cs["mean_surprise_after"],
                "eval_hidden_auroc_before": before["blind_hidden_auroc"],
                "eval_hidden_auroc_after": after["blind_hidden_auroc"],
                "eval_mirage_auroc_before": before["blind_public_mirage_auroc"],
                "eval_mirage_auroc_after": after["blind_public_mirage_auroc"],
                "eval_hard_pair_acc_before": before["hard_mirage_pair_acc"],
                "eval_hard_pair_acc_after": after["hard_mirage_pair_acc"],
            }
        )

    exp_d = {
        "mean_adapt_surprise_before": round(float(np.mean([f["adapt_surprise_before"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_adapt_surprise_after": round(float(np.mean([f["adapt_surprise_after"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_hidden_auroc_before": round(float(np.mean([f["eval_hidden_auroc_before"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_hidden_auroc_after": round(float(np.mean([f["eval_hidden_auroc_after"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_mirage_auroc_before": round(float(np.mean([f["eval_mirage_auroc_before"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_mirage_auroc_after": round(float(np.mean([f["eval_mirage_auroc_after"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_hard_pair_acc_before": round(float(np.mean([f["eval_hard_pair_acc_before"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "mean_eval_hard_pair_acc_after": round(float(np.mean([f["eval_hard_pair_acc_after"] for f in consol_folds])), 6) if consol_folds else 0.0,
        "folds": consol_folds,
    }

    exp_b = {
        "v4_baseline_fixed_sigreg": v4_sum,
        "v5_core_delta_sigreg": v5_sum,
        "v6_semantic_diff_no_sigreg": v6_nosig_sum,
        "v6_semantic_diff_delta_sigreg": v6_full_sum,
    }
    return exp_b, {"pareto_frontier": pareto_rows}, exp_d


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Code-JEPA V6 Semantic-Diff Scientific Ablation Suite")
    parser.add_argument("--corpus-dir", default="e:/Desktop/software/jepa-agent/data/v6_corpus")
    parser.add_argument("--reuse-corpus", action="store_true")
    parser.add_argument("--max-mutants-per-repo", type=int, default=38)
    parser.add_argument("--weights-out", default="e:/Desktop/software/jepa-agent/data/code_jepa_v6_weights.npz")
    parser.add_argument("--report-out", default="e:/Desktop/software/jepa-agent/data/last_v6_ablations.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    corpus_dir = Path(args.corpus_dir)
    if args.reuse_corpus and (corpus_dir / "v6_corpus.jsonl").is_file():
        print(f"Loading cached V6 corpus from {corpus_dir} ...", flush=True)
        transitions, pairs = load_v6_corpus(corpus_dir)
    else:
        print(f"Building grounded V6 Semantic-Diff corpus across 10 Frontier repos (mutants/repo={args.max_mutants_per_repo}) ...", flush=True)
        transitions, pairs = build_v6_corpus(output_dir=corpus_dir, max_mutants_per_repo=args.max_mutants_per_repo)

    c_stats = _summarize_v5_corpus(transitions, pairs)
    print(
        f"V6 Corpus ready: {c_stats['total_transitions']} transitions across {c_stats['num_repos']} repos "
        f"(hidden_pass={c_stats['hidden_passed']}, public_mirages={c_stats['public_mirages']}, "
        f"paired_forks={c_stats['paired_forks']}, hard_mirage_pairs={c_stats['hard_mirage_pairs']})",
        flush=True,
    )

    print("\n--- V6 Apples-to-Apples 5-Fold Leave-Repos-Out CV (0% Repo Overlap) ---", flush=True)
    exp_b, exp_c, exp_d = run_v6_ablations(transitions, pairs, k_folds=5)
    for rkey in (
        "v4_baseline_fixed_sigreg",
        "v5_core_delta_sigreg",
        "v6_semantic_diff_no_sigreg",
        "v6_semantic_diff_delta_sigreg",
    ):
        r = exp_b[rkey]
        print(
            f"  {r['regime']:<30} | Hid={r['blind_hidden_failure_auroc']:.4f} | "
            f"RawMir={r['blind_public_mirage_auroc']:.4f} | "
            f"WinMir={r['mean_within_repo_public_mirage_auroc']:.4f} | "
            f"AstFlip={r['ast_flip_only_public_mirage_auroc']:.4f} | "
            f"HardP={r['unseen_hard_mirage_pair_acc']:.4f} | "
            f"AllP={r['unseen_all_pair_acc']:.4f} | "
            f"dRank={r['mean_delta_eff_rank']:.2f} | MSE={r['mean_pred_mse']:.3f}"
        )

    print("\n--- V6 Latent Pre-Pruning Pareto Frontier ---", flush=True)
    for row in exp_c["pareto_frontier"]:
        print(
            f"  keep={row['keep_fraction']*100:>5.1f}% | Saved={row['sandbox_compute_saved_pct']:>5.1f}% | "
            f"Retained={row['repos_retaining_hidden_pass']} ({row['hidden_pass_retention_pct']:>5.1f}%) | "
            f"MeanBestE={row['mean_best_true_energy']:.4f}"
        )

    print("\n--- V6 Online Surprise Consolidation ---", flush=True)
    print(
        f"  Adapt Surprise: {exp_d['mean_adapt_surprise_before']:.4f} -> {exp_d['mean_adapt_surprise_after']:.4f} | "
        f"Eval HidAUROC: {exp_d['mean_eval_hidden_auroc_before']:.4f} -> {exp_d['mean_eval_hidden_auroc_after']:.4f} | "
        f"Eval MirAUROC: {exp_d['mean_eval_mirage_auroc_before']:.4f} -> {exp_d['mean_eval_mirage_auroc_after']:.4f} | "
        f"Eval HardP: {exp_d['mean_eval_hard_pair_acc_before']:.4f} -> {exp_d['mean_eval_hard_pair_acc_after']:.4f}"
    )

    full_v6 = CodeJEPAModel(
        CodeJEPAConfig(
            state_dim=V6_STATE_DIM,
            action_dim=V6_ACTION_DIM,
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
        )
    )
    full_v6.fit(transitions, pairs, epochs=200, batch_size=32, fit_scalers=True)
    full_v6.save(args.weights_out)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "corpus_summary": c_stats,
        "experiment_b_leave_repos_out_cv": exp_b,
        "experiment_c_latent_pre_pruning_pareto": exp_c,
        "experiment_d_online_surprise_consolidation": exp_d,
        "weights_path": str(args.weights_out),
        "elapsed_sec": elapsed,
    }
    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved V6 weights to: {args.weights_out}")
    print(f"Saved V6 JSON ablation report to: {out_path} (total time {elapsed}s)")


if __name__ == "__main__":
    main()
