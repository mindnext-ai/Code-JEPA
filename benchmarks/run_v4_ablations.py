"""Phase R3 Scientific Ablation Suite for Continuous Latent Neural Code-JEPA V4.

Runs three falsifiable, zero-leakage experiments strictly inside the local workspace:
  - Exp A: SIGReg Anti-Collapse Ablation (No-SG+No-SIGReg vs SG+No-SIGReg vs SG+SIGReg)
  - Exp B: Strict 5-Fold Leave-Repos-Out Cross-Validation (0% repo overlap):
           Blind Hidden-Failure AUROC, Blind Hard Public-Mirage AUROC, Paired Ranking Acc
  - Exp C: Latent Pre-Pruning Compute-Accuracy Pareto Frontier & latency measurement
Saves trained full model weights (`data/code_jepa_v4_weights.npz`) & JSON report (`data/last_v4_ablations.json`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "packages" / "world-model" / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from jepa_world_model.dataset import build_v4_corpus, load_v4_corpus
from jepa_world_model.neural_jepa import CodeJEPAConfig, CodeJEPAModel


def compute_roc_auc(y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray) -> float:
    """Compute exact ROC AUC with tie averaging (returns 0.5 if single-class)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys)
    ys_sorted = ys[order]
    yt_sorted = yt[order]
    ranks = np.zeros(len(ys), dtype=np.float64)
    i = 0
    while i < len(ys_sorted):
        j = i + 1
        while j < len(ys_sorted) and ys_sorted[j] == ys_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[yt_sorted == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 6)


def _summarize_corpus(transitions: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    repos = sorted({t["repo_name"] for t in transitions})
    n_pos = sum(1 for t in transitions if t["hidden_passed"])
    n_pub = sum(1 for t in transitions if t["pub_passed"])
    n_mirage = sum(1 for t in transitions if t["is_public_mirage"])
    n_hard_pairs = sum(1 for p in pairs if p.get("is_hard_mirage_pair"))
    return {
        "num_repos": len(repos),
        "repos": repos,
        "total_transitions": len(transitions),
        "hidden_passed": n_pos,
        "hidden_failed": len(transitions) - n_pos,
        "public_passed": n_pub,
        "public_mirages": n_mirage,
        "paired_forks": len(pairs),
        "hard_mirage_pairs": n_hard_pairs,
    }


def run_exp_a_sigreg(transitions: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    regimes = [
        (
            "no_sg_no_sigreg",
            CodeJEPAConfig(
                latent_dim=32,
                hidden_dim=64,
                lr=5e-3,
                lambda_sigreg=0.0,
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
                latent_dim=32,
                hidden_dim=64,
                lr=3e-3,
                lambda_sigreg=0.0,
                lambda_bce=0.5,
                lambda_rank=1.0,
                use_stop_grad=True,
                weight_decay=1e-4,
                seed=42,
            ),
        ),
        (
            "sg_sigreg_lejepa",
            CodeJEPAConfig(
                latent_dim=32,
                hidden_dim=64,
                lr=3e-3,
                lambda_sigreg=0.6,
                lambda_bce=0.6,
                lambda_rank=1.0,
                use_stop_grad=True,
                weight_decay=1e-4,
                seed=42,
            ),
        ),
    ]

    results: dict[str, Any] = {}
    for name, cfg in regimes:
        model = CodeJEPAModel(cfg)
        hist = model.fit(transitions, pairs if cfg.lambda_rank > 0 else None, epochs=180, batch_size=32)
        rep = model.representation_metrics(transitions)
        results[name] = {
            "final_eff_rank": round(rep["eff_rank"], 4),
            "max_possible_rank": cfg.latent_dim,
            "mean_var": round(rep["mean_var"], 4),
            "offdiag_rms": round(rep["offdiag_rms"], 4),
            "pred_mse": round(rep["pred_mse"], 6),
            "eff_rank_curve": [round(h["eff_rank"], 3) for h in hist[::30]] + ([round(hist[-1]["eff_rank"], 3)] if hist else []),
        }
    return results


def _make_repo_folds(transitions: list[dict[str, Any]], k_folds: int = 5) -> list[list[str]]:
    # Interleave standard and ultra repos across folds so every fold spans both suites
    std_repos = sorted({t["repo_name"] for t in transitions if t["suite"] == "standard"})
    ult_repos = sorted({t["repo_name"] for t in transitions if t["suite"] == "ultra"})
    ordered = []
    for i in range(max(len(std_repos), len(ult_repos))):
        if i < len(std_repos):
            ordered.append(std_repos[i])
        if i < len(ult_repos):
            ordered.append(ult_repos[i])
    folds: list[list[str]] = [[] for _ in range(k_folds)]
    for idx, rname in enumerate(ordered):
        folds[idx % k_folds].append(rname)
    return [f for f in folds if f]


def run_exp_b_and_c_cv(
    transitions: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    k_folds: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    folds = _make_repo_folds(transitions, k_folds=k_folds)

    def _eval_regime(name: str, cfg_kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        all_y_fail: list[int] = []
        all_scores: list[float] = []
        mirage_y_fail: list[int] = []
        mirage_scores: list[float] = []
        pair_correct = 0
        pair_total = 0
        fold_rows: list[dict[str, Any]] = []
        scored_by_repo: dict[str, list[dict[str, Any]]] = {}
        infer_ms_samples: list[float] = []

        for f_idx, test_repos in enumerate(folds):
            test_set = set(test_repos)
            train_t = [t for t in transitions if t["repo_name"] not in test_set]
            test_t = [t for t in transitions if t["repo_name"] in test_set]
            train_p = [p for p in pairs if p["repo_name"] not in test_set]
            test_p = [p for p in pairs if p["repo_name"] in test_set]

            cfg = CodeJEPAConfig(seed=42 + f_idx, **cfg_kwargs)
            model = CodeJEPAModel(cfg)
            # Scalers fit strictly on train_t ONLY!
            model.fit(train_t, train_p, epochs=220, batch_size=32, fit_scalers=True)

            t_inf0 = time.perf_counter()
            Xs_te = np.array([t["x_s"] for t in test_t], dtype=np.float64)
            Xa_te = np.array([t["x_a"] for t in test_t], dtype=np.float64)
            preds_e, _, _ = model.predict_energies_batch(Xs_te, Xa_te)
            infer_ms_samples.append((time.perf_counter() - t_inf0) * 1000.0)

            f_y = [0 if t["hidden_passed"] else 1 for t in test_t]
            f_s = [float(x) for x in preds_e]
            all_y_fail.extend(f_y)
            all_scores.extend(f_s)

            for t, sc in zip(test_t, f_s):
                scored_by_repo.setdefault(t["repo_name"], []).append({**t, "pred_energy": sc})
                if t["pub_passed"]:
                    mirage_y_fail.append(0 if t["hidden_passed"] else 1)
                    mirage_scores.append(sc)

            f_pair_ok = 0
            if test_p:
                P_xs = np.array([p["x_s"] for p in test_p], dtype=np.float64)
                P_xap = np.array([p["x_a_pos"] for p in test_p], dtype=np.float64)
                P_xan = np.array([p["x_a_neg"] for p in test_p], dtype=np.float64)
                ep, _, _ = model.predict_energies_batch(P_xs, P_xap)
                en, _, _ = model.predict_energies_batch(P_xs, P_xan)
                f_pair_ok = int(np.sum(ep < en))
                pair_correct += f_pair_ok
                pair_total += len(test_p)

            fold_rows.append(
                {
                    "fold": f_idx + 1,
                    "held_out_repos": test_repos,
                    "n_test_transitions": len(test_t),
                    "blind_hidden_auroc": compute_roc_auc(f_y, f_s),
                    "pair_rank_acc": round(f_pair_ok / max(1, len(test_p)), 4),
                }
            )

        summary = {
            "regime": name,
            "blind_hidden_failure_auroc": compute_roc_auc(all_y_fail, all_scores),
            "blind_public_mirage_auroc": compute_roc_auc(mirage_y_fail, mirage_scores),
            "n_public_passing_eval": len(mirage_y_fail),
            "n_public_mirages_eval": int(sum(mirage_y_fail)),
            "unseen_pair_ranking_acc": round(pair_correct / max(1, pair_total), 6),
            "pair_correct": pair_correct,
            "pair_total": pair_total,
            "mean_fold_batch_infer_ms": round(float(np.mean(infer_ms_samples)), 4),
            "folds": fold_rows,
        }
        return summary, scored_by_repo

    v4_summary, v4_scored = _eval_regime(
        "code_jepa_v4_sigreg",
        {
            "latent_dim": 32,
            "hidden_dim": 64,
            "lr": 3e-3,
            "lambda_sigreg": 0.6,
            "lambda_bce": 0.6,
            "lambda_rank": 1.0,
            "use_stop_grad": True,
            "critic_grad_to_encoder": False,
        },
    )
    no_sig_summary, _ = _eval_regime(
        "ablation_no_sigreg",
        {
            "latent_dim": 32,
            "hidden_dim": 64,
            "lr": 3e-3,
            "lambda_sigreg": 0.0,
            "lambda_bce": 0.6,
            "lambda_rank": 1.0,
            "use_stop_grad": True,
            "critic_grad_to_encoder": False,
        },
    )

    # Experiment C: Latent Pre-Pruning Pareto Frontier on out-of-sample V4 predictions
    pareto_rows: list[dict[str, Any]] = []
    for keep_frac in (0.25, 0.40, 0.50, 0.75, 1.0):
        repos_retained_hidden_pass = 0
        total_kept = 0
        total_all = 0
        best_true_energies: list[float] = []
        for rname, cands in v4_scored.items():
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
                "repos_retaining_hidden_pass": f"{repos_retained_hidden_pass}/{len(v4_scored)}",
                "hidden_pass_retention_pct": round(100.0 * repos_retained_hidden_pass / max(1, len(v4_scored)), 1),
                "mean_best_true_energy": round(float(np.mean(best_true_energies)), 6),
            }
        )

    exp_b = {
        "code_jepa_v4_sigreg": v4_summary,
        "ablation_no_sigreg": no_sig_summary,
        "random_baseline": {"blind_hidden_failure_auroc": 0.5, "blind_public_mirage_auroc": 0.5, "unseen_pair_ranking_acc": 0.5},
    }
    exp_c = {"pareto_frontier": pareto_rows}
    return exp_b, exp_c


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Code-JEPA V4 (Phase R3) Scientific Ablation Suite")
    parser.add_argument("--corpus-dir", default="e:/Desktop/software/jepa-agent/data/v4_corpus")
    parser.add_argument("--reuse-corpus", action="store_true")
    parser.add_argument("--max-mutants-per-repo", type=int, default=30)
    parser.add_argument("--weights-out", default="e:/Desktop/software/jepa-agent/data/code_jepa_v4_weights.npz")
    parser.add_argument("--report-out", default="e:/Desktop/software/jepa-agent/data/last_v4_ablations.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    corpus_dir = Path(args.corpus_dir)
    if args.reuse_corpus and (corpus_dir / "v4_corpus.jsonl").is_file():
        print(f"Loading cached V4 corpus from {corpus_dir} ...", flush=True)
        transitions, pairs = load_v4_corpus(corpus_dir)
    else:
        print(f"Building real-execution V4 corpus across 10 Frontier repos (mutants/repo={args.max_mutants_per_repo}) ...", flush=True)
        transitions, pairs = build_v4_corpus(output_dir=corpus_dir, max_mutants_per_repo=args.max_mutants_per_repo)

    c_stats = _summarize_corpus(transitions, pairs)
    print(
        f"Corpus ready: {c_stats['total_transitions']} transitions across {c_stats['num_repos']} repos "
        f"(hidden_pass={c_stats['hidden_passed']}, public_mirages={c_stats['public_mirages']}, "
        f"paired_forks={c_stats['paired_forks']}, hard_mirage_pairs={c_stats['hard_mirage_pairs']})",
        flush=True,
    )

    print("\n--- Experiment A: SIGReg Anti-Collapse Ablation ---", flush=True)
    exp_a = run_exp_a_sigreg(transitions, pairs)
    for rname, metrics in exp_a.items():
        print(
            f"  {rname:<18} | EffRank={metrics['final_eff_rank']:>6.2f}/{metrics['max_possible_rank']} | "
            f"MeanVar={metrics['mean_var']:.4f} | OffDiagRMS={metrics['offdiag_rms']:.4f} | PredMSE={metrics['pred_mse']:.5f}"
        )

    print("\n--- Experiment B: 5-Fold Leave-Repos-Out Cross-Validation (0% Repo Overlap) ---", flush=True)
    exp_b, exp_c = run_exp_b_and_c_cv(transitions, pairs, k_folds=5)
    for rkey in ("code_jepa_v4_sigreg", "ablation_no_sigreg"):
        r = exp_b[rkey]
        print(
            f"  {r['regime']:<21} | Blind Hidden-Fail AUROC={r['blind_hidden_failure_auroc']:.4f} | "
            f"Blind Public-Mirage AUROC={r['blind_public_mirage_auroc']:.4f} | "
            f"Unseen Pair Acc={r['unseen_pair_ranking_acc']:.4f} ({r['pair_correct']}/{r['pair_total']}) | "
            f"Infer={r['mean_fold_batch_infer_ms']:.2f}ms"
        )

    print("\n--- Experiment C: Latent Pre-Pruning Pareto Frontier (Held-Out Repos) ---", flush=True)
    for row in exp_c["pareto_frontier"]:
        print(
            f"  keep={row['keep_fraction']*100:>5.1f}% | Sandbox Saved={row['sandbox_compute_saved_pct']:>5.1f}% | "
            f"Repos Retaining Passing Fix={row['repos_retaining_hidden_pass']} ({row['hidden_pass_retention_pct']:>5.1f}%) | "
            f"MeanBestTrueEnergy={row['mean_best_true_energy']:.4f}"
        )

    # Fit full model & persist weights for mode="jepa_v4"
    full_model = CodeJEPAModel(
        CodeJEPAConfig(
            latent_dim=32,
            hidden_dim=64,
            lr=3e-3,
            lambda_sigreg=0.6,
            lambda_bce=0.6,
            lambda_rank=1.0,
            use_stop_grad=True,
            critic_grad_to_encoder=False,
            seed=42,
        )
    )
    full_model.fit(transitions, pairs, epochs=240, batch_size=32, fit_scalers=True)
    full_model.save(args.weights_out)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "corpus_summary": c_stats,
        "experiment_a_sigreg_anti_collapse": exp_a,
        "experiment_b_leave_repos_out_cv": exp_b,
        "experiment_c_latent_pre_pruning_pareto": exp_c,
        "weights_path": str(args.weights_out),
        "elapsed_sec": elapsed,
    }
    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full V4 weights to: {args.weights_out}")
    print(f"Saved JSON ablation report to: {out_path} (total time {elapsed}s)")


if __name__ == "__main__":
    main()
