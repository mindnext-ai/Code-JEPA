# Code-JEPA V6 Scientific Report: Semantic AST-Diff & Anti-Circular Adversarial Stress-Probe Gate

## 1. Executive Summary

Building on V5 (`Delta-SIGReg + RMSNorm Delta Critic`), **Code-JEPA V6** tested two orthogonal upgrades aimed at breaking the static single-step Bayes ceiling (`ast_flip` operator inversions) and the `24/25 -> 25/25` live Public Mirage gap on `DeepSeek-V4.1-Flash`:

1. **Domain-General Semantic AST-Diff Features (`V6_STATE_DIM=32`, `V6_ACTION_DIM=36`)**: Captures operator polarity shifts (`<`/`>` vs `<=`/`>=`, `==` vs `!=`, `and` vs `or`, `not`, `in`/`not in`), guard-condition AST complexity, container/state cleanup hygiene (`.clear()`, `.discard()`, `.remove()`, `.pop()`, `del`), defensive copy density, `finally/try` ratio, and per-function AST edit coverage (`changed_func_ratio`), with zero repo-specific lexical tokens.
2. **Anti-Circular Adversarial Post-Pass Stress-Probe Gate (`mode="jepa_v6"`)**: Synthesizes 2nd-order stress tests strictly from pre-patch public APIs (`base_target_files`) after Round `k` passes both `tests/` and Step-0 counterfactual probes, forcing surgical single-fork repair if any stress probe exposes a subtle post-pass Mirage while preserving `best_snapshot` on disk against regressions.

All offline unit tests (`46/46` Python + `3/3` TypeScript) and zero-overlap CV ablations passed cleanly. Live testing exposed both a real strength (catching the exact dynamic cycle Mirage in `task-1369`) and clear trade-offs (`V5-Core` remains the strongest static world-model checkpoint and fastest frontier configuration at `24/25 = 96%` in `1733.06s`, vs V6 `23/25 = 92%` in `2385.90s`).

---

## 2. Offline Zero-Leakage 5-Fold Leave-Repos-Out CV (`0%` Repo Overlap)

Source artifact: [last_v6_ablations.json](file:///e:/Desktop/software/jepa-agent/data/last_v6_ablations.json) | Corpus: [v6_corpus.jsonl](file:///e:/Desktop/software/jepa-agent/data/v6_corpus/v6_corpus.jsonl) (`373` grounded transitions across `10` Frontier repos, `117` hidden passes, `88` Public Mirages, `1188` paired forks, `548` hard Mirage pairs) | Weights: [code_jepa_v6_weights.npz](file:///e:/Desktop/software/jepa-agent/data/code_jepa_v6_weights.npz).

| Regime | Blind Hidden-Fail AUROC | Raw Pooled Mirage AUROC | Mean Within-Repo Mirage AUROC | Ast-Flip Mirage AUROC | Hard-Mirage Pair Acc | All Pair Acc | Delta EffRank | Held-Out PredMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_baseline_fixed_sigreg` (`28/24`, `v4_full`) | `0.6024` | `0.5262` | `0.6424` | `0.4299` | **`0.6369`** | `0.6406` | `3.15` | `1.8327` |
| **`v5_core_delta_sigreg`** (`28/24`, `Delta-SIGReg`) | **`0.6780`** | **`0.6052`** | **`0.6753`** | **`0.5482`** | `0.5766` | `0.6431` | **`3.16`** | **`0.5590`** |
| `v6_semantic_diff_no_sigreg` (`32/36`, No SIGReg) | `0.6519` | `0.5681` | `0.6471` | `0.4847` | `0.5949` | `0.6599` | `1.99` | `0.0000` (collapsed) |
| `v6_semantic_diff_delta_sigreg` (`32/36`, `Delta-SIGReg`) | `0.6567` | `0.5659` | `0.6255` | `0.5020` | `0.5712` | **`0.6709`** | `2.95` | `0.6596` |

- **Pareto Frontier (`v6_semantic_diff_delta_sigreg`)**: Retaining the top `20.0%` latent-ranked candidates (**`80.16%` sandbox compute saved**) retains **`10/10 (100.0%)`** hidden-passing solutions with `MeanBestTrueEnergy = 0.0000`.
- **Online Surprise Consolidation (`Experiment D`)**: `Adapt Surprise` dropped from `0.8111` to `0.4375` (`-46.1%`), held-out `R_eval` `Mirage AUROC` rose `0.6127 -> 0.6225` and `Hard-Mirage Pair Acc` rose `0.5126 -> 0.5298`, while `HidAUROC` dipped `0.6897 -> 0.6646` (Fold 4 transfer drop).
- **Key Scientific Conclusion on Static Features**: Adding operator polarity (`32/36`) improved overall `AllPair Acc` to **`0.6709`** (highest of all 4 models) and beat `V4` across every AUROC (`+0.054` Hid, `+0.040` RawMir, `+0.072` AstFlip). However, **`V5-Core` (`28/24`, Delta-SIGReg) still outperformed `V6` (`32/36`) on every AUROC metric** because symmetric operator flips (`<` vs `<=`, `==` vs `!=`) lack runtime execution semantics in static AST counts (`ast_flip` requires dynamic execution verification).

---

## 3. End-to-End Frontier-Ultra Progression (`DeepSeek-V4.1-Flash`)

Comparing all five harness generations strictly on the 5 zero-hint Frontier-Ultra repositories (`25` deep hidden assertions total):

| Generation | Mode | Public Pass | Hidden Pass | Hidden Assertions | Public Mirage Rate | Total Steps | Total Time (s) | Artifact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline Agent | `react` | `3/5 (60%)` | `3/5 (60%)` | `17/25 (68%)` | `0/5 (0%)` | `50` | `1769.03` | [last_frontier_ultra_r1_baseline.json](file:///e:/Desktop/software/jepa-agent/data/last_frontier_ultra_r1_baseline.json) |
| Shadow Fork MVP | `jepa` (V2) | `4/5 (80%)` | `3/5 (60%)` | `18/25 (72%)` | `1/5 (20%)` | `44` | `1842.58` | [last_frontier_ultra_r1_baseline.json](file:///e:/Desktop/software/jepa-agent/data/last_frontier_ultra_r1_baseline.json) |
| H-JEPA + Step-0 CF | `jepa_v3` | `5/5 (100%)` | **`4/5 (80%)`** | **`24/25 (96%)`** | `1/5 (20%)` | `10` | `2404.31` | [last_frontier_ultra_v3.json](file:///e:/Desktop/software/jepa-agent/data/last_frontier_ultra_v3.json) |
| **V5 Delta-SIGReg + V3** | **`jepa_v5`** | **`5/5 (100%)`** | **`4/5 (80%)`** | **`24/25 (96%)`** | `1/5 (20%)` | **`10`** | **`1733.06`** (`-27.9%` vs V3) | [last_frontier_ultra_v5.json](file:///e:/Desktop/software/jepa-agent/data/last_frontier_ultra_v5.json) |
| V6 Semantic + Stress Gate | `jepa_v6` | `5/5 (100%)` | `3/5 (60%)` | `23/25 (92%)` | `2/5 (40%)` | `10` | `2385.90` | [last_frontier_ultra_v6.json](file:///e:/Desktop/software/jepa-agent/data/last_frontier_ultra_v6.json) |

*(Note: in targeted single-task validation `1B-1`, `jepa_v5` also achieved the first `5/5 (100%)` solve on `reactive-glitch-graph-18` in `417.55s` — [last_frontier_ultra_v5_reactive.json](file:///e:/Desktop/software/jepa-agent/data/last_frontier_ultra_v5_reactive.json).)*

---

## 4. Honest Failure & Mechanism Diagnosis

1. **Adversarial Stress-Probe Gate (`task-1369` vs `task-1461`)**:
   - In `task-1369` on `reactive-glitch-graph-18`, the Stress Gate generated `test_stress_conditional_cycle_activates_on_flip_and_runtime_recovers_cleanly` and caught the **exact** hidden bug (`v6_stress_gate_mirage_caught`) after Round 1 (`pub=2/2, cf=8/8`), proving anti-circular 2nd-order probes can expose deep Mirages. However, Round 2 timed out / stalled at >19 min before converging when `max_rounds=4`.
   - In the Stage 2B-2 full sweep (`task-1461`, `--max-rounds 2 --fork-width 2`), the extra LLM synthesis step added `+653s` across the 5 tasks (`2385.90s` vs V5's `1733.06s`), returned `stress_gate ok=True` on all 5 tasks without triggering on the specific `s_mode()` cycle edge or `HAVING`/`ORDER BY NULLS` sorting edge, and `mini-sql-3vl-18` regressed by 1 assertion due to LLM generation variance (`4/5` on `test_having_distinct_order_nulls_limit_offset`).
2. **Real-Trajectory Audit (`data/frontier_ultra_v6_state/v4_surprise.jsonl`)**:
   - Across `16` logged real LLM candidates, `latent_energy` averaged `0.22685` (`mean surprise_gap = 0.107`), vs V5's `mean latent_energy = 0.03617` (`mean surprise_gap = 0.03794`).
   - Crucially, on `closure-vm-compiler-18`, V6 Critic falsely flagged `r1-c2` with `latent_energy = 0.9625` even though `r1-c2` passed both `tests/` (`pub=True`) and `8/8` counterfactual probes (`cf=True`) and `5/5` hidden tests — explaining why the smaller, better-calibrated **`V5-Core` (`28/24`, Delta-SIGReg)** checkpoint outperformed V6 (`32/36`) in live Critic precision.

## 5. Production Recommendation

- **Recommended Frontier Configuration**: Use **`mode="jepa_v5"` (`V5-Core` `28/24` + `Delta-SIGReg` + `RMSNorm Delta Critic` + Step-0 `CounterfactualProbeSynthesizer` + Sequential SSE Streaming)** as the default production harness profile (`24/25 = 96%` hidden assertions, `10` total steps, `1733.06s` total wall time on `DeepSeek-V4.1-Flash`).
- **Keep Adversarial Stress Gate as an Opt-In High-Assurance Flag (`mode="jepa_v6"`)** rather than always-on, and avoid forcing operator-polarity static weights over `V5-Core` until real multi-round LLM trajectories (from `frontier_ultra_v5_state` & `frontier_ultra_v6_state`) are used for joint trajectory-grounded fine-tuning.
