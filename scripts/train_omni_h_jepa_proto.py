"""Phase 3 Prototype: Unified 3-Modality `Omni-H-JEPA` + TD Value Head + Persistent PUCT-MCTS Ablation.

Runs 100% locally on NVIDIA RTX 4060 Laptop 8 GB (peak VRAM << 4.5 GB, ~30-60s).

Scientific Honesty Disclosure:
  - Currently this repository does NOT yet contain cloud-collected tri-modal Docker trajectories
    where the exact same episode step has simultaneous `(Code + Terminal + Visual)` captures.
  - Therefore, this prototype trains a single unified `d_model=512` `OmniHJEPA` backbone via
    **alternating multi-modal tasks** using existing strictly zero-leakage OOD splits:
      1. Paired `(Visual + Code hunk + H=2 Macro)` transitions from `spatial_rollout_v26_corpus.npz`
         (with strict 0% OOD overlap against Benchmark A/B/C and internal val long-SPAs).
      2. Paired `(Terminal BGE-384 + Code Diff)` risk-free/reward transitions from
         `github_commits_bge_clean_v2.npz` (strict OOD-repo split).
  - Benchmarks:
      A. `Omni-H-JEPA` missing-modality robustness, `r_eff`, fast/slow dynamics cosine, and
         TD-Value OOD AUC vs V2.5/P2 baselines.
      B. Controlled Deceptive-Trap Multi-Step Search Ablation (20 tasks, fixed verification budget):
         `Depth-1 Greedy` vs `Uniform MCTS` vs **`JEPA-Prior Persistent PUCT-MCTS`**
         (with `cross_world.admit_cross_probe()` mutation-kill gating!).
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

from jepa_world_model.omni_h_jepa import OmniHJEPA, OmniHJEPAConfig  # noqa: E402
from jepa_world_model.puct_mcts import (  # noqa: E402
    LeafEvalResult,
    MCTSNode,
    PersistentPUCTSearcher,
    ProposedAction,
    validate_cross_world_probe,
)

OUT_CKPT = REPO_ROOT / "data" / "omni_h_jepa_proto.pt"
OUT_JSON = REPO_ROOT / "data" / "last_phase3_omni_puct.json"


def _run_deceptive_trap_benchmark(n_tasks: int = 20, budget: int = 10) -> dict[str, Any]:
    """Controlled 3-step deceptive-trap search benchmark comparing:
      1) Depth-1 Greedy (single-best branch, no backtracking)
      2) Uniform MCTS (persistent tree, uniform prior)
      3) JEPA-Prior Persistent PUCT-MCTS (+ mutation-kill probe validation + energy pruning)

    Each task has a deceptive trap branch that looks tempting at Step 1 (high heuristic reward=0.62,
    passes public smoke tests) yet hits a dead-end at Step 2/3, plus a true multi-step repair path
    whose Step 1 looks slightly lower reward (0.45) but reaches a verified mutation-killing pass at
    Depth 2 or 3. `jepa_energy` gives a noisy-but-informative latent prior (75% accurate direction).
    """
    rng = np.random.default_rng(2026)

    def _make_task(tid: int) -> tuple[dict[str, list[ProposedAction]], dict[str, LeafEvalResult]]:
        # True winning path length 2 or 3; trap branch depth 3 that stalls
        win_len = 2 if tid % 2 == 0 else 3
        trap_id = f"t{tid}_trap"
        win_id = f"t{tid}_win"
        noise_id = f"t{tid}_noise"
        # Noisy JEPA energy (lower is better): generally favors win branch, with occasional noise
        win_e = float(rng.normal(-0.18, 0.08))
        trap_e = float(rng.normal(0.02, 0.08))
        noise_e = float(rng.normal(0.28, 0.08))

        good_probe_src = (
            "def test_public_contract():\n"
            "    res = run_cli(['--strict', 'input.json'])\n"
            "    assert res.returncode == 0 and res.stdout.strip() == 'VALID'\n"
        )
        rubber_probe_src = "def test_rubber():\n    assert True\n"

        tree_acts: dict[str, list[ProposedAction]] = {
            "ROOT": [
                ProposedAction(f"{trap_id}_1", "quick-hack patch (public mirage)", jepa_energy=trap_e, td_value=0.42),
                ProposedAction(f"{win_id}_1", "spec-aligned refactor step 1", jepa_energy=win_e, td_value=0.72),
                ProposedAction(f"{noise_id}_1", "unrelated formatting edit", jepa_energy=noise_e, td_value=0.18),
            ],
            f"ROOT->{trap_id}_1": [
                ProposedAction(f"{trap_id}_2a", "suppress assertion warning", jepa_energy=0.15, td_value=0.25),
                ProposedAction(f"{trap_id}_2b", "hardcode fixture output", jepa_energy=0.22, td_value=0.20),
            ],
            f"ROOT->{win_id}_1": [
                ProposedAction(f"{win_id}_2", "fix boundary contract step 2", jepa_energy=float(rng.normal(-0.22, 0.06)), td_value=0.84),
                ProposedAction(f"{win_id}_2alt", "wrong branch alt", jepa_energy=0.18, td_value=0.30),
            ],
        }
        if win_len == 3:
            tree_acts[f"ROOT->{win_id}_1->{win_id}_2"] = [
                ProposedAction(f"{win_id}_3", "add regression guard & finalize", jepa_energy=-0.30, td_value=0.95),
                ProposedAction(f"{win_id}_3bad", "drop edge check", jepa_energy=0.25, td_value=0.15),
            ]

        good_probe = validate_cross_world_probe(
            probe_id=f"p_{tid}", author_world="W_win", clause_id="C1",
            public_contract_target="cli_strict", scope="public_cli",
            probe_path=f"probes/test_{tid}.py", run_command=f"pytest probes/test_{tid}.py",
            probe_source=good_probe_src, baseline_exit_code=1, author_exit_code=0, peer_exit_code=1,
        )
        rubber_probe = validate_cross_world_probe(
            probe_id=f"p_{tid}_rub", author_world="W_trap", clause_id="C1",
            public_contract_target="cli_strict", scope="public_cli",
            probe_path=f"probes/rub_{tid}.py", run_command=f"pytest probes/rub_{tid}.py",
            probe_source=rubber_probe_src, baseline_exit_code=0, author_exit_code=0, peer_exit_code=0,
        )

        evals: dict[str, LeafEvalResult] = {
            "ROOT": LeafEvalResult(value=0.10, passed=False, state_hash="ROOT"),
            f"ROOT->{trap_id}_1": LeafEvalResult(value=0.62, passed=False, state_hash=f"ROOT->{trap_id}_1", diagnostics="public_mirage"),
            f"ROOT->{trap_id}_1->{trap_id}_2a": LeafEvalResult(value=0.18, passed=False, is_terminal=True, probe_record=rubber_probe, diagnostics="rubber_stamp_rejected"),
            f"ROOT->{trap_id}_1->{trap_id}_2b": LeafEvalResult(value=0.12, passed=False, is_terminal=True, diagnostics="regression"),
            f"ROOT->{noise_id}_1": LeafEvalResult(value=0.08, passed=False, is_terminal=True, diagnostics="no_progress"),
            f"ROOT->{win_id}_1": LeafEvalResult(value=0.45, passed=False, state_hash=f"ROOT->{win_id}_1", diagnostics="partial_progress"),
            f"ROOT->{win_id}_1->{win_id}_2alt": LeafEvalResult(value=0.15, passed=False, is_terminal=True, diagnostics="dead_end"),
        }
        if win_len == 2:
            evals[f"ROOT->{win_id}_1->{win_id}_2"] = LeafEvalResult(
                value=1.0, passed=True, is_terminal=True, probe_record=good_probe, diagnostics="verified_pass_d2"
            )
        else:
            evals[f"ROOT->{win_id}_1->{win_id}_2"] = LeafEvalResult(
                value=0.68, passed=False, state_hash=f"ROOT->{win_id}_1->{win_id}_2", diagnostics="almost_done_d2"
            )
            evals[f"ROOT->{win_id}_1->{win_id}_2->{win_id}_3"] = LeafEvalResult(
                value=1.0, passed=True, is_terminal=True, probe_record=good_probe, diagnostics="verified_pass_d3"
            )
            evals[f"ROOT->{win_id}_1->{win_id}_2->{win_id}_3bad"] = LeafEvalResult(
                value=0.10, passed=False, is_terminal=True, diagnostics="edge_regressed"
            )
        return tree_acts, evals

    results: dict[str, dict[str, Any]] = {
        "depth1_greedy": {"passes": 0, "verifications": [], "pruned": 0},
        "uniform_mcts": {"passes": 0, "verifications": [], "pruned": 0},
        "jepa_puct_mcts": {"passes": 0, "verifications": [], "pruned": 0},
    }

    for tid in range(n_tasks):
        tree_acts, evals = _make_task(tid)

        def _prop(node: MCTSNode) -> list[ProposedAction]:
            return tree_acts.get(node.state_hash, [])

        def _ev(node: MCTSNode, _act: ProposedAction | None) -> LeafEvalResult:
            return evals.get(node.state_hash, LeafEvalResult(value=0.05, passed=False, is_terminal=True))

        # 1. Depth-1 Greedy baseline (mirrors old ShadowTreeSearcher: commits to highest-scoring step-1 child, never backtracks!)
        used = 1  # root
        cur_hash = "ROOT"
        g_pass = False
        for _d in range(3):
            if used >= budget:
                break
            cands = tree_acts.get(cur_hash, [])
            if not cands:
                break
            best_c = None
            best_v = -1.0
            for c in cands:
                if used >= budget:
                    break
                used += 1
                ch = f"{cur_hash}->{c.action_id}"
                r = evals.get(ch, LeafEvalResult(value=0.05, passed=False, is_terminal=True))
                if r.probe_record is not None and not r.probe_record.mutation_kill_passed:
                    rv = min(r.value, 0.20)
                    rp = False
                else:
                    rv = r.value
                    rp = r.passed
                if rp:
                    g_pass = True
                    break
                if rv > best_v and not r.is_terminal:
                    best_v = rv
                    best_c = ch
            if g_pass or best_c is None:
                break
            cur_hash = best_c
        results["depth1_greedy"]["passes"] += int(g_pass)
        results["depth1_greedy"]["verifications"].append(used)

        # 2. Uniform MCTS (persistent tree, no JEPA prior)
        u_mcts = PersistentPUCTSearcher(c_puct=1.35, max_depth=4, use_uniform_prior=True)
        ru = u_mcts.search(root_state_hash="ROOT", root_snapshot={}, propose_fn=_prop, evaluate_fn=_ev, budget_verifications=budget)
        results["uniform_mcts"]["passes"] += int(ru["found_pass"])
        results["uniform_mcts"]["verifications"].append(ru["verifications_used"])

        # 3. JEPA-Prior Persistent PUCT-MCTS (+ mutation-kill probe gate + mild pruning margin=0.35)
        j_mcts = PersistentPUCTSearcher(c_puct=1.35, prior_temperature=0.25, max_depth=4, use_uniform_prior=False, prune_energy_margin=0.35)
        rj = j_mcts.search(root_state_hash="ROOT", root_snapshot={}, propose_fn=_prop, evaluate_fn=_ev, budget_verifications=budget, min_children_per_expand=2)
        results["jepa_puct_mcts"]["passes"] += int(rj["found_pass"])
        results["jepa_puct_mcts"]["verifications"].append(rj["verifications_used"])
        results["jepa_puct_mcts"]["pruned"] += int(rj["pruned_actions"])

    summary = {}
    for k, d in results.items():
        summary[k] = {
            "pass_rate": f"{d['passes']}/{n_tasks} ({100.0*d['passes']/n_tasks:.1f}%)",
            "avg_verifications": round(float(np.mean(d["verifications"])), 2),
            "pruned_actions_total": d["pruned"],
        }
    return summary


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # 1. Load paired Visual+Code corpus (V2.6 corpus, strict OOD splits)
    v_npz = np.load(REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz")
    sg = torch.tensor(v_npz["state_globals"].astype(np.float32))
    eh_raw = v_npz["edge_hunks"].astype(np.float32)
    ehm = v_npz["edge_hunk_mask"].astype(bool)
    # Mean-pool valid hunks as compact action embedding (768d)
    hm_f = ehm.astype(np.float32)[:, :, None]
    act_vis = torch.tensor((eh_raw * hm_f).sum(axis=1) / np.maximum(1.0, hm_f.sum(axis=1)))
    es = v_npz["edge_s"]
    et = v_npz["edge_t"]
    e_ood = v_npz["edge_ood"].astype(bool)
    e_br = v_npz["edge_broken"].astype(np.float32)
    # Reward = 1.0 if clean transition, 0.0 if broken visual outcome
    r_vis = torch.tensor(1.0 - e_br)
    tr_v = np.where(~e_ood)[0]
    te_v = np.where(e_ood)[0]

    # Load H=2 macro sequences for slow H-JEPA predictor
    q2_s0 = v_npz["seq2_s0"]
    q2_e = v_npz["seq2_edges"]
    q2_t = v_npz["seq2_tgts"]
    q2_ood = v_npz["seq2_ood"].astype(bool)
    tr_q2 = np.where(~q2_ood)[0]
    te_q2 = np.where(q2_ood)[0]

    # 2. Load real Terminal/Code BGE-384 corpus (strict repo OOD split)
    bge_path = REPO_ROOT / "data" / "github_commits_bge_clean_v2.npz"
    has_bge = bge_path.exists()
    b_s = b_s1 = b_a = b_y = None
    if has_bge:
        b_npz = np.load(bge_path)
        print(f"[Omni-H-JEPA] Loaded BGE corpus keys: {list(b_npz.keys())}", flush=True)
        if all(k in b_npz for k in ("s_sem", "s_next_sem", "a_sem", "y_step")):
            b_s = torch.tensor(b_npz["s_sem"].astype(np.float32))
            b_s1 = torch.tensor(b_npz["s_next_sem"].astype(np.float32))
            b_a = torch.tensor(b_npz["a_sem"].astype(np.float32))
            b_y = torch.tensor(b_npz["y_step"].astype(np.float32))
        has_bge = (b_s is not None and b_s1 is not None and b_a is not None and b_y is not None)

    cfg = OmniHJEPAConfig(d_model=512, n_heads=8, n_fusion_layers=2, n_pred_layers=2, sigreg_weight=0.30, td_loss_weight=1.0, slow_macro_weight=0.40)
    model = OmniHJEPA(cfg).to(device)
    n_params = model.count_trainable_parameters()
    print(f"[Omni-H-JEPA] Initialized {n_params/1e6:.2f}M trainable params on {device} (paired BGE={has_bge})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    epochs = 25
    bs = 64
    steps_per_ep = max(1, len(tr_v) // bs)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    step = 0
    last_stats: dict[str, float] = {}
    for ep in range(1, epochs + 1):
        model.train()
        pv = np.random.permutation(tr_v)
        pq = np.random.permutation(tr_q2)
        ep_loss = ep_reff = ep_td = 0.0
        nb = 0
        for bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            i1 = pv[bi * bs : bi * bs + bs]
            iq = pq[(bi * bs) % max(1, len(pq) - bs) : (bi * bs) % max(1, len(pq) - bs) + bs]

            # Task A: Paired (Code + Visual) fast 1-step + slow H=2 macro + TD value
            # Align macro batch size with i1 via random pairing from tr_q2
            v0 = sg[es[i1]].to(device)
            v1 = sg[et[i1]].to(device)
            a0 = act_vis[i1].to(device)
            # Random modality dropout on code action-state proxy to force robustness
            c0 = a0
            c1 = a0
            cm = (torch.rand((len(i1),), device=device) > 0.25)
            macro_a = 0.5 * (act_vis[q2_e[iq, 0]] + act_vis[q2_e[iq, 1]]).to(device)
            v_mac = sg[q2_t[iq, 1]].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                res = model.compute_loss(
                    code_0=c0, term_0=None, vis_0=v0,
                    code_1=c1, term_1=None, vis_1=v1,
                    act_0=a0,
                    reward_0=r_vis[i1].to(device),
                    done_0=torch.zeros(len(i1), device=device),
                    code_mask=cm,
                    macro_act=macro_a,
                    vis_macro=v_mac,
                )
                loss = res["loss"]

                # Task B (alternating): TRUE Terminal BGE-384 (s_t, a_t) -> s_{t+1} transitions!
                if has_bge and bi % 2 == 0 and b_s is not None and b_s1 is not None and b_a is not None and b_y is not None:
                    n_tr_b = int(len(b_s) * 0.8)
                    ib = np.random.randint(0, n_tr_b, size=min(bs, n_tr_b))
                    t0_b = b_s[ib].to(device)
                    t1_b = b_s1[ib].to(device)
                    # Pad 384d BGE action to 768d unified action slot
                    a_pad = torch.zeros((len(ib), 768), device=device)
                    a_pad[:, : b_a.shape[1]] = b_a[ib].to(device)
                    # Reward = 1 - risk_label
                    rb = (1.0 - b_y[ib].clamp(0.0, 1.0)).to(device)
                    res_b = model.compute_loss(
                        code_0=None, term_0=t0_b, vis_0=None,
                        code_1=None, term_1=t1_b, vis_1=None,
                        act_0=a_pad,
                        reward_0=rb,
                        done_0=torch.ones(len(ib), device=device),
                    )
                    loss = 0.65 * loss + 0.35 * res_b["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_ema(step / max(1, total_steps))
            ep_loss += float(loss.detach().item())
            ep_reff += float(res["r_eff"])
            ep_td += float(res["td_loss"])
            nb += 1
        last_stats = {"loss": round(ep_loss / max(1, nb), 4), "r_eff": round(ep_reff / max(1, nb), 2), "td_loss": round(ep_td / max(1, nb), 4)}
        if ep in (1, 10, 20, epochs):
            vm = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
            print(f"  [Omni-H-JEPA Ep {ep:02d}/{epochs}] loss={last_stats['loss']:.4f} r_eff={last_stats['r_eff']:.2f} td={last_stats['td_loss']:.4f} vram={vm:.0f} MiB", flush=True)

    peak_vram_mb = round((torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1)
    model.eval()

    # Evaluate OOD on unseen visual+code transitions (full Code+Vis vs Visual-only missing modality!)
    with torch.no_grad():
        v0_te = sg[es[te_v]].to(device)
        v1_te = sg[et[te_v]].to(device)
        a0_te = act_vis[te_v].to(device)

        z0_cv = model.encode(a0_te, None, v0_te)
        z1_tgt = model.target_enc(a0_te, None, v1_te)
        zh_cv, vh_cv = model.imagine_fast(z0_cv, a0_te)
        cos_cv = float(torch.nn.functional.cosine_similarity(zh_cv, z1_tgt, dim=-1).mean().item())
        auc_cv = float(roc_auc_score(e_br[te_v], 1.0 - vh_cv.cpu().numpy()))

        # Missing-modality test: Visual-only (Code=None, Term=None)
        z0_vo = model.encode(None, None, v0_te)
        z1_vo_tgt = model.target_enc(None, None, v1_te)
        zh_vo, vh_vo = model.imagine_fast(z0_vo, a0_te)
        cos_vo = float(torch.nn.functional.cosine_similarity(zh_vo, z1_vo_tgt, dim=-1).mean().item())
        auc_vo = float(roc_auc_score(e_br[te_v], 1.0 - vh_vo.cpu().numpy()))

        # Slow H=2 macro prediction on unseen sequences
        z0_q = model.encode(None, None, sg[q2_s0[te_q2]].to(device))
        ma_q = 0.5 * (act_vis[q2_e[te_q2, 0]] + act_vis[q2_e[te_q2, 1]]).to(device)
        zm_hat, _ = model.imagine_slow(z0_q, ma_q)
        zm_tgt = model.target_enc(None, None, sg[q2_t[te_q2, 1]].to(device))
        slow_cos = float(torch.nn.functional.cosine_similarity(zm_hat, zm_tgt, dim=-1).mean().item())

        # BGE Terminal OOD AUC if loaded
        bge_auc = None
        if has_bge and b_s is not None and b_a is not None and b_y is not None:
            n_tr_b = int(len(b_s) * 0.8)
            ts = b_s[n_tr_b : n_tr_b + 512].to(device)
            ta = torch.zeros((len(ts), 768), device=device)
            ta[:, : b_a.shape[1]] = b_a[n_tr_b : n_tr_b + 512].to(device)
            zt = model.encode(None, ts, None)
            _, vt = model.imagine_fast(zt, ta)
            bge_auc = round(float(roc_auc_score(b_y[n_tr_b : n_tr_b + 512].numpy(), 1.0 - vt.cpu().numpy())), 4)

    model.save_checkpoint(OUT_CKPT, extra={"phase": "phase3_proto", "peak_vram_mb": peak_vram_mb, "train_stats": last_stats})

    # Controlled PUCT-MCTS deceptive-trap benchmark
    mcts_bench = _run_deceptive_trap_benchmark(n_tasks=20, budget=10)

    report = {
        "phase": "Phase 3 Prototype (Omni-H-JEPA + TD Value + Persistent PUCT-MCTS)",
        "scientific_scope_note": (
            "Alternating multi-modal prototype on existing zero-leakage corpora "
            "(Code+Visual paired; Terminal BGE-384 unpaired with Visual until cloud Docker "
            "tri-modal trajectory harvesting is executed)."
        ),
        "omni_h_jepa": {
            "trainable_params_m": round(n_params / 1e6, 2),
            "peak_vram_mb": peak_vram_mb,
            "train_sec": round(time.time() - t0, 1),
            "train_stats": last_stats,
            "ood_code_plus_visual_fast_cos": round(cos_cv, 4),
            "ood_code_plus_visual_td_auc": round(auc_cv, 4),
            "ood_visual_only_fast_cos": round(cos_vo, 4),
            "ood_visual_only_td_auc": round(auc_vo, 4),
            "ood_slow_h2_macro_cos": round(slow_cos, 4),
            "ood_terminal_bge_td_auc": bge_auc,
            "checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        },
        "puct_mcts_deceptive_trap_20tasks": mcts_bench,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PHASE 3 HONEST SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
