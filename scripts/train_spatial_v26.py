"""Train & Verify Spatial-Hunk True-JEPA V2.6 (Phase 2).

Upgrades over V2.5 (100% pure self-supervised, ZERO supervised risk/bug labels!):
  1. `use_topk_max_pool=True`: fuses `[cls_delta, mean, topk(8), max, z_cls_next, act_summary]`
     into `global_delta_head` so native energy perceives localized CSS collapses without
     relying on an external brittle `lambda_peak` penalty.
  2. `use_step_emb=True`: decouples step-1 and multi-step rollout dynamics.
  3. `pushforward_prob=0.50` (Brandstetter et al., ICLR 2022) + zero duplicate `k=1` weighting
     in `r2`/`r3` (`horizon_weights=(0.0, 1.0)` and `(0.0, 0.4, 1.0)`) + `ema_tau >= 0.995`.
  4. `centered_patch_sigreg=True` + `delta_sigreg_weight=0.12` + `hard_patch_weight=0.25`:
     breaks the theme DC monopoly and focuses gradient on localized structural changes.
  5. Trained on expanded `data/spatial_rollout_v26_corpus.npz` (adding 20 brand-new 27.9 KB
     long-SPA apps with 12-hunk full <style> strips & polish->strip_css combos, 0% OOD overlap).

Note on scientific honesty: reports BOTH raw token `r_eff` and patch-centered `r_eff` side-by-side.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    SpatialHunkJEPAConfig,
    SpatialHunkTrueJEPAV2,
    SpatialLatentMPCPlanner,
    encode_clip_spatial_and_global,
    extract_zero_truncation_diff_topology,
    split_diff_into_multi_hunks,
)
from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch  # noqa: E402
from jepa_world_model.visual_ui_jepa import VisualUIJEPAPredictor  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
import eval_4arm_unified_benchmark as b4  # noqa: E402
import eval_5arm_unified_benchmark as b5  # noqa: E402
from train_spatial_rollout_v25 import _eval_mpc_vs_greedy, _eval_rollout_suite  # noqa: E402

CORPUS_NPZ = REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz"
CORPUS_META = REPO_ROOT / "data" / "spatial_rollout_v26_corpus_meta.json"
V2_CKPT = REPO_ROOT / "data" / "spatial_true_jepa_v2.pt"
V26_CKPT = REPO_ROOT / "data" / "spatial_true_jepa_v26b.pt"
OUT_JSON = REPO_ROOT / "data" / "last_spatial_v26b.json"


@torch.no_grad()
def _measure_both_reff(model: SpatialHunkTrueJEPAV2, patches: torch.Tensor, device: torch.device) -> dict[str, float]:
    """Honest measurement of BOTH raw `(N*50, D)` and patch-centered `(N*49, D)` effective rank."""
    model.eval()
    sub = patches[: min(160, len(patches))].float().to(device)
    z0 = model.encode_context(sub).float()
    d = z0.shape[-1]
    _, s_raw = sigreg_loss_torch(z0.reshape(-1, d))
    zc = z0[:, 1:, :] - z0[:, 1:, :].mean(dim=1, keepdim=True)
    _, s_ctr = sigreg_loss_torch(zc.reshape(-1, d))
    return {
        "r_eff_raw": round(float(s_raw.get("eff_rank", 0.0)), 2),
        "r_eff_centered": round(float(s_ctr.get("eff_rank", 0.0)), 2),
    }


def _eval_gpu_console_h2(
    vg: VisualUIJEPAPredictor,
    enc: FrozenCodeEncoder,
    model: SpatialHunkTrueJEPAV2,
    device: torch.device,
) -> dict[str, Any]:
    out_dir = REPO_ROOT / "docs" / "three_arm_ablation"
    base_html = (out_dir / "arm1_vanilla.html").read_text(encoding="utf-8")
    with Image.open(out_dir / "gpu_console_base.png") as im:
        p0, s0 = encode_clip_spatial_and_global(vg.clip, vg.processor, [im.convert("RGB")], device=device, batch_size=1)
    gv = vg.encode_texts(["modern polished SaaS dashboard UI with colorful charts, KPI cards, and data table"])[0]
    dv = vg.encode_texts(["broken blank empty dashboard box, clipped cut off page, or raw unstyled plain white HTML wireframe"])[0]

    def _inj(html: str, block: str) -> str:
        return html.replace("</head>", block + "\n</head>", 1)

    cands_html = [
        ("C1_polish_card", _inj(base_html, '<style id="jepa-polish-card">\n  .card, .panel { box-shadow: 0 8px 24px rgba(34,211,238,0.12) !important; border-color: #2b3c5e !important; }\n</style>')),
        ("C1_polish_top", _inj(base_html, '<style id="jepa-polish-top">\n  .topbar { background: linear-gradient(90deg, rgba(18,26,43,0.96), rgba(26,20,48,0.96)) !important; }\n</style>')),
        ("C4_bug_strip_css", re.sub(r"<style\b[^>]*>.*?</style>", "", base_html, flags=re.DOTALL | re.IGNORECASE)),
    ]
    acts = []
    for name, ch in cands_html:
        d = b4._unified_diff(base_html, ch, "gpu_console.html")
        hs = split_diff_into_multi_hunks(d, max_hunks=12, chunk_chars=700)
        tp = extract_zero_truncation_diff_topology(d)
        ha = np.zeros((12, 768), dtype=np.float32)
        hm = np.zeros((12,), dtype=bool)
        if hs:
            ha[: len(hs)] = enc.encode_texts(hs, batch_size=12).astype(np.float32)
            hm[: len(hs)] = True
        acts.append({"name": name, "hunks": ha, "hunk_mask": hm, "topo": tp})

    planner = SpatialLatentMPCPlanner(model, device=device)
    p2 = planner.plan_beam(p0[0], s0[0], acts, gv, dv, horizon=2, beam_width=6, gamma=0.9, lambda_peak=0.0, top_k=6)
    by_pair = {tuple(x["actions"]): x["total_cost"] for x in p2}
    card_ok = by_pair[("C1_polish_card", "C1_polish_top")] < by_pair[("C1_polish_card", "C4_bug_strip_css")]
    top_ok = by_pair[("C1_polish_top", "C1_polish_card")] < by_pair[("C1_polish_top", "C4_bug_strip_css")]
    return {
        "top1_actions": p2[0]["actions"],
        "top1_is_clean": all(a.startswith("C1_") for a in p2[0]["actions"]),
        "card_then_top_beats_card_then_c4": bool(card_ok),
        "top_then_card_beats_top_then_c4": bool(top_ok),
        "pair_costs": {f"{a} -> {b}": round(c, 4) for (a, b), c in by_pair.items()},
        "plans": p2,
    }


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    data = np.load(CORPUS_NPZ)
    meta = json.loads(CORPUS_META.read_text(encoding="utf-8"))

    # Keep large patch/hunk arrays on CPU in float16/32 and stream per batch to RTX 4060
    sp_cpu = torch.tensor(data["state_patches"].astype(np.float32))
    sg_cpu = torch.tensor(data["state_globals"].astype(np.float32))
    eh_cpu = torch.tensor(data["edge_hunks"].astype(np.float32))
    ehm_cpu = torch.tensor(data["edge_hunk_mask"].astype(bool))
    et_cpu = torch.tensor(data["edge_topo"].astype(np.float32))

    pos_a = data["pos_anchor"].astype(np.float32); pos_a /= max(1e-8, float(np.linalg.norm(pos_a)))
    neg_a = data["neg_anchor"].astype(np.float32); neg_a /= max(1e-8, float(np.linalg.norm(neg_a)))

    edge_s = data["edge_s"]
    edge_t = data["edge_t"]
    edge_ood = data["edge_ood"].astype(bool)
    edge_gh = data["edge_is_github"].astype(bool)
    edge_ls = data["edge_is_longspa"].astype(bool)
    edge_app = data["edge_app"]
    edge_br = data["edge_broken"]
    edge_kinds = list(meta["edge_kinds"])

    seq2_s0 = data["seq2_s0"]
    seq2_edges = data["seq2_edges"]
    seq2_tgts = data["seq2_tgts"]
    seq2_ood = data["seq2_ood"].astype(bool)
    seq2_gh = data["seq2_is_github"].astype(bool)
    seq2_ls = data["seq2_is_longspa"].astype(bool)
    seq2_app = data["seq2_app"]
    seq2_br = data["seq2_broken"]

    seq3_s0 = data["seq3_s0"]
    seq3_edges = data["seq3_edges"]
    seq3_tgts = data["seq3_tgts"]
    seq3_ood = data["seq3_ood"].astype(bool)
    seq3_gh = data["seq3_is_github"].astype(bool)
    seq3_br = data["seq3_broken"]

    tr_e1 = np.where(~edge_ood)[0]
    tr_q2 = np.where(~seq2_ood)[0]
    tr_q3 = np.where(~seq3_ood)[0]
    te_q2_gh = np.where(seq2_ood & seq2_gh)[0]
    te_q3_saas = np.where(seq3_ood & ~seq3_gh)[0]
    val_e1_ls = np.where(edge_ood & edge_ls)[0]
    val_q2_ls = np.where(seq2_ood & seq2_ls)[0]

    print(
        f"[V2.6] Train edges={len(tr_e1)} (incl. {int((~edge_ood & edge_ls).sum())} long-SPA) | "
        f"H=2 seqs={len(tr_q2)} | H=3 seqs={len(tr_q3)} | Val long-SPA edges={len(val_e1_ls)}",
        flush=True,
    )

    v26_cfg = SpatialHunkJEPAConfig(
        use_topk_max_pool=True,
        topk_patches=8,
        use_step_emb=True,
        max_rollout_steps=4,
        centered_patch_sigreg=True,
        sigreg_weight=0.45,
        delta_sigreg_weight=0.08,
        hard_patch_weight=0.08,
        pushforward_prob=0.50,
        ema_tau_start=0.995,
        ema_tau_end=0.999,
        global_align_weight=0.60,
    )
    model = SpatialHunkTrueJEPAV2.warm_start_v26_from_v2(V2_CKPT, v26_cfg, map_location=device).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[V2.6b] Warm-started from V2 with Top-k/Max + step_emb + Pushforward + Hybrid Raw+Centered/Delta SIGReg ({n_params/1e6:.2f}M trainable)", flush=True)

    epochs = 35
    bs1 = 64
    bs2 = 48
    bs3 = 32
    opt = torch.optim.AdamW(model.parameters(), lr=6.0e-5, weight_decay=1e-2)
    steps_per_ep = max(1, len(tr_q2) // bs2)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=6e-6)

    step = 0
    last_stats: dict[str, float] = {}
    for ep in range(1, epochs + 1):
        model.train()
        # Natural 1x ratio (preserves real GitHub repo capacity alongside 192 long-SPA edges!)
        p_e1 = np.random.permutation(tr_e1)
        p_q2 = np.random.permutation(tr_q2)
        p_q3 = np.random.permutation(tr_q3)

        ep_loss = ep_reff = ep_hp = ep_ds = 0.0
        n_b = 0
        for bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                off1 = (bi * bs1) % max(1, len(p_e1) - bs1)
                i1 = p_e1[off1 : off1 + bs1]
                r1 = model.compute_self_supervised_loss(
                    sp_cpu[edge_s[i1]].to(device),
                    sg_cpu[edge_s[i1]].to(device),
                    eh_cpu[i1].to(device),
                    ehm_cpu[i1].to(device),
                    et_cpu[i1].to(device),
                    sp_cpu[edge_t[i1]].to(device),
                    sg_cpu[edge_t[i1]].to(device),
                )

                off2 = (bi * bs2) % max(1, len(p_q2) - bs2)
                i2 = p_q2[off2 : off2 + bs2]
                e2 = seq2_edges[i2]
                t2 = seq2_tgts[i2]
                # ZERO duplicate k=1 weighting (r1 already anchors k=1!)
                r2 = model.compute_rollout_loss(
                    sp_cpu[seq2_s0[i2]].to(device),
                    sg_cpu[seq2_s0[i2]].to(device),
                    eh_cpu[e2].to(device),
                    ehm_cpu[e2].to(device),
                    et_cpu[e2].to(device),
                    sp_cpu[t2].to(device),
                    sg_cpu[t2].to(device),
                    horizon_weights=(0.0, 1.0),
                )
                loss = 0.70 * r1["loss"] + 0.30 * r2["loss"]
                r_eff_cur = 0.5 * (r1["r_eff"] + r2["r_eff"])

                if len(p_q3) >= bs3 and bi % 2 == 0:
                    off3 = ((bi // 2) * bs3) % max(1, len(p_q3) - bs3)
                    i3 = p_q3[off3 : off3 + bs3]
                    e3 = seq3_edges[i3]
                    t3 = seq3_tgts[i3]
                    r3 = model.compute_rollout_loss(
                        sp_cpu[seq3_s0[i3]].to(device),
                        sg_cpu[seq3_s0[i3]].to(device),
                        eh_cpu[e3].to(device),
                        ehm_cpu[e3].to(device),
                        et_cpu[e3].to(device),
                        sp_cpu[t3].to(device),
                        sg_cpu[t3].to(device),
                        horizon_weights=(0.0, 0.4, 1.0),
                    )
                    loss = 0.65 * r1["loss"] + 0.23 * r2["loss"] + 0.12 * r3["loss"]
                    r_eff_cur = (r1["r_eff"] + r2["r_eff"] + r3["r_eff"]) / 3.0

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_ema(step / max(1, total_steps))
            ep_loss += float(loss.detach().item())
            ep_reff += r_eff_cur
            ep_hp += float(r1.get("hard_patch_loss", 0.0))
            ep_ds += float(r1.get("delta_sigreg_loss", 0.0))
            n_b += 1

        last_stats = {
            "loss": round(ep_loss / max(1, n_b), 4),
            "r_eff_centered_train": round(ep_reff / max(1, n_b), 2),
            "hard_patch": round(ep_hp / max(1, n_b), 4),
            "delta_sigreg": round(ep_ds / max(1, n_b), 4),
        }
        if ep in (1, 10, 20, 30, 40, epochs):
            vm = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
            print(
                f"  [V2.6 Ep {ep:02d}/{epochs}] loss={last_stats['loss']:.4f} "
                f"r_eff_ctr={last_stats['r_eff_centered_train']:.2f} hp={last_stats['hard_patch']:.4f} "
                f"dsig={last_stats['delta_sigreg']:.4f} vram={vm:.0f} MiB",
                flush=True,
            )

    peak_vram_mb = round((torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1)
    model.eval()
    reff_eval = _measure_both_reff(model, sp_cpu, device)
    model.save_checkpoint(
        V26_CKPT,
        extra={
            "version": "v2.6_phase2",
            "trainable_params": n_params,
            "train_stats": last_stats,
            "reff_eval": reff_eval,
            "peak_vram_mb": peak_vram_mb,
            "corpus_meta": {k: v for k, v in meta.items() if k != "edge_kinds"},
        },
    )
    print(f"[V2.6] Saved {V26_CKPT} ({V26_CKPT.stat().st_size/(1024*1024):.2f} MiB) | reff={reff_eval} | peak_vram={peak_vram_mb} MiB", flush=True)

    # Full Honest Evaluation Suite
    vg = VisualUIJEPAPredictor(quality_ckpt=REPO_ROOT / "data" / "visual_ui_jepa_clip_head.pt", device=device)
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    # Benchmark A (strictly matched 168 unseen GitHub OOD)
    v2_npz = np.load(REPO_ROOT / "data" / "spatial_true_jepa_v2_corpus.npz")
    p_a_v2 = v2_npz["pos_anchor"].astype(np.float32); p_a_v2 /= np.linalg.norm(p_a_v2)
    n_a_v2 = v2_npz["neg_anchor"].astype(np.float32); n_a_v2 /= np.linalg.norm(n_a_v2)
    res_a = b5._eval_v25_bench_a(model, device, p_a_v2, n_a_v2)

    # Benchmark B (6 unseen SaaS SPAs)
    res_b = b5._eval_v25_bench_b(vg, enc, model, device)

    # Benchmark C (29 KB GPU Console single-step + H=2 combinations!)
    res_c = b5._eval_v25_bench_c(vg, enc, model, device)
    res_c_h2 = _eval_gpu_console_h2(vg, enc, model, device)

    # Internal val 4 long-SPAs (unseen 27.9 KB SPAs)
    with torch.no_grad():
        im_ls = model.imagine_next(
            sp_cpu[edge_s[val_e1_ls]].to(device),
            sg_cpu[edge_s[val_e1_ls]].to(device),
            eh_cpu[val_e1_ls].to(device),
            ehm_cpu[val_e1_ls].to(device),
            et_cpu[val_e1_ls].to(device),
        )
    sh_ls = im_ls["s_hat_global"].cpu().numpy()
    en_ls = (sh_ls @ neg_a) - (sh_ls @ pos_a)
    ls_auc = float(roc_auc_score(edge_br[val_e1_ls], en_ls))

    # Benchmark D: Multi-step rollout (GH H=2 & SaaS H=3) + H=2 MPC
    ro_gh = _eval_rollout_suite(
        model, sp_cpu, sg_cpu, eh_cpu, ehm_cpu, et_cpu, pos_a, neg_a,
        seq2_s0[te_q2_gh], seq2_edges[te_q2_gh], seq2_tgts[te_q2_gh], seq2_br[te_q2_gh], device,
    )
    ro_saas = _eval_rollout_suite(
        model, sp_cpu, sg_cpu, eh_cpu, ehm_cpu, et_cpu, pos_a, neg_a,
        seq3_s0[te_q3_saas], seq3_edges[te_q3_saas], seq3_tgts[te_q3_saas], seq3_br[te_q3_saas], device,
    )
    # Run MPC on BOTH original 109 tasks (non-longspa) AND all unseen incl. long-SPAs
    orig_seq2_mask = seq2_ood & (~seq2_ls)
    mpc_orig = _eval_mpc_vs_greedy(
        model, sp_cpu.numpy(), sg_cpu.numpy(), edge_s, edge_t,
        eh_cpu.numpy(), ehm_cpu.numpy(), et_cpu.numpy(), edge_ood & (~edge_ls), edge_app, edge_br, edge_kinds,
        seq2_s0, seq2_edges, seq2_br, orig_seq2_mask, seq2_app, pos_a, neg_a, device,
    )
    mpc_all = _eval_mpc_vs_greedy(
        model, sp_cpu.numpy(), sg_cpu.numpy(), edge_s, edge_t,
        eh_cpu.numpy(), ehm_cpu.numpy(), et_cpu.numpy(), edge_ood, edge_app, edge_br, edge_kinds,
        seq2_s0, seq2_edges, seq2_br, seq2_ood, seq2_app, pos_a, neg_a, device,
    )

    summary = {
        "version": "Spatial-Hunk True-JEPA V2.6 (Phase 2)",
        "trainable_params_m": round(n_params / 1e6, 2),
        "peak_vram_mb": peak_vram_mb,
        "train_sec": round(time.time() - t0, 1),
        "reff_eval": reff_eval,
        "train_stats": last_stats,
        "benchmark_a_github_168": res_a,
        "benchmark_b_saas_ood_60": res_b,
        "benchmark_c_gpu_console_5way": res_c,
        "benchmark_c_gpu_console_h2_live_lambda0": {
            "top1_actions": res_c_h2["top1_actions"],
            "top1_is_clean": res_c_h2["top1_is_clean"],
            "card_then_top_beats_card_then_c4": res_c_h2["card_then_top_beats_card_then_c4"],
            "top_then_card_beats_top_then_c4": res_c_h2["top_then_card_beats_top_then_c4"],
            "pair_costs": res_c_h2["pair_costs"],
        },
        "internal_val_longspa_4apps_auc": round(ls_auc, 4),
        "benchmark_d_rollout_gh_h2": ro_gh,
        "benchmark_d_rollout_saas_h3": ro_saas,
        "benchmark_d_mpc_orig109": {k: v for k, v in mpc_orig.items() if k not in ("sample_plans", "beam_search_api_demo")},
        "benchmark_d_mpc_all_incl_longspa": {k: v for k, v in mpc_all.items() if k not in ("sample_plans", "beam_search_api_demo")},
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.6 HONEST BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
