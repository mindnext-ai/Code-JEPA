"""V3.0-M2 Unified 4-Modal World Model Training & Zero-Leakage Ablation (`OmniWorldJEPAV3`).

Trains a SINGLE `OmniWorldJEPAV3` (~14.93M params, RTX 4060 8 GB) jointly across all 4 real
streams with ZERO test-set leakage:
  1. Synchronized 4-Modal Full-Stack (`data/v30_quad_modal_corpus.jsonl`):
       10 Train apps (130 H1 + 30 H2) / 6 strictly unseen OOD apps (78 H1 + 18 H2),
       with aligned 6-Hunk UniXcoder, 20-dim Edge CDP DOM, 50x768 CLIP ViT-B/32 spatial
       patches, and 384-dim BGE terminal telemetry (`dom` event head + H=2 pushforward + TD-MPC2).
  2. Real Spatial Visual+Multi-Hunk (`data/spatial_rollout_v26_corpus.npz`):
       1,097 Train / 363 OOD edges with true 50x768 CLIP patches + 12-Hunk UniXcoder (`visual` head).
  3. Real 37k GitHub/Infra Code (`data/omni_v4_unixcoder_cache.npz`):
       29,380 Train / 7,761 strictly unseen 4-repo OOD (`werkzeug/serde/gin/zod`) (`code` head).
  4. Real Terminal BGE (`data/github_commits_bge_clean_v2.npz`):
       21,916 Train / 5,479 OOD terminal transitions (`terminal` head).

Evaluates every preregistered V3.0 gate (`F1` non-negative transfer, `F2` cross-modal gain & H=2
rollout, `F3` effective rank & calibration ECE, `F4` peak VRAM < 8 GB) and saves:
  - `data/v30_quad_modal_cache.npz` (reusable frozen-encoder cache)
  - `data/code_jepa_v30_omni.pt`
  - `docs/v30/v30_ablation_report.json`
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import CLIPModel, CLIPProcessor

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    encode_clip_spatial_and_global,
    split_diff_into_multi_hunks,
)
from jepa_world_model.v27_world_model import LatentKNNOODDetector  # noqa: E402
from jepa_world_model.v30_omni_world_model import (  # noqa: E402
    OmniWorldJEPAV3,
    OmniWorldV3Config,
    hybrid_sigreg_loss_torch,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3c import _eval_code_pair_acc, _load_or_build_omni_struct_features  # noqa: E402

CORPUS_JSONL = REPO_ROOT / "data" / "v30_quad_modal_corpus.jsonl"
QUAD_CACHE_NPZ = REPO_ROOT / "data" / "v30_quad_modal_cache.npz"
CLIP_LOCAL_DIR = REPO_ROOT / "data" / "clip_vit_b32"
V26_NPZ = REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz"
OMNI_EMB_NPZ = REPO_ROOT / "data" / "omni_v4_unixcoder_cache.npz"
BGE_NPZ = REPO_ROOT / "data" / "github_commits_bge_clean_v2.npz"

OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v30_omni.pt"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30_ablation_report.json"

MAX_HUNKS_QUAD = 6


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(probs[mask].mean()) - float(labels[mask].mean()))
    return round(float(ece), 4)


def _encode_multi_hunks(enc: FrozenCodeEncoder, diffs: list[str], max_hunks: int = MAX_HUNKS_QUAD) -> tuple[np.ndarray, np.ndarray]:
    flat_texts: list[str] = []
    spans: list[tuple[int, int]] = []
    for d in diffs:
        hs = split_diff_into_multi_hunks(d, max_hunks=max_hunks)
        if not hs:
            hs = [(d or "empty")[:1200]]
        start = len(flat_texts)
        flat_texts.extend(hs[:max_hunks])
        spans.append((start, len(flat_texts)))

    flat_embs = enc.encode_texts(flat_texts, batch_size=32).astype(np.float16)
    N = len(diffs)
    out = np.zeros((N, max_hunks, 768), dtype=np.float16)
    mask = np.zeros((N, max_hunks), dtype=bool)
    for i, (s, e) in enumerate(spans):
        k = min(max_hunks, e - s)
        out[i, :k] = flat_embs[s : s + k]
        mask[i, :k] = True
    return out, mask


def _load_or_build_quad_cache(device: torch.device) -> dict[str, np.ndarray]:
    if QUAD_CACHE_NPZ.exists():
        d = np.load(QUAD_CACHE_NPZ, allow_pickle=False)
        return {k: d[k] for k in d.files}

    rows = [json.loads(ln) for ln in CORPUS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h1_rows = [r for r in rows if r["horizon"] == 1]
    h2_rows = [r for r in rows if r["horizon"] == 2]
    print(f"[V3.0 Cache] Encoding {len(h1_rows)} H1 + {len(h2_rows)} H2 quad-modal transitions ...", flush=True)

    # 1. Unique PNG -> CLIP ViT-B/32 50x768 spatial patches (local data/clip_vit_b32, 0 internet!)
    uniq_pngs = sorted({
        r[k] for r in rows for k in ("png_0", "png_mid", "png_1") if r.get(k)
    })
    png_to_idx = {p: i for i, p in enumerate(uniq_pngs)}
    print(f"  Encoding {len(uniq_pngs)} unique Edge CDP screenshots with local CLIP ViT-B/32 ...", flush=True)
    clip_model = CLIPModel.from_pretrained(str(CLIP_LOCAL_DIR), local_files_only=True).to(device)
    if device.type == "cuda":
        clip_model = clip_model.to(torch.float16)
    clip_model.eval()
    clip_proc = CLIPProcessor.from_pretrained(str(CLIP_LOCAL_DIR), local_files_only=True)
    imgs = [Image.open(REPO_ROOT / p).convert("RGB") for p in uniq_pngs]
    with torch.no_grad():
        png_patches, png_globals = encode_clip_spatial_and_global(clip_model, clip_proc, imgs, device, batch_size=32)
    png_patches = png_patches.astype(np.float16)
    png_globals = png_globals.astype(np.float32)
    del clip_model, clip_proc, imgs
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Multi-hunk UniXcoder for H1 diffs + H2 (diff_0, diff_1)
    print("  Encoding multi-hunk code diffs with frozen UniXcoder ...", flush=True)
    code_enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    h1_code, h1_cmask = _encode_multi_hunks(code_enc, [r["diff"] for r in h1_rows])
    h2_code0, h2_cmask0 = _encode_multi_hunks(code_enc, [r["diff_0"] for r in h2_rows])
    h2_code1, h2_cmask1 = _encode_multi_hunks(code_enc, [r["diff"] for r in h2_rows])
    del code_enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. BGE-small-384 for terminal telemetry (term_0, term_mid, term_1)
    print("  Encoding terminal execution logs with frozen BGE-small-384 ...", flush=True)
    term_enc = FrozenCodeEncoder("BAAI/bge-small-en-v1.5", device=device, max_length=256)
    h1_t0 = term_enc.encode_texts([r["term_0"] for r in h1_rows], batch_size=64).astype(np.float16)
    h1_t1 = term_enc.encode_texts([r["term_1"] for r in h1_rows], batch_size=64).astype(np.float16)
    h2_t0 = term_enc.encode_texts([r["term_0"] for r in h2_rows], batch_size=64).astype(np.float16)
    h2_tmid = term_enc.encode_texts([r["term_mid"] for r in h2_rows], batch_size=64).astype(np.float16)
    h2_t1 = term_enc.encode_texts([r["term_1"] for r in h2_rows], batch_size=64).astype(np.float16)
    del term_enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cache = {
        "png_patches": png_patches,
        "png_globals": png_globals,
        # H1 arrays
        "h1_code": h1_code,
        "h1_cmask": h1_cmask,
        "h1_topo": np.asarray([r["topo_24"] for r in h1_rows], dtype=np.float32),
        "h1_dom0": np.asarray([r["dom_0"] for r in h1_rows], dtype=np.float32),
        "h1_dom1": np.asarray([r["dom_1"] for r in h1_rows], dtype=np.float32),
        "h1_p0": np.asarray([png_to_idx[r["png_0"]] for r in h1_rows], dtype=np.int32),
        "h1_p1": np.asarray([png_to_idx[r["png_1"]] for r in h1_rows], dtype=np.int32),
        "h1_t0": h1_t0,
        "h1_t1": h1_t1,
        "h1_y": np.asarray([float(r["exec_fail"]) for r in h1_rows], dtype=np.float32),
        "h1_rew": np.asarray([float(r["reward"]) for r in h1_rows], dtype=np.float32),
        "h1_ood": np.asarray([r["split"] == "ood" for r in h1_rows], dtype=bool),
        # H2 arrays
        "h2_code0": h2_code0,
        "h2_cmask0": h2_cmask0,
        "h2_topo0": np.asarray([r["topo_0"] for r in h2_rows], dtype=np.float32),
        "h2_code1": h2_code1,
        "h2_cmask1": h2_cmask1,
        "h2_topo1": np.asarray([r["topo_24"] for r in h2_rows], dtype=np.float32),
        "h2_dom0": np.asarray([r["dom_0"] for r in h2_rows], dtype=np.float32),
        "h2_dom_mid": np.asarray([r["dom_mid"] for r in h2_rows], dtype=np.float32),
        "h2_dom1": np.asarray([r["dom_1"] for r in h2_rows], dtype=np.float32),
        "h2_p0": np.asarray([png_to_idx[r["png_0"]] for r in h2_rows], dtype=np.int32),
        "h2_pmid": np.asarray([png_to_idx[r["png_mid"]] for r in h2_rows], dtype=np.int32),
        "h2_p1": np.asarray([png_to_idx[r["png_1"]] for r in h2_rows], dtype=np.int32),
        "h2_t0": h2_t0,
        "h2_tmid": h2_tmid,
        "h2_t1": h2_t1,
        "h2_y": np.asarray([float(r["exec_fail"]) for r in h2_rows], dtype=np.float32),
        "h2_rew": np.asarray([float(r["reward"]) for r in h2_rows], dtype=np.float32),
        "h2_ood": np.asarray([r["split"] == "ood" for r in h2_rows], dtype=bool),
    }
    np.savez_compressed(QUAD_CACHE_NPZ, **cache)
    print(f"  Saved quad-modal cache to {QUAD_CACHE_NPZ.relative_to(REPO_ROOT)}", flush=True)
    return cache


def _calibrate_temperatures_on_train(
    model: OmniWorldJEPAV3,
    logits_by_head: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, float]:
    """Post-hoc temperature scaling fitted STRICTLY on training/val logits (ZERO OOD peeking)."""
    temps: dict[str, float] = {}
    for head_name, (logits, labels) in logits_by_head.items():
        log_t = torch.zeros(1, device=logits.device, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=40)

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            t = torch.exp(log_t).clamp(min=0.25, max=6.0)
            loss = F.binary_cross_entropy_with_logits(logits / t, labels)
            loss.backward()
            return loss

        opt.step(_closure)
        with torch.no_grad():
            model.event_log_temps[head_name].copy_(log_t.detach().to(model.event_log_temps[head_name].device))
            temps[head_name] = round(float(model.get_temperature(head_name).item()), 4)
    return temps


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seed = 42
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # 1. Load all 4 real data streams
    quad = _load_or_build_quad_cache(device)
    v26 = np.load(V26_NPZ, allow_pickle=False)
    omni_emb = np.load(OMNI_EMB_NPZ, allow_pickle=False)["embs"].astype(np.float32)
    omni_st = _load_or_build_omni_struct_features()
    bge = np.load(BGE_NPZ, allow_pickle=False)

    # Prepare Stream 1 (Quad-Modal H1 + H2)
    q_png = torch.tensor(quad["png_patches"], dtype=torch.float32)  # CPU -> batch to GPU
    h1_tr = np.where(~quad["h1_ood"])[0]
    h1_ood = np.where(quad["h1_ood"])[0]
    h2_tr = np.where(~quad["h2_ood"])[0]
    h2_ood = np.where(quad["h2_ood"])[0]

    # Prepare Stream 2 (Spatial Visual V2.6b: 50x768 patches + 12-hunk actions)
    v_patches = torch.tensor(v26["state_patches"], dtype=torch.float32)
    v_hunks = torch.tensor(v26["edge_hunks"], dtype=torch.float32)
    v_hmask = torch.tensor(v26["edge_hunk_mask"], dtype=torch.bool)
    v_topo = torch.tensor(v26["edge_topo"], dtype=torch.float32)
    v_es = v26["edge_s"]
    v_et = v26["edge_t"]
    v_y = torch.tensor(v26["edge_broken"].astype(np.float32))
    v_tr = np.where(~v26["edge_ood"])[0]
    v_ood = np.where(v26["edge_ood"])[0]

    # Prepare Stream 3 (37k Real GitHub Code commits)
    c_emb = torch.tensor(omni_emb, dtype=torch.float32)
    c_topo = torch.tensor(omni_st["topo"].astype(np.float32))
    c_y = torch.tensor(omni_st["y_logic"].astype(np.float32))
    c_ood_mask = omni_st["is_ood"].astype(bool)
    c_tr = np.where(~c_ood_mask)[0]
    c_ood = np.where(c_ood_mask)[0]

    # Prepare Stream 4 (27k Terminal BGE)
    n_bge = len(bge["y_step"])
    n_bge_tr = int(n_bge * 0.80)
    b_s0 = torch.tensor(bge["s_sem"].astype(np.float32))
    b_s1 = torch.tensor(bge["s_next_sem"].astype(np.float32))
    b_a_raw = torch.tensor(bge["a_sem"].astype(np.float32))
    b_a_pad = torch.cat([b_a_raw, torch.zeros((n_bge, 768 - b_a_raw.shape[1]), dtype=torch.float32)], dim=-1)
    b_topo_pad = torch.zeros((n_bge, 24), dtype=torch.float32)
    b_y = torch.tensor(bge["y_step"].astype(np.float32))
    b_tr = np.arange(0, n_bge_tr)
    b_ood = np.arange(n_bge_tr, n_bge)

    print(
        f"[V3.0-M2] Streams ready on {device}: "
        f"Quad(H1={len(h1_tr)}/{len(h1_ood)}, H2={len(h2_tr)}/{len(h2_ood)}), "
        f"VisV26({len(v_tr)}/{len(v_ood)}), Code({len(c_tr)}/{len(c_ood)}), Term({len(b_tr)}/{len(b_ood)})",
        flush=True,
    )

    # 2. Initialize OmniWorldJEPAV3
    cfg = OmniWorldV3Config()
    model = OmniWorldJEPAV3(cfg).to(device)
    n_params = model.count_trainable_parameters()
    epochs = 24
    steps_per_epoch = 48
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=2e-5)

    print(f"[V3.0-M2] Training OmniWorldJEPAV3 ({n_params:,} params) for {epochs} epochs × {steps_per_epoch} steps ...", flush=True)
    model.train()
    for ep in range(epochs):
        ep_losses = {"quad": [], "h2": [], "vis": [], "code": [], "term": []}
        for st_i in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)

            # (a) Stream 1: Quad-Modal H1 (B=24)
            qi = rng.choice(h1_tr, size=24, replace=True)
            q_c = torch.tensor(quad["h1_code"][qi], dtype=torch.float32, device=device)
            q_cm = torch.tensor(quad["h1_cmask"][qi], dtype=torch.bool, device=device)
            q_tp = torch.tensor(quad["h1_topo"][qi], dtype=torch.float32, device=device)
            q_d0 = torch.tensor(quad["h1_dom0"][qi], dtype=torch.float32, device=device)
            q_d1 = torch.tensor(quad["h1_dom1"][qi], dtype=torch.float32, device=device)
            q_v0 = q_png[quad["h1_p0"][qi]].to(device)
            q_v1 = q_png[quad["h1_p1"][qi]].to(device)
            q_t0 = torch.tensor(quad["h1_t0"][qi], dtype=torch.float32, device=device)
            q_t1 = torch.tensor(quad["h1_t1"][qi], dtype=torch.float32, device=device)
            q_y = torch.tensor(quad["h1_y"][qi], dtype=torch.float32, device=device)
            q_rew = torch.tensor(quad["h1_rew"][qi], dtype=torch.float32, device=device)

            st_q = model.compute_loss(
                code_0=q_c, code_hunk_mask_0=q_cm, term_0=q_t0, dom_0=q_d0, vis_patches_0=q_v0,
                code_1=q_c, code_hunk_mask_1=q_cm, term_1=q_t1, dom_1=q_d1, vis_patches_1=q_v1,
                act_code=q_c, act_hunk_mask=q_cm, topo=q_tp,
                event_label=q_y, reward=q_rew, done=torch.ones_like(q_rew),
                event_modality="dom", apply_modality_dropout=True,
            )

            # (b) Stream 1b: Quad-Modal H=2 Pushforward Rollout (B=12)
            h2i = rng.choice(h2_tr, size=12, replace=True)
            r_out = model.rollout(
                code_0=torch.tensor(quad["h2_code0"][h2i], dtype=torch.float32, device=device),
                code_hunk_mask_0=torch.tensor(quad["h2_cmask0"][h2i], dtype=torch.bool, device=device),
                term_0=torch.tensor(quad["h2_t0"][h2i], dtype=torch.float32, device=device),
                dom_0=torch.tensor(quad["h2_dom0"][h2i], dtype=torch.float32, device=device),
                vis_patches_0=q_png[quad["h2_p0"][h2i]].to(device),
                act_codes=[
                    torch.tensor(quad["h2_code0"][h2i], dtype=torch.float32, device=device),
                    torch.tensor(quad["h2_code1"][h2i], dtype=torch.float32, device=device),
                ],
                act_hunk_masks=[
                    torch.tensor(quad["h2_cmask0"][h2i], dtype=torch.bool, device=device),
                    torch.tensor(quad["h2_cmask1"][h2i], dtype=torch.bool, device=device),
                ],
                topos=[
                    torch.tensor(quad["h2_topo0"][h2i], dtype=torch.float32, device=device),
                    torch.tensor(quad["h2_topo1"][h2i], dtype=torch.float32, device=device),
                ],
                event_modality="dom",
            )
            with torch.no_grad():
                z2_tgt = model.target_enc(
                    code=torch.tensor(quad["h2_code1"][h2i], dtype=torch.float32, device=device),
                    code_hunk_mask=torch.tensor(quad["h2_cmask1"][h2i], dtype=torch.bool, device=device),
                    term=torch.tensor(quad["h2_t1"][h2i], dtype=torch.float32, device=device),
                    dom=torch.tensor(quad["h2_dom1"][h2i], dtype=torch.float32, device=device),
                    vis_patches=q_png[quad["h2_p1"][h2i]].to(device),
                    apply_modality_dropout=False,
                )["z_shared"]
            zh2_n = F.normalize(r_out["z_final"].float(), dim=-1)
            zt2_n = F.normalize(z2_tgt.float(), dim=-1)
            h2_state = F.smooth_l1_loss(zh2_n, zt2_n) + 0.5 * (1.0 - (zh2_n * zt2_n).sum(dim=-1).mean())
            h2_y = torch.tensor(quad["h2_y"][h2i], dtype=torch.float32, device=device)
            h2_rew = torch.tensor(quad["h2_rew"][h2i], dtype=torch.float32, device=device)
            h2_ev = F.binary_cross_entropy_with_logits(r_out["steps"][-1]["calibrated_logit"].float(), h2_y)
            h2_val = F.smooth_l1_loss(r_out["value_trajectory"][:, -1].float(), h2_rew)
            loss_h2 = 0.5 * h2_state + 0.7 * h2_ev + 0.5 * h2_val

            # (c) Stream 2: Spatial Visual V2.6b (B=24)
            vi = rng.choice(v_tr, size=24, replace=True)
            st_v = model.compute_loss(
                vis_patches_0=v_patches[v_es[vi]].to(device),
                vis_patches_1=v_patches[v_et[vi]].to(device),
                act_code=v_hunks[vi].to(device),
                act_hunk_mask=v_hmask[vi].to(device),
                topo=v_topo[vi].to(device),
                event_label=v_y[vi].to(device),
                event_modality="visual",
                apply_modality_dropout=False,
            )

            # (d) Stream 3: Real GitHub Code (B=64)
            ci = rng.choice(c_tr, size=64, replace=True)
            ce_b = c_emb[ci].to(device)
            st_c = model.compute_loss(
                code_0=ce_b,
                act_code=ce_b,
                topo=c_topo[ci].to(device),
                event_label=c_y[ci].to(device),
                event_modality="code",
                compute_state_loss=False,
                apply_modality_dropout=False,
            )

            # (e) Stream 4: Real Terminal BGE (B=64)
            bi = rng.choice(b_tr, size=64, replace=True)
            st_t = model.compute_loss(
                term_0=b_s0[bi].to(device),
                term_1=b_s1[bi].to(device),
                act_code=b_a_pad[bi].to(device),
                topo=b_topo_pad[bi].to(device),
                event_label=b_y[bi].to(device),
                event_modality="terminal",
                apply_modality_dropout=False,
            )

            total_loss = 1.2 * st_q["loss"] + 0.6 * loss_h2 + 1.0 * st_v["loss"] + 1.0 * st_c["loss"] + 0.8 * st_t["loss"]
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            ep_losses["quad"].append(float(st_q["loss"].item()))
            ep_losses["h2"].append(float(loss_h2.item()))
            ep_losses["vis"].append(float(st_v["loss"].item()))
            ep_losses["code"].append(float(st_c["loss"].item()))
            ep_losses["term"].append(float(st_t["loss"].item()))

        tau = model.update_ema((ep + 1) / epochs)
        if (ep + 1) in (1, 8, 16, epochs):
            print(
                f"  ep {ep+1:02d}/{epochs} | quad={np.mean(ep_losses['quad']):.3f} "
                f"h2={np.mean(ep_losses['h2']):.3f} vis={np.mean(ep_losses['vis']):.3f} "
                f"code={np.mean(ep_losses['code']):.3f} term={np.mean(ep_losses['term']):.3f} tau={tau:.4f}",
                flush=True,
            )

    # 3. Temperature calibration strictly on TRAIN split (zero OOD peeking!)
    model.eval()
    with torch.no_grad():
        q_tr_out = model.predict(
            code=torch.tensor(quad["h1_code"][h1_tr], dtype=torch.float32, device=device),
            code_hunk_mask=torch.tensor(quad["h1_cmask"][h1_tr], dtype=torch.bool, device=device),
            term=torch.tensor(quad["h1_t0"][h1_tr], dtype=torch.float32, device=device),
            dom=torch.tensor(quad["h1_dom0"][h1_tr], dtype=torch.float32, device=device),
            vis_patches=q_png[quad["h1_p0"][h1_tr]].to(device),
            act_code=torch.tensor(quad["h1_code"][h1_tr], dtype=torch.float32, device=device),
            act_hunk_mask=torch.tensor(quad["h1_cmask"][h1_tr], dtype=torch.bool, device=device),
            topo=torch.tensor(quad["h1_topo"][h1_tr], dtype=torch.float32, device=device),
            event_modality="dom",
        )
        v_cal_idx = v_tr[: min(400, len(v_tr))]
        v_tr_out = model.predict(
            vis_patches=v_patches[v_es[v_cal_idx]].to(device),
            act_code=v_hunks[v_cal_idx].to(device),
            act_hunk_mask=v_hmask[v_cal_idx].to(device),
            topo=v_topo[v_cal_idx].to(device),
            event_modality="visual",
        )
        c_cal_idx = c_tr[:2048]
        c_tr_out = model.predict(
            code=c_emb[c_cal_idx].to(device),
            act_code=c_emb[c_cal_idx].to(device),
            topo=c_topo[c_cal_idx].to(device),
            event_modality="code",
        )
        b_cal_idx = b_tr[:2048]
        b_tr_out = model.predict(
            term=b_s0[b_cal_idx].to(device),
            act_code=b_a_pad[b_cal_idx].to(device),
            topo=b_topo_pad[b_cal_idx].to(device),
            event_modality="terminal",
        )

    calibrated_temps = _calibrate_temperatures_on_train(
        model,
        {
            "dom": (q_tr_out["event_logit"].detach(), torch.tensor(quad["h1_y"][h1_tr], dtype=torch.float32, device=device)),
            "visual": (v_tr_out["event_logit"].detach(), v_y[v_cal_idx].to(device)),
            "code": (c_tr_out["event_logit"].detach(), c_y[c_cal_idx].to(device)),
            "terminal": (b_tr_out["event_logit"].detach(), b_y[b_cal_idx].to(device)),
        },
    )

    # 4. Zero-Leakage OOD Evaluations
    with torch.no_grad():
        # A. Quad-Modal Full-Stack OOD (6 unseen apps, 78 H1 records, strictly t=0 ONLY!)
        qo_c = torch.tensor(quad["h1_code"][h1_ood], dtype=torch.float32, device=device)
        qo_cm = torch.tensor(quad["h1_cmask"][h1_ood], dtype=torch.bool, device=device)
        qo_tp = torch.tensor(quad["h1_topo"][h1_ood], dtype=torch.float32, device=device)
        qo_d0 = torch.tensor(quad["h1_dom0"][h1_ood], dtype=torch.float32, device=device)
        qo_d1 = torch.tensor(quad["h1_dom1"][h1_ood], dtype=torch.float32, device=device)
        qo_v0 = q_png[quad["h1_p0"][h1_ood]].to(device)
        qo_v1 = q_png[quad["h1_p1"][h1_ood]].to(device)
        qo_t0 = torch.tensor(quad["h1_t0"][h1_ood], dtype=torch.float32, device=device)
        qo_t1 = torch.tensor(quad["h1_t1"][h1_ood], dtype=torch.float32, device=device)
        qo_y = quad["h1_y"][h1_ood]

        ablation_modes = {
            "code_only": dict(code=qo_c, code_hunk_mask=qo_cm),
            "code_plus_dom": dict(code=qo_c, code_hunk_mask=qo_cm, dom=qo_d0),
            "code_plus_vis": dict(code=qo_c, code_hunk_mask=qo_cm, vis_patches=qo_v0),
            "quad_modal_all4": dict(code=qo_c, code_hunk_mask=qo_cm, dom=qo_d0, vis_patches=qo_v0, term=qo_t0),
        }
        quad_ablation: dict[str, dict[str, float]] = {}
        quad_full_out: dict[str, Any] = {}
        for mname, kw in ablation_modes.items():
            mo = model.predict(**kw, act_code=qo_c, act_hunk_mask=qo_cm, topo=qo_tp, event_modality="dom")
            probs = mo["event_risk"].cpu().numpy()
            raw_probs = torch.sigmoid(mo["event_logit"]).cpu().numpy()
            quad_ablation[mname] = {
                "ood_auc": round(float(roc_auc_score(qo_y, probs)), 4),
                "ece_raw": _compute_ece(raw_probs, qo_y),
                "ece_calibrated": _compute_ece(probs, qo_y),
            }
            if mname == "quad_modal_all4":
                quad_full_out = mo

        # Cross-modal latent transition cosines on OOD
        z1_tgt_ood = model.target_enc(
            code=qo_c, code_hunk_mask=qo_cm, term=qo_t1, dom=qo_d1, vis_patches=qo_v1, apply_modality_dropout=False
        )
        cos_shared = float(F.cosine_similarity(quad_full_out["z_hat_next"], z1_tgt_ood["z_shared"], dim=-1).mean().item())
        cos_dom = float(F.cosine_similarity(quad_full_out["z_hat_branches"]["dom"], z1_tgt_ood["z_dom"], dim=-1).mean().item())
        cos_vis = float(F.cosine_similarity(quad_full_out["z_hat_branches"]["vis"], z1_tgt_ood["z_vis"], dim=-1).mean().item())
        cos_term = float(F.cosine_similarity(quad_full_out["z_hat_branches"]["term"], z1_tgt_ood["z_term"], dim=-1).mean().item())

        # A2. H=2 Multi-Step Rollout OOD (18 unseen H=2 chains across 6 OOD apps)
        h2_ood_res = model.rollout(
            code_0=torch.tensor(quad["h2_code0"][h2_ood], dtype=torch.float32, device=device),
            code_hunk_mask_0=torch.tensor(quad["h2_cmask0"][h2_ood], dtype=torch.bool, device=device),
            term_0=torch.tensor(quad["h2_t0"][h2_ood], dtype=torch.float32, device=device),
            dom_0=torch.tensor(quad["h2_dom0"][h2_ood], dtype=torch.float32, device=device),
            vis_patches_0=q_png[quad["h2_p0"][h2_ood]].to(device),
            act_codes=[
                torch.tensor(quad["h2_code0"][h2_ood], dtype=torch.float32, device=device),
                torch.tensor(quad["h2_code1"][h2_ood], dtype=torch.float32, device=device),
            ],
            act_hunk_masks=[
                torch.tensor(quad["h2_cmask0"][h2_ood], dtype=torch.bool, device=device),
                torch.tensor(quad["h2_cmask1"][h2_ood], dtype=torch.bool, device=device),
            ],
            topos=[
                torch.tensor(quad["h2_topo0"][h2_ood], dtype=torch.float32, device=device),
                torch.tensor(quad["h2_topo1"][h2_ood], dtype=torch.float32, device=device),
            ],
            event_modality="dom",
        )
        h2_y_ood = quad["h2_y"][h2_ood]
        h2_risk_ood = h2_ood_res["risk_trajectory"][:, -1].cpu().numpy()
        h2_plan_ood = h2_ood_res["plan_score"].cpu().numpy()
        h2_risk_auc = round(float(roc_auc_score(h2_y_ood, h2_risk_ood)), 4)
        h2_plan_auc = round(float(roc_auc_score(1.0 - h2_y_ood, h2_plan_ood)), 4)

        # B. Spatial Visual V2.6b OOD (363 unseen edges)
        vo_risks: list[np.ndarray] = []
        for s in range(0, len(v_ood), 64):
            idx = v_ood[s : s + 64]
            vo = model.predict(
                vis_patches=v_patches[v_es[idx]].to(device),
                act_code=v_hunks[idx].to(device),
                act_hunk_mask=v_hmask[idx].to(device),
                topo=v_topo[idx].to(device),
                event_modality="visual",
            )
            vo_risks.append(vo["event_risk"].cpu().numpy())
        vis_ood_auc = round(float(roc_auc_score(v26["edge_broken"][v_ood], np.concatenate(vo_risks))), 4)

        # C. Real 4-Repo Code OOD (7,761 unseen commits)
        co_risks = np.zeros(len(c_emb), dtype=np.float32)
        for s in range(0, len(c_ood), 256):
            idx = c_ood[s : s + 256]
            ce_b = c_emb[idx].to(device)
            co = model.predict(code=ce_b, act_code=ce_b, topo=c_topo[idx].to(device), event_modality="code")
            co_risks[idx] = co["event_risk"].cpu().numpy()
        code_ood_auc = round(float(roc_auc_score(omni_st["y_logic"][c_ood], co_risks[c_ood])), 4)
        code_ood_pair_acc = _eval_code_pair_acc(co_risks, c_ood_mask, omni_st["pair_ids"], omni_st["directions"])

        # D. Real Terminal BGE OOD (5,479 unseen transitions)
        bo_risks: list[np.ndarray] = []
        for s in range(0, len(b_ood), 256):
            idx = b_ood[s : s + 256]
            bo = model.predict(
                term=b_s0[idx].to(device),
                act_code=b_a_pad[idx].to(device),
                topo=b_topo_pad[idx].to(device),
                event_modality="terminal",
            )
            bo_risks.append(bo["event_risk"].cpu().numpy())
        term_ood_auc = round(float(roc_auc_score(bge["y_step"][b_ood], np.concatenate(bo_risks))), 4)

        # E. Representation Effective Rank + kNN/Mahalanobis OOD AUROC
        _, sig_stats = hybrid_sigreg_loss_torch(quad_full_out["z_shared"], centered_weight=cfg.centered_sigreg_weight)
        z_id_tr = c_tr_out["z_shared"].cpu().numpy()
        z_id_te = model.online_enc(code=c_emb[c_ood[:512]].to(device))["z_shared"].cpu().numpy()
        z_ood_shift = z_id_te + np.random.default_rng(137).normal(0.0, 0.75, size=z_id_te.shape).astype(np.float32)
        ood_det = LatentKNNOODDetector(k=5)
        ood_det.fit(z_id_tr)
        s_in = ood_det.score_ood(z_id_te)
        s_out = ood_det.score_ood(z_ood_shift)
        knn_ood_auroc = round(
            float(roc_auc_score(np.concatenate([np.zeros(len(s_in)), np.ones(len(s_out))]), np.concatenate([s_in, s_out]))),
            4,
        )

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if device.type == "cuda" else 0.0
    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(device),
        "seed": seed,
        "trainable_params": n_params,
        "peak_vram_mib": peak_vram_mib,
        "calibrated_temperatures": calibrated_temps,
        "quad_modal_ood_ablation": quad_ablation,
        "quad_modal_h2_rollout_ood": {
            "n_chains": int(len(h2_ood)),
            "h2_risk_auc": h2_risk_auc,
            "h2_plan_score_auc": h2_plan_auc,
        },
        "cross_modal_latent_cosines_ood": {
            "z_shared": round(cos_shared, 4),
            "z_dom": round(cos_dom, 4),
            "z_vis": round(cos_vis, 4),
            "z_term": round(cos_term, 4),
        },
        "unimodal_non_negative_transfer_ood": {
            "visual_v26b_363_auc": vis_ood_auc,
            "code_4repo_7761_auc": code_ood_auc,
            "code_4repo_7761_pair_acc": code_ood_pair_acc,
            "terminal_bge_5479_auc": term_ood_auc,
        },
        "representation_health": {
            "r_eff_raw": round(sig_stats["eff_rank_raw"], 2),
            "r_eff_centered": round(sig_stats["eff_rank_centered"], 2),
            "knn_ood_auroc": knn_ood_auroc,
        },
    }

    model.save_checkpoint(OUT_CKPT, extra={"report": report})
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
