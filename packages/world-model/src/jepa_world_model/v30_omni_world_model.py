"""V3.0: Unified Multimodal World Model (`OmniWorldJEPAV3`).

Unifies the three proven architectural pillars of the V2.x series into a single
decomposable, zero-truncation, multi-step (`H=1..4`) 4+1 modality world model
sized for a single RTX 4060 Laptop GPU (8 GB VRAM):

  1. Decomposable 4+1 State Encoder (`_DecomposableOmniEncoderV3`):
       - `z_code`     (256d): UniXcoder-768 with zero-truncation Multi-Hunk attention pooling.
       - `z_visual`   (256d) + `K=8` spatial tokens: CLIP ViT-B/32 7x7 spatial patches compressed
                              via learned cross-attention queries (with seamless 512d global fallback).
       - `z_dom`      (256d): Runtime Edge CDP DOM vector (`dom_dim=20`, auto-pads legacy 16d V2.9).
       - `z_terminal` (256d): BGE-small-384 + numeric telemetry.
       - `z_shared`   (512d): Cross-modal Transformer fusion with learned per-modality `[MASK]` tokens
                              and training-time modality dropout so any non-empty modality subset works.
  2. Clean Action Encoder & Multi-Step Pushforward Dynamics (`H=1..4`):
       - Neural action core consumes ONLY Multi-Hunk `UniXcoder + topo_24`; sparse `contract_12`
         stays outside in the orthogonal L1 deterministic gate (per M3c/M4-C findings).
       - `step_emb` + `M=3` ensemble residual delta heads predict `z_shared_{t+1}` and epistemic
         uncertainty `epi_std`, while per-modality next-branch heads predict `z_{m, t+1}` to explicitly
         supervise cross-modal causal dynamics (e.g., CSS diff -> `z_vis` + `z_dom`).
  3. Decoupled Calibrated Event Heads + TD-MPC2 Value Head + Hybrid FP32 `SIGReg`:
       - Separate event heads (`shared`, `code`, `dom`, `visual`, `terminal`) prevent single-head
         negative transfer, each equipped with learnable temperature scaling (`event_log_temps`).
       - TD-MPC2 value head `V(z_shared)` (+ EMA target) enables zero-browser `H=2..4` planning.
"""

from __future__ import annotations

import copy
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .torch_terminal_jepa import RMSNorm, sigreg_loss_torch
from .v27_world_model import evaluate_orthogonal_l1_contract_gate

MODALITIES: tuple[str, ...] = ("code", "term", "dom", "vis")
EVENT_HEAD_NAMES: tuple[str, ...] = ("shared", "code", "dom", "visual", "terminal")


def pad_or_truncate_dom(dom: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Adapt legacy 16-dim V2.9 DOM vectors (or wider vectors) cleanly to `target_dim`."""
    cur = dom.shape[-1]
    if cur == target_dim:
        return dom
    if cur < target_dim:
        pad_shape = (*dom.shape[:-1], target_dim - cur)
        pad = torch.zeros(pad_shape, device=dom.device, dtype=dom.dtype)
        return torch.cat([dom, pad], dim=-1)
    return dom[..., :target_dim]


def hybrid_sigreg_loss_torch(
    z: torch.Tensor,
    *,
    centered_weight: float = 0.50,
) -> tuple[torch.Tensor, dict[str, float]]:
    """FP32 Raw + Centered hybrid SIGReg (V2.6b recipe preventing both collapse and mean-shift)."""
    zf = z.float()
    raw_loss, raw_stats = sigreg_loss_torch(zf)
    if centered_weight <= 0.0 or zf.shape[0] < 3:
        return raw_loss, {
            "eff_rank_raw": float(raw_stats.get("eff_rank", 0.0)),
            "eff_rank_centered": float(raw_stats.get("eff_rank", 0.0)),
        }
    zc = zf - zf.mean(dim=0, keepdim=True)
    cen_loss, cen_stats = sigreg_loss_torch(zc)
    w = max(0.0, min(1.0, float(centered_weight)))
    loss = (1.0 - w) * raw_loss + w * cen_loss
    return loss, {
        "eff_rank_raw": float(raw_stats.get("eff_rank", 0.0)),
        "eff_rank_centered": float(cen_stats.get("eff_rank", 0.0)),
    }


def score_with_orthogonal_l1(neural_risk: float, diff_text: str) -> dict[str, Any]:
    """Combine calibrated neural risk with the orthogonal L1 deterministic contract gate."""
    l1 = evaluate_orthogonal_l1_contract_gate(diff_text)
    nr = float(max(0.0, min(1.0, neural_risk)))
    l1_pen = float(l1["l1_penalty"])
    combined = 1.0 if l1["hard_block"] else min(1.0, 1.0 - (1.0 - nr) * (1.0 - l1_pen))
    return {
        "neural_risk": round(nr, 4),
        "combined_risk": round(combined, 4),
        "l1_gate": l1,
    }


@dataclass
class OmniWorldV3Config:
    code_dim: int = 768
    term_dim: int = 384
    dom_dim: int = 20
    vis_patch_dim: int = 768
    vis_global_dim: int = 512
    num_vis_tokens: int = 8
    topo_dim: int = 24
    branch_dim: int = 256
    shared_dim: int = 512
    n_heads: int = 8
    n_fusion_layers: int = 2
    n_ensemble: int = 3
    max_horizon: int = 4
    dropout: float = 0.10
    modality_dropout_prob: float = 0.20
    ema_tau_start: float = 0.990
    ema_tau_end: float = 0.998
    td_gamma: float = 0.90
    centered_sigreg_weight: float = 0.50
    lambda_state: float = 1.0
    lambda_delta: float = 1.0
    lambda_branch: float = 0.50
    lambda_event: float = 1.0
    lambda_td: float = 0.40
    lambda_reg: float = 0.30
    lambda_cal: float = 0.30
    use_sigreg: bool = True
    term_num_dim: int = 36
    term_act_num_dim: int = 20
    enable_term_telemetry_adapter: bool = False
    enable_code_direct_adapter: bool = False
    enable_code_context_adapter: bool = False
    code_ast_dim: int = 24
    enable_code_ast_adapter: bool = False
    enable_code_fe_ast_adapter: bool = False
    code_spec_dim: int = 24
    enable_code_spec_adapter: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _MultiHunkAttentionPool(nn.Module):
    """Attention-pools `(B, M, D)` multi-hunk embeddings (or passes through `(B, D)` single vectors)."""

    def __init__(self, dim: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 1),
        )

    def forward(self, x: torch.Tensor, hunk_mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim == 2:
            return x
        if x.ndim != 3:
            raise ValueError(f"Expected 2D or 3D code tensor, got shape {tuple(x.shape)}")
        logits = self.score(self.norm(x)).squeeze(-1)  # (B, M)
        if hunk_mask is not None:
            valid = hunk_mask.to(device=x.device, dtype=torch.bool)
            # Ensure at least one token is unmasked per row to avoid NaN softmax
            all_masked = ~valid.any(dim=-1, keepdim=True)
            valid = valid | all_masked
            logits = logits.masked_fill(~valid, -1e4)
        weights = torch.softmax(logits, dim=-1).unsqueeze(-1)  # (B, M, 1)
        return (x * weights).sum(dim=1)  # (B, D)


class _SpatialVisualCompressor(nn.Module):
    """Compresses `(B, N_p, 768)` CLIP spatial patches to `K` spatial tokens + `z_vis (B, branch_dim)`.

    Also supports `(B, 512)` global CLIP embeddings as a seamless fallback when spatial patches
    are unavailable.
    """

    def __init__(self, cfg: OmniWorldV3Config) -> None:
        super().__init__()
        S, B = cfg.shared_dim, cfg.branch_dim
        K = cfg.num_vis_tokens
        self.num_vis_tokens = K
        self.patch_proj = nn.Sequential(nn.LayerNorm(cfg.vis_patch_dim), nn.Linear(cfg.vis_patch_dim, S), nn.GELU())
        self.queries = nn.Parameter(torch.randn(1, K, S) * 0.02)
        self.cross_attn = nn.MultiheadAttention(S, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.tok_norm = RMSNorm(S)
        self.tokens_to_branch = nn.Sequential(nn.Linear(S, B), nn.GELU(), nn.Linear(B, B), RMSNorm(B))

        # Global 512d fallback path
        self.global_branch = nn.Sequential(
            nn.LayerNorm(cfg.vis_global_dim),
            nn.Linear(cfg.vis_global_dim, B),
            nn.GELU(),
            nn.Linear(B, B),
            RMSNorm(B),
        )
        self.global_to_tokens = nn.Linear(B, K * S)

    def forward(
        self,
        *,
        vis_patches: torch.Tensor | None = None,
        vis_global: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if vis_patches is not None:
            Bsz = vis_patches.shape[0]
            kv = self.patch_proj(vis_patches)  # (B, N_p, S)
            q = self.queries.to(device=kv.device, dtype=kv.dtype).expand(Bsz, -1, -1)  # (B, K, S)
            attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
            vis_tokens = self.tok_norm(q + attn_out)  # (B, K, S)
            # Combine mean + max pooling across K spatial tokens to preserve localized anomalies
            pooled = 0.5 * vis_tokens.mean(dim=1) + 0.5 * vis_tokens.max(dim=1).values
            z_vis = self.tokens_to_branch(pooled)
            return z_vis, vis_tokens

        assert vis_global is not None
        Bsz = vis_global.shape[0]
        z_vis = self.global_branch(vis_global)  # (B, branch_dim)
        vis_tokens = self.tok_norm(self.global_to_tokens(z_vis).view(Bsz, self.num_vis_tokens, -1))
        return z_vis, vis_tokens


class _MonotonicSpecResidualHead(nn.Module):
    """Sign-constrained monotonic residual adapter over `[Spec-Contract-24, UniXcoder Sem-3]`.

    - `POS_IDX`: 16 violation/missing-contract/stub dims constrained >= 0 via `F.softplus`.
      (Omits dim 4 = `untouched_files` so targeted single-file fixes are not penalized.)
    - `NEG_IDX`: 6 fulfillment/recall/semantic-alignment dims constrained <= 0 via `-F.softplus`.
    - `w_pure_py`: signed adjustment for zero-raise pure-computation Python specs.
    - `out_scale`: zero-initialized scalar gate so untrained step-0 output equals `base_logit`
      bit-for-bit even when both `code_spec` and `spec_emb` are non-zero.
    - `log_base_scale` (when `scale_base=True`): learnable logit temperature damping for
      high-variance DOM base logits.
    """

    POS_IDX: tuple[int, ...] = (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21)
    NEG_IDX: tuple[int, ...] = (19, 22, 23, 24, 25, 26)

    def __init__(self, *, scale_base: bool = False) -> None:
        super().__init__()
        self.scale_base = bool(scale_base)
        self.w_pos = nn.Parameter(torch.full((len(self.POS_IDX),), -2.5))
        self.w_neg = nn.Parameter(torch.full((len(self.NEG_IDX),), -2.5))
        self.w_pure_py = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(1))
        self.out_scale = nn.Parameter(torch.zeros(1))
        if self.scale_base:
            self.log_base_scale: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            self.log_base_scale = None

    def forward(self, base_logit: torch.Tensor, x_27: torch.Tensor) -> torch.Tensor:
        dev, dt = x_27.device, x_27.dtype
        s = F.relu(self.out_scale).to(device=dev, dtype=dt)
        pos_t = (x_27[:, self.POS_IDX] * F.softplus(self.w_pos).to(device=dev, dtype=dt)).sum(dim=-1)
        neg_t = -(x_27[:, self.NEG_IDX] * F.softplus(self.w_neg).to(device=dev, dtype=dt)).sum(dim=-1)
        pure_py = (
            x_27[:, 1]
            * (1.0 - x_27[:, 8])
            * (1.0 - x_27[:, 18]).clamp(min=0.0)
            * self.w_pure_py.to(device=dev, dtype=dt)
        )
        res = s * (pos_t + neg_t + pure_py + self.bias.to(device=dev, dtype=dt))
        if self.scale_base and self.log_base_scale is not None:
            bs = torch.exp(self.log_base_scale.clamp(-2.0, 0.5)).to(device=base_logit.device, dtype=base_logit.dtype)
            return base_logit * bs + res.to(device=base_logit.device, dtype=base_logit.dtype)
        return base_logit + res.to(device=base_logit.device, dtype=base_logit.dtype)


class _DecomposableOmniEncoderV3(nn.Module):
    """4+1 decomposable multimodal encoder with K spatial visual tokens and modality [MASK] dropout."""

    def __init__(self, cfg: OmniWorldV3Config) -> None:
        super().__init__()
        self.cfg = cfg
        B, S, K = cfg.branch_dim, cfg.shared_dim, cfg.num_vis_tokens

        self.code_pool = _MultiHunkAttentionPool(cfg.code_dim, dropout=cfg.dropout)
        self.code_branch = nn.Sequential(nn.LayerNorm(cfg.code_dim), nn.Linear(cfg.code_dim, B), nn.GELU(), nn.Linear(B, B), RMSNorm(B))
        self.term_branch = nn.Sequential(nn.LayerNorm(cfg.term_dim), nn.Linear(cfg.term_dim, B), nn.GELU(), nn.Linear(B, B), RMSNorm(B))
        self.dom_branch = nn.Sequential(nn.LayerNorm(cfg.dom_dim), nn.Linear(cfg.dom_dim, B), nn.GELU(), nn.Linear(B, B), RMSNorm(B))
        self.vis_compressor = _SpatialVisualCompressor(cfg)

        self.to_shared = nn.ModuleDict({
            "code": nn.Linear(B, S),
            "term": nn.Linear(B, S),
            "dom": nn.Linear(B, S),
        })
        self.mask_tokens = nn.ParameterDict({
            "code": nn.Parameter(torch.randn(1, 1, S) * 0.02),
            "term": nn.Parameter(torch.randn(1, 1, S) * 0.02),
            "dom": nn.Parameter(torch.randn(1, 1, S) * 0.02),
            "vis": nn.Parameter(torch.randn(1, K, S) * 0.02),
        })
        self.cls_token = nn.Parameter(torch.randn(1, 1, S) * 0.02)
        # Sequence layout: [CLS(1), CODE(1), TERM(1), DOM(1), VIS(K)] => length = 4 + K
        self.seq_pos = nn.Parameter(torch.randn(1, 4 + K, S) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=S,
            nhead=cfg.n_heads,
            dim_feedforward=S * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(layer, num_layers=cfg.n_fusion_layers, enable_nested_tensor=False)
        self.shared_norm = RMSNorm(S)

    def _sample_modality_dropout(
        self,
        present: dict[str, bool],
        Bsz: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor | None]:
        """Randomly drop present modalities during training while guaranteeing >= 1 active per row."""
        p = self.cfg.modality_dropout_prob
        active_keys = [k for k in MODALITIES if present[k]]
        if (not self.training) or p <= 0.0 or len(active_keys) <= 1:
            return {k: None for k in MODALITIES}

        keep = torch.rand((Bsz, len(active_keys)), device=device) >= p
        # Guarantee at least one active modality per sample
        none_kept = ~keep.any(dim=-1)
        if none_kept.any():
            rand_idx = torch.randint(0, len(active_keys), (int(none_kept.sum().item()),), device=device)
            keep[none_kept, rand_idx] = True

        masks: dict[str, torch.Tensor | None] = {k: None for k in MODALITIES}
        for i, k in enumerate(active_keys):
            masks[k] = keep[:, i]
        return masks

    def forward(
        self,
        *,
        code: torch.Tensor | None = None,
        code_hunk_mask: torch.Tensor | None = None,
        term: torch.Tensor | None = None,
        dom: torch.Tensor | None = None,
        vis_patches: torch.Tensor | None = None,
        vis_global: torch.Tensor | None = None,
        apply_modality_dropout: bool = False,
        batch_size: int | None = None,
    ) -> dict[str, torch.Tensor]:
        ref = next((t for t in (code, term, dom, vis_patches, vis_global) if t is not None), None)
        if ref is None:
            if batch_size is None:
                raise ValueError("At least one modality input must be provided to OmniWorldJEPAV3.")
            Bsz = int(batch_size)
            dev = self.cls_token.device
            dt = self.cls_token.dtype
        else:
            Bsz, dev, dt = ref.shape[0], ref.device, ref.dtype
        B_dim, K, S = self.cfg.branch_dim, self.cfg.num_vis_tokens, self.cfg.shared_dim

        has_vis = (vis_patches is not None) or (vis_global is not None)
        present = {
            "code": code is not None,
            "term": term is not None,
            "dom": dom is not None,
            "vis": has_vis,
        }
        drop_masks = (
            self._sample_modality_dropout(present, Bsz, dev)
            if apply_modality_dropout
            else {k: None for k in MODALITIES}
        )

        out: dict[str, torch.Tensor] = {}
        toks: list[torch.Tensor] = [self.cls_token.to(device=dev, dtype=dt).expand(Bsz, -1, -1)]

        # 1. Code branch (multi-hunk or single vector)
        if code is None:
            z_code = torch.zeros((Bsz, B_dim), device=dev, dtype=dt)
            t_code = self.mask_tokens["code"].to(device=dev, dtype=dt).expand(Bsz, -1, -1)
        else:
            c_pooled = self.code_pool(code.to(device=dev, dtype=dt), hunk_mask=code_hunk_mask)
            z_code = self.code_branch(c_pooled)
            t_code = self.to_shared["code"](z_code).unsqueeze(1)
            if drop_masks["code"] is not None:
                m = drop_masks["code"].view(Bsz, 1, 1).to(dtype=dt)
                t_code = m * t_code + (1.0 - m) * self.mask_tokens["code"].to(device=dev, dtype=dt)
                z_code = drop_masks["code"].view(Bsz, 1).to(dtype=dt) * z_code
        out["z_code"] = z_code
        toks.append(t_code)

        # 2. Terminal branch
        if term is None:
            z_term = torch.zeros((Bsz, B_dim), device=dev, dtype=dt)
            t_term = self.mask_tokens["term"].to(device=dev, dtype=dt).expand(Bsz, -1, -1)
        else:
            z_term = self.term_branch(term.to(device=dev, dtype=dt))
            t_term = self.to_shared["term"](z_term).unsqueeze(1)
            if drop_masks["term"] is not None:
                m = drop_masks["term"].view(Bsz, 1, 1).to(dtype=dt)
                t_term = m * t_term + (1.0 - m) * self.mask_tokens["term"].to(device=dev, dtype=dt)
                z_term = drop_masks["term"].view(Bsz, 1).to(dtype=dt) * z_term
        out["z_term"] = z_term
        toks.append(t_term)

        # 3. DOM branch (auto-adapts 16d legacy vectors to dom_dim)
        if dom is None:
            z_dom = torch.zeros((Bsz, B_dim), device=dev, dtype=dt)
            t_dom = self.mask_tokens["dom"].to(device=dev, dtype=dt).expand(Bsz, -1, -1)
        else:
            dom_normed = pad_or_truncate_dom(dom.to(device=dev, dtype=dt), self.cfg.dom_dim)
            z_dom = self.dom_branch(dom_normed)
            t_dom = self.to_shared["dom"](z_dom).unsqueeze(1)
            if drop_masks["dom"] is not None:
                m = drop_masks["dom"].view(Bsz, 1, 1).to(dtype=dt)
                t_dom = m * t_dom + (1.0 - m) * self.mask_tokens["dom"].to(device=dev, dtype=dt)
                z_dom = drop_masks["dom"].view(Bsz, 1).to(dtype=dt) * z_dom
        out["z_dom"] = z_dom
        toks.append(t_dom)

        # 4. Visual spatial branch (K=8 tokens + z_vis)
        if not has_vis:
            z_vis = torch.zeros((Bsz, B_dim), device=dev, dtype=dt)
            t_vis = self.mask_tokens["vis"].to(device=dev, dtype=dt).expand(Bsz, -1, -1)
        else:
            vp = vis_patches.to(device=dev, dtype=dt) if vis_patches is not None else None
            vg = vis_global.to(device=dev, dtype=dt) if vis_global is not None else None
            z_vis, t_vis = self.vis_compressor(vis_patches=vp, vis_global=vg)
            if drop_masks["vis"] is not None:
                m = drop_masks["vis"].view(Bsz, 1, 1).to(dtype=dt)
                t_vis = m * t_vis + (1.0 - m) * self.mask_tokens["vis"].to(device=dev, dtype=dt)
                z_vis = drop_masks["vis"].view(Bsz, 1).to(dtype=dt) * z_vis
        out["z_vis"] = z_vis
        out["z_vis_tokens"] = t_vis
        toks.append(t_vis)

        seq = torch.cat(toks, dim=1) + self.seq_pos.to(device=dev, dtype=dt)
        h = self.fusion(seq)
        out["z_shared"] = self.shared_norm(h[:, 0, :])
        out["z_vis_fused"] = h[:, 4 : 4 + K, :]
        return out


class OmniWorldJEPAV3(nn.Module):
    """Unified 4+1 Modality Decomposable World Model with Multi-Step Rollout & TD-MPC2 Value Head."""

    def __init__(self, cfg: OmniWorldV3Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or OmniWorldV3Config()
        S, B = self.cfg.shared_dim, self.cfg.branch_dim

        self.online_enc = _DecomposableOmniEncoderV3(self.cfg)
        self.target_enc = copy.deepcopy(self.online_enc)
        for p in self.target_enc.parameters():
            p.requires_grad_(False)

        # Clean zero-truncation action encoder: Multi-Hunk UniXcoder + topo_24 ONLY (no sparse contract_12!)
        self.act_hunk_pool = _MultiHunkAttentionPool(self.cfg.code_dim, dropout=self.cfg.dropout)
        act_in = self.cfg.code_dim + self.cfg.topo_dim
        self.act_enc = nn.Sequential(
            nn.LayerNorm(act_in),
            nn.Linear(act_in, S),
            nn.GELU(),
            nn.Linear(S, S),
            RMSNorm(S),
        )

        # Horizon step embedding (0..max_horizon-1) for multi-step pushforward rollout
        self.step_emb = nn.Embedding(self.cfg.max_horizon, S)

        # M-head residual dynamics ensemble in z_shared space
        self.delta_heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(S * 2),
                nn.Linear(S * 2, S),
                nn.GELU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(S, S),
            )
            for _ in range(self.cfg.n_ensemble)
        ])
        for hd in self.delta_heads:
            nn.init.normal_(hd[-1].weight, std=0.02)
            nn.init.zeros_(hd[-1].bias)

        # Per-modality next-state projection heads for explicit cross-modal causal supervision
        self.next_branch_heads = nn.ModuleDict({
            m: nn.Sequential(
                nn.LayerNorm(S * 2),
                nn.Linear(S * 2, B),
                nn.GELU(),
                nn.Linear(B, B),
                RMSNorm(B),
            )
            for m in MODALITIES
        })

        # Decoupled per-modality event/risk heads with learnable temperature scaling
        self.event_heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.LayerNorm(S * 3),
                nn.Linear(S * 3, S // 2),
                nn.GELU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(S // 2, 1),
            )
            for name in EVENT_HEAD_NAMES
        })
        # Log-temperature initialized to 0.0 -> T = exp(0) = 1.0
        self.event_log_temps = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(1)) for name in EVENT_HEAD_NAMES
        })
        # Learnable additive logit bias for post-hoc Platt calibration (zero-init -> 100% legacy compat)
        self.event_logit_bias = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(1)) for name in EVENT_HEAD_NAMES
        })

        # Optional surgical terminal telemetry adapter (isolated to event_modality == "terminal")
        if self.cfg.enable_term_telemetry_adapter:
            t_in = self.cfg.term_dim * 2 + self.cfg.term_num_dim + self.cfg.term_act_num_dim
            self.term_telemetry_head: nn.Module | None = nn.Sequential(
                nn.LayerNorm(t_in),
                nn.Linear(t_in, 256),
                nn.GELU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.term_telemetry_head[-1].weight)
            nn.init.zeros_(self.term_telemetry_head[-1].bias)
        else:
            self.term_telemetry_head = None

        # Optional surgical direct code adapter (isolated to event_modality == "code")
        if self.cfg.enable_code_direct_adapter:
            self.code_direct_pool: _MultiHunkAttentionPool | None = _MultiHunkAttentionPool(
                self.cfg.code_dim, dropout=self.cfg.dropout
            )
            self.code_direct_head: nn.Module | None = nn.Sequential(
                nn.LayerNorm(self.cfg.code_dim + self.cfg.topo_dim),
                nn.Linear(self.cfg.code_dim + self.cfg.topo_dim, 384),
                nn.GELU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(384, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.code_direct_head[-1].weight)
            nn.init.zeros_(self.code_direct_head[-1].bias)
        else:
            self.code_direct_pool = None
            self.code_direct_head = None

        # Optional context-aware code adapter (gated strictly on distinct pre-edit code context; zero-init for step-0 parity)
        if self.cfg.enable_code_context_adapter:
            if not self.cfg.enable_code_direct_adapter:
                raise ValueError("enable_code_context_adapter=True requires enable_code_direct_adapter=True.")
            ctx_in_dim = self.cfg.code_dim * 3 + self.cfg.topo_dim
            self.code_context_head: nn.Module | None = nn.Sequential(
                nn.LayerNorm(ctx_in_dim),
                nn.Dropout(0.30),
                nn.Linear(ctx_in_dim, 128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.code_context_head[-1].weight)
            nn.init.zeros_(self.code_context_head[-1].bias)
            self.code_context_log_temp: nn.Parameter | None = nn.Parameter(torch.zeros(1))
            self.code_context_logit_bias: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            self.code_context_head = None
            self.code_context_log_temp = None
            self.code_context_logit_bias = None

        # Optional decoupled Python AST-24 structural adapter (isolated to Python diffs with distinct code context; zero-init for step-0 parity)
        if self.cfg.enable_code_ast_adapter:
            if not (self.cfg.enable_code_context_adapter and self.cfg.enable_code_direct_adapter):
                raise ValueError(
                    "enable_code_ast_adapter=True requires enable_code_context_adapter=True and enable_code_direct_adapter=True."
                )
            py_ast_in = 24 if self.cfg.enable_code_fe_ast_adapter else self.cfg.code_ast_dim
            self.code_ast_head: nn.Module | None = nn.Sequential(
                nn.LayerNorm(py_ast_in),
                nn.Dropout(0.15),
                nn.Linear(py_ast_in, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.code_ast_head[-1].weight)
            nn.init.zeros_(self.code_ast_head[-1].bias)
            self.code_ast_gate: nn.Module | None = nn.Sequential(
                nn.LayerNorm(py_ast_in + 7),
                nn.Linear(py_ast_in + 7, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            self.code_ast_gate_strength: nn.Parameter | None = nn.Parameter(torch.zeros(1))
            self.code_ast_log_temp: nn.Parameter | None = nn.Parameter(torch.zeros(1))
            self.code_ast_logit_bias: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            self.code_ast_head = None
            self.code_ast_gate = None
            self.code_ast_gate_strength = None
            self.code_ast_log_temp = None
            self.code_ast_logit_bias = None

        # Optional decoupled Frontend/JS/TS structural AST-24 adapter (inside semantic branch; zero-init for step-0 parity)
        if self.cfg.enable_code_fe_ast_adapter:
            if not (self.cfg.enable_code_ast_adapter and self.cfg.enable_code_context_adapter and self.cfg.code_ast_dim >= 48):
                raise ValueError(
                    "enable_code_fe_ast_adapter=True requires enable_code_ast_adapter=True, "
                    "enable_code_context_adapter=True, and code_ast_dim>=48."
                )
            self.code_fe_ast_head: nn.Module | None = nn.Sequential(
                nn.LayerNorm(24),
                nn.Dropout(0.15),
                nn.Linear(24, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.code_fe_ast_head[-1].weight)
            nn.init.zeros_(self.code_fe_ast_head[-1].bias)
        else:
            self.code_fe_ast_head = None

        # Optional Spec/Contract-Aware residual adapters for code & DOM modes (zero-init for step-0 parity)
        if self.cfg.enable_code_spec_adapter:
            if not (self.cfg.enable_code_fe_ast_adapter and self.cfg.code_spec_dim >= 24):
                raise ValueError(
                    "enable_code_spec_adapter=True requires enable_code_fe_ast_adapter=True and code_spec_dim>=24."
                )
            self.code_spec_head: _MonotonicSpecResidualHead | None = _MonotonicSpecResidualHead(scale_base=False)
            self.code_spec_dom_head: _MonotonicSpecResidualHead | None = _MonotonicSpecResidualHead(scale_base=True)
            self.code_spec_log_temp: nn.Parameter | None = nn.Parameter(torch.zeros(1))
            self.code_spec_logit_bias: nn.Parameter | None = nn.Parameter(torch.zeros(1))
            self.code_spec_dom_log_temp: nn.Parameter | None = nn.Parameter(torch.zeros(1))
            self.code_spec_dom_logit_bias: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            self.code_spec_head = None
            self.code_spec_dom_head = None
            self.code_spec_log_temp = None
            self.code_spec_logit_bias = None
            self.code_spec_dom_log_temp = None
            self.code_spec_dom_logit_bias = None

        # Heteroscedastic latent error calibration head
        self.err_head = nn.Sequential(
            nn.LayerNorm(S * 2 + 1),
            nn.Linear(S * 2 + 1, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # TD-MPC2 value head V(z_shared) in (0, 1) + EMA target value head
        self.value_head = nn.Sequential(
            nn.LayerNorm(S),
            nn.Linear(S, S // 2),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(S // 2, 1),
        )
        self.target_value_head = copy.deepcopy(self.value_head)
        for p in self.target_value_head.parameters():
            p.requires_grad_(False)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def update_ema(self, progress: float, *, dom_only: bool = False) -> float:
        p = max(0.0, min(1.0, float(progress)))
        tau = self.cfg.ema_tau_end - 0.5 * (self.cfg.ema_tau_end - self.cfg.ema_tau_start) * (1.0 + math.cos(math.pi * p))
        if dom_only:
            for ps, pt in zip(self.online_enc.dom_branch.parameters(), self.target_enc.dom_branch.parameters()):
                pt.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)
            for ps, pt in zip(self.online_enc.to_shared["dom"].parameters(), self.target_enc.to_shared["dom"].parameters()):
                pt.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)
            return tau
        for ps, pt in zip(self.online_enc.parameters(), self.target_enc.parameters()):
            pt.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)
        for ps, pt in zip(self.value_head.parameters(), self.target_value_head.parameters()):
            pt.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)
        return tau

    def encode_action(
        self,
        act_code: torch.Tensor,
        topo: torch.Tensor,
        *,
        act_hunk_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled = self.act_hunk_pool(act_code, hunk_mask=act_hunk_mask)
        return self.act_enc(torch.cat([pooled, topo], dim=-1))

    def get_temperature(self, event_modality: str = "shared") -> torch.Tensor:
        key = event_modality if event_modality in self.event_log_temps else "shared"
        return torch.exp(self.event_log_temps[key]).clamp(min=0.20, max=10.0)

    @staticmethod
    def _masked_mean_pool(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if x.ndim == 2:
            return x
        if mask is None:
            return x.mean(dim=1)
        m = mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp(min=1.0)
        return (x * m).sum(dim=1) / denom

    def _compute_code_context_features_and_mask(
        self,
        *,
        code: torch.Tensor,
        code_hunk_mask: torch.Tensor | None,
        act_code: torch.Tensor,
        act_hunk_mask: torch.Tensor | None,
        pooled_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.code_direct_pool is not None
        dev, dt = pooled_c.device, pooled_c.dtype
        code_t = code.to(device=dev, dtype=dt)
        act_t = act_code.to(device=dev, dtype=dt)
        ctx_attn = self.code_direct_pool(code_t, hunk_mask=code_hunk_mask)
        ctx_mean = self._masked_mean_pool(code_t, code_hunk_mask)
        act_mean = self._masked_mean_pool(act_t, act_hunk_mask)
        ctx_feat = 0.5 * (ctx_attn + ctx_mean)
        act_feat = 0.5 * (pooled_c + act_mean)
        if ctx_feat.shape[0] == 1 and act_feat.shape[0] > 1:
            ctx_feat = ctx_feat.expand(act_feat.shape[0], -1)
        ctx_diff = act_feat - ctx_feat
        has_ctx_bool = ctx_diff.abs().amax(dim=-1) > 1e-4
        return ctx_feat, act_feat, ctx_diff, has_ctx_bool

    def _has_distinct_code_context(
        self,
        *,
        event_modality: str,
        code: torch.Tensor | None,
        code_hunk_mask: torch.Tensor | None,
        act_code: torch.Tensor,
        act_hunk_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        ev_key = event_modality if event_modality in self.event_heads else "shared"
        if (
            ev_key != "code"
            or self.code_context_head is None
            or self.code_direct_pool is None
            or code is None
        ):
            return None
        pooled_c = self.code_direct_pool(act_code, hunk_mask=act_hunk_mask)
        _, _, _, has_ctx_bool = self._compute_code_context_features_and_mask(
            code=code,
            code_hunk_mask=code_hunk_mask,
            act_code=act_code,
            act_hunk_mask=act_hunk_mask,
            pooled_c=pooled_c,
        )
        return has_ctx_bool

    def _compute_event_logit_terms(
        self,
        *,
        event_modality: str,
        act_code: torch.Tensor,
        topo: torch.Tensor,
        act_hunk_mask: torch.Tensor | None = None,
        code: torch.Tensor | None = None,
        code_hunk_mask: torch.Tensor | None = None,
        code_ast: torch.Tensor | None = None,
        term: torch.Tensor | None = None,
        term_num: torch.Tensor | None = None,
        term_act_num: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        ev_key = event_modality if event_modality in self.event_heads else "shared"
        if ev_key == "code" and self.code_direct_head is not None and self.code_direct_pool is not None:
            pooled_c = self.code_direct_pool(act_code, hunk_mask=act_hunk_mask)
            topo_t = topo.to(device=pooled_c.device, dtype=pooled_c.dtype)
            res_direct = self.code_direct_head(torch.cat([pooled_c, topo_t], dim=-1)).squeeze(-1)
            if self.code_context_head is not None and code is not None:
                ctx_feat, act_feat, ctx_diff, has_ctx_bool = self._compute_code_context_features_and_mask(
                    code=code,
                    code_hunk_mask=code_hunk_mask,
                    act_code=act_code,
                    act_hunk_mask=act_hunk_mask,
                    pooled_c=pooled_c,
                )
                if not bool(has_ctx_bool.any().item()):
                    return res_direct, has_ctx_bool, None, None
                if self.code_ast_head is not None and self.code_ast_gate is not None and code_ast is not None:
                    ast_t = code_ast.to(device=pooled_c.device, dtype=pooled_c.dtype)
                    if ast_t.ndim == 1:
                        ast_t = ast_t.unsqueeze(0)
                    ast_valid = (ast_t[:, 2] > 0.5) | (ast_t[:, 3] > 0.5)
                    # Mixed Python+FE single-diff patches route exclusively to Python AST to preserve independent branch calibration.
                    ast_active = has_ctx_bool & (ast_t[:, 0] > 0.5) & ast_valid
                    sem_active = has_ctx_bool & (ast_t[:, 0] <= 0.5)
                    res = res_direct
                    ev_scale: torch.Tensor | None = None
                    if bool(sem_active.any().item()):
                        ctx_in = torch.cat([ctx_feat, act_feat, ctx_diff, topo_t], dim=-1)
                        res_sem = res_direct + self.code_context_head(ctx_in).squeeze(-1)
                        if self.code_fe_ast_head is not None and ast_t.shape[-1] >= 48:
                            fe_ast_t = ast_t[:, 24:48]
                            fe_ast_active = sem_active & (fe_ast_t[:, 0] > 0.5)
                            if bool(fe_ast_active.any().item()):
                                res_fe_ast = self.code_fe_ast_head(fe_ast_t).squeeze(-1)
                                res_sem = res_sem + torch.where(fe_ast_active, res_fe_ast, torch.zeros_like(res_sem))
                        res = torch.where(sem_active, res_sem, res)
                    if bool(ast_active.any().item()):
                        py_ast_t = ast_t[:, :24] if self.code_fe_ast_head is not None else ast_t
                        gate_in = torch.cat([py_ast_t, topo_t[:, :7]], dim=-1)
                        gs = (
                            torch.tanh(self.code_ast_gate_strength).to(device=pooled_c.device, dtype=pooled_c.dtype)
                            if self.code_ast_gate_strength is not None
                            else 0.0
                        )
                        g_scale = 1.0 - torch.sigmoid(self.code_ast_gate(gate_in)).squeeze(-1) * gs
                        if self.code_fe_ast_head is not None:
                            ev_scale = torch.where(ast_active, g_scale, torch.ones_like(g_scale))
                        res_ast = g_scale * res_direct + self.code_ast_head(py_ast_t).squeeze(-1)
                        res = torch.where(ast_active, res_ast, res)
                    return res, sem_active, ast_active, ev_scale
                ctx_in = torch.cat([ctx_feat, act_feat, ctx_diff, topo_t], dim=-1)
                res_sem = res_direct + self.code_context_head(ctx_in).squeeze(-1)
                res = torch.where(has_ctx_bool, res_sem, res_direct)
                return res, has_ctx_bool, None, None
            return res_direct, None, None, None
        if ev_key == "terminal" and self.term_telemetry_head is not None:
            Bsz, dev, dt = act_code.shape[0], act_code.device, act_code.dtype
            tdim = self.cfg.term_dim
            if act_code.ndim == 3:
                t_a_sem = act_code[:, 0, :tdim]
            else:
                t_a_sem = act_code[:, :tdim]
            if t_a_sem.shape[-1] < tdim:
                pad = torch.zeros((Bsz, tdim - t_a_sem.shape[-1]), device=dev, dtype=dt)
                t_a_sem = torch.cat([t_a_sem, pad], dim=-1)
            t_s0 = term.to(device=dev, dtype=dt) if term is not None else torch.zeros((Bsz, tdim), device=dev, dtype=dt)
            t_sn = (
                term_num.to(device=dev, dtype=dt)
                if term_num is not None
                else torch.zeros((Bsz, self.cfg.term_num_dim), device=dev, dtype=dt)
            )
            t_an = (
                term_act_num.to(device=dev, dtype=dt)
                if term_act_num is not None
                else torch.zeros((Bsz, self.cfg.term_act_num_dim), device=dev, dtype=dt)
            )
            if t_sn.shape[-1] < self.cfg.term_num_dim:
                t_sn = torch.cat([t_sn, torch.zeros((Bsz, self.cfg.term_num_dim - t_sn.shape[-1]), device=dev, dtype=dt)], dim=-1)
            elif t_sn.shape[-1] > self.cfg.term_num_dim:
                t_sn = t_sn[:, : self.cfg.term_num_dim]
            if t_an.shape[-1] < self.cfg.term_act_num_dim:
                t_an = torch.cat([t_an, torch.zeros((Bsz, self.cfg.term_act_num_dim - t_an.shape[-1]), device=dev, dtype=dt)], dim=-1)
            elif t_an.shape[-1] > self.cfg.term_act_num_dim:
                t_an = t_an[:, : self.cfg.term_act_num_dim]
            return self.term_telemetry_head(torch.cat([t_s0, t_a_sem, t_sn, t_an], dim=-1)).squeeze(-1), None, None, None
        return None, None, None, None

    def _compute_event_logit_residual_and_masks(
        self,
        *,
        event_modality: str,
        act_code: torch.Tensor,
        topo: torch.Tensor,
        act_hunk_mask: torch.Tensor | None = None,
        code: torch.Tensor | None = None,
        code_hunk_mask: torch.Tensor | None = None,
        code_ast: torch.Tensor | None = None,
        term: torch.Tensor | None = None,
        term_num: torch.Tensor | None = None,
        term_act_num: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        ev_res, sem_mask, ast_mask, _ = self._compute_event_logit_terms(
            event_modality=event_modality,
            act_code=act_code,
            topo=topo,
            act_hunk_mask=act_hunk_mask,
            code=code,
            code_hunk_mask=code_hunk_mask,
            code_ast=code_ast,
            term=term,
            term_num=term_num,
            term_act_num=term_act_num,
        )
        return ev_res, sem_mask, ast_mask

    def _compute_event_logit_residual_and_ctx_mask(
        self,
        *,
        event_modality: str,
        act_code: torch.Tensor,
        topo: torch.Tensor,
        act_hunk_mask: torch.Tensor | None = None,
        code: torch.Tensor | None = None,
        code_hunk_mask: torch.Tensor | None = None,
        term: torch.Tensor | None = None,
        term_num: torch.Tensor | None = None,
        term_act_num: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        ev_res, sem_mask, _ = self._compute_event_logit_residual_and_masks(
            event_modality=event_modality,
            act_code=act_code,
            topo=topo,
            act_hunk_mask=act_hunk_mask,
            code=code,
            code_hunk_mask=code_hunk_mask,
            term=term,
            term_num=term_num,
            term_act_num=term_act_num,
        )
        return ev_res, sem_mask

    def _compute_event_logit_residual(
        self,
        *,
        event_modality: str,
        act_code: torch.Tensor,
        topo: torch.Tensor,
        act_hunk_mask: torch.Tensor | None = None,
        code: torch.Tensor | None = None,
        code_hunk_mask: torch.Tensor | None = None,
        term: torch.Tensor | None = None,
        term_num: torch.Tensor | None = None,
        term_act_num: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        ev_res, _ = self._compute_event_logit_residual_and_ctx_mask(
            event_modality=event_modality,
            act_code=act_code,
            topo=topo,
            act_hunk_mask=act_hunk_mask,
            code=code,
            code_hunk_mask=code_hunk_mask,
            term=term,
            term_num=term_num,
            term_act_num=term_act_num,
        )
        return ev_res

    @staticmethod
    def _compute_spec_semantic_alignment(
        spec_emb: torch.Tensor | None,
        act_code: torch.Tensor,
        act_hunk_mask: torch.Tensor | None = None,
        code: torch.Tensor | None = None,
        code_hunk_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute `[B, 3]` UniXcoder NL-Code cosine alignment `[cos_mean, cos_max, cos_gain]`."""
        Bsz = int(act_code.shape[0])
        dev, dt = act_code.device, act_code.dtype
        if spec_emb is None:
            return torch.zeros((Bsz, 3), device=dev, dtype=dt)
        s = spec_emb.to(device=dev, dtype=dt)
        if s.ndim == 1:
            s = s.unsqueeze(0)
        elif s.ndim == 3:
            s = s[:, 0, :]
        if s.shape[0] == 1 and Bsz > 1:
            s = s.expand(Bsz, -1)
        sn = F.normalize(s, dim=-1, eps=1e-8)

        if act_code.ndim == 2:
            a_h = act_code.unsqueeze(1)
            a_m = torch.ones((Bsz, 1), device=dev, dtype=torch.bool)
        else:
            a_h = act_code
            a_m = (
                act_hunk_mask.to(device=dev, dtype=torch.bool)
                if act_hunk_mask is not None
                else torch.ones((Bsz, a_h.shape[1]), device=dev, dtype=torch.bool)
            )
        a_mf = a_m.to(dtype=dt).unsqueeze(-1)
        a_mean = (a_h * a_mf).sum(dim=1) / a_mf.sum(dim=1).clamp(min=1.0)
        cos_mean = (sn * F.normalize(a_mean, dim=-1, eps=1e-8)).sum(dim=-1)

        ah_n = F.normalize(a_h, dim=-1, eps=1e-8)
        cos_hunks = (ah_n * sn.unsqueeze(1)).sum(dim=-1)
        cos_hunks = cos_hunks.masked_fill(~a_m, -1.0)
        cos_max = cos_hunks.max(dim=1).values
        cos_max = torch.where(a_m.any(dim=1), cos_max, torch.zeros_like(cos_max))

        if code is not None:
            c = code.to(device=dev, dtype=dt)
            if c.ndim == 2:
                c_h = c.unsqueeze(1)
                c_m = torch.ones((c_h.shape[0], 1), device=dev, dtype=torch.bool)
            else:
                c_h = c
                c_m = (
                    code_hunk_mask.to(device=dev, dtype=torch.bool)
                    if code_hunk_mask is not None
                    else torch.ones((c_h.shape[0], c_h.shape[1]), device=dev, dtype=torch.bool)
                )
            if c_h.shape[0] == 1 and Bsz > 1:
                c_h = c_h.expand(Bsz, -1, -1)
                c_m = c_m.expand(Bsz, -1)
            c_mf = c_m.to(dtype=dt).unsqueeze(-1)
            c_mean = (c_h * c_mf).sum(dim=1) / c_mf.sum(dim=1).clamp(min=1.0)
            cos_starter = (sn * F.normalize(c_mean, dim=-1, eps=1e-8)).sum(dim=-1)
            cos_gain = (cos_mean - cos_starter).clamp(-1.0, 1.0)
        else:
            cos_gain = torch.zeros_like(cos_mean)
        return torch.stack([cos_mean, cos_max, cos_gain], dim=-1)

    def predict_from_latent(
        self,
        z_shared: torch.Tensor,
        act_emb: torch.Tensor,
        *,
        step_idx: int = 0,
        event_modality: str = "shared",
        event_logit_residual: torch.Tensor | None = None,
        event_logit_scale: torch.Tensor | None = None,
        context_active_mask: torch.Tensor | None = None,
        ast_active_mask: torch.Tensor | None = None,
        code_spec: torch.Tensor | None = None,
        spec_sem: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        idx = max(0, min(self.cfg.max_horizon - 1, int(step_idx)))
        s_emb = self.step_emb(torch.tensor(idx, device=z_shared.device, dtype=torch.long)).view(1, -1)
        a_step = act_emb + s_emb.to(dtype=act_emb.dtype)
        za = torch.cat([z_shared, a_step], dim=-1)

        deltas = torch.stack([hd(za) for hd in self.delta_heads], dim=0)  # (M, B, S)
        delta_mean = deltas.mean(dim=0)
        z_hat_next = z_shared + delta_mean
        epi_std = torch.sqrt(((deltas - delta_mean.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0).clamp(min=1e-8))

        z_next_pair = torch.cat([z_hat_next, a_step], dim=-1)
        z_hat_branches = {m: self.next_branch_heads[m](z_next_pair) for m in MODALITIES}

        ev_key = event_modality if event_modality in self.event_heads else "shared"
        ev_in = torch.cat([z_shared, delta_mean, a_step], dim=-1)
        event_logit = self.event_heads[ev_key](ev_in).squeeze(-1)
        if event_logit_scale is not None:
            event_logit = event_logit * event_logit_scale.to(device=event_logit.device, dtype=event_logit.dtype)
        if event_logit_residual is not None:
            event_logit = event_logit + event_logit_residual.to(device=event_logit.device, dtype=event_logit.dtype)
        temp = self.get_temperature(ev_key).to(device=event_logit.device, dtype=event_logit.dtype)
        bias = self.event_logit_bias[ev_key].to(device=event_logit.device, dtype=event_logit.dtype)
        calibrated_logit = (event_logit + bias) / temp
        effective_temp = temp
        if (
            ev_key == "code"
            and context_active_mask is not None
            and self.code_context_log_temp is not None
            and self.code_context_logit_bias is not None
        ):
            m_ctx = context_active_mask.to(device=event_logit.device, dtype=torch.bool)
            if bool(m_ctx.any().item()):
                ctx_t = torch.exp(self.event_log_temps["code"] + self.code_context_log_temp).clamp(min=0.20, max=10.0).to(
                    device=event_logit.device, dtype=event_logit.dtype
                )
                ctx_b = (bias + self.code_context_logit_bias.to(device=event_logit.device, dtype=event_logit.dtype))
                calibrated_logit = torch.where(m_ctx, (event_logit + ctx_b) / ctx_t, calibrated_logit)
                if bool(m_ctx.all().item()):
                    effective_temp = ctx_t
        if (
            ev_key == "code"
            and ast_active_mask is not None
            and self.code_ast_log_temp is not None
            and self.code_ast_logit_bias is not None
        ):
            m_ast = ast_active_mask.to(device=event_logit.device, dtype=torch.bool)
            if bool(m_ast.any().item()):
                ast_t = torch.exp(self.event_log_temps["code"] + self.code_ast_log_temp).clamp(min=0.20, max=10.0).to(
                    device=event_logit.device, dtype=event_logit.dtype
                )
                ast_b = (bias + self.code_ast_logit_bias.to(device=event_logit.device, dtype=event_logit.dtype))
                calibrated_logit = torch.where(m_ast, (event_logit + ast_b) / ast_t, calibrated_logit)
                if bool(m_ast.all().item()):
                    effective_temp = ast_t

        if self.code_spec_head is not None and code_spec is not None and ev_key in ("code", "dom"):
            spec_t = code_spec.to(device=calibrated_logit.device, dtype=calibrated_logit.dtype)
            if spec_t.ndim == 1:
                spec_t = spec_t.unsqueeze(0)
            if spec_t.shape[-1] >= 27:
                x_27 = spec_t[:, :27]
            else:
                if spec_sem is not None:
                    sem_t = spec_sem.to(device=calibrated_logit.device, dtype=calibrated_logit.dtype)
                    if sem_t.ndim == 1:
                        sem_t = sem_t.unsqueeze(0)
                    if sem_t.shape[0] == 1 and spec_t.shape[0] > 1:
                        sem_t = sem_t.expand(spec_t.shape[0], -1)
                else:
                    sem_t = torch.zeros((spec_t.shape[0], 3), device=calibrated_logit.device, dtype=calibrated_logit.dtype)
                x_27 = torch.cat([spec_t[:, :24], sem_t[:, :3]], dim=-1)
            spec_active = x_27[:, 0] > 0.5
            if bool(spec_active.any().item()):
                if ev_key == "code":
                    spec_logit = self.code_spec_head(calibrated_logit, x_27)
                    spec_t_scale = (
                        torch.exp(self.code_spec_log_temp).clamp(min=0.20, max=10.0).to(
                            device=calibrated_logit.device, dtype=calibrated_logit.dtype
                        )
                        if self.code_spec_log_temp is not None
                        else torch.ones((), device=calibrated_logit.device, dtype=calibrated_logit.dtype)
                    )
                    spec_b = (
                        self.code_spec_logit_bias.to(device=calibrated_logit.device, dtype=calibrated_logit.dtype)
                        if self.code_spec_logit_bias is not None
                        else torch.zeros((), device=calibrated_logit.device, dtype=calibrated_logit.dtype)
                    )
                    spec_cal = (spec_logit + spec_b) / spec_t_scale
                    calibrated_logit = torch.where(spec_active, spec_cal, calibrated_logit)
                    if bool(spec_active.all().item()):
                        effective_temp = spec_t_scale
                elif self.code_spec_dom_head is not None:
                    spec_logit = self.code_spec_dom_head(calibrated_logit, x_27)
                    spec_t_scale = (
                        torch.exp(self.code_spec_dom_log_temp).clamp(min=0.20, max=10.0).to(
                            device=calibrated_logit.device, dtype=calibrated_logit.dtype
                        )
                        if self.code_spec_dom_log_temp is not None
                        else torch.ones((), device=calibrated_logit.device, dtype=calibrated_logit.dtype)
                    )
                    spec_b = (
                        self.code_spec_dom_logit_bias.to(device=calibrated_logit.device, dtype=calibrated_logit.dtype)
                        if self.code_spec_dom_logit_bias is not None
                        else torch.zeros((), device=calibrated_logit.device, dtype=calibrated_logit.dtype)
                    )
                    spec_cal = (spec_logit + spec_b) / spec_t_scale
                    calibrated_logit = torch.where(spec_active, spec_cal, calibrated_logit)
                    if bool(spec_active.all().item()):
                        effective_temp = spec_t_scale

        pred_err = F.softplus(self.err_head(torch.cat([za, epi_std.unsqueeze(-1).detach()], dim=-1)).squeeze(-1))
        value_next = torch.sigmoid(self.value_head(z_hat_next).squeeze(-1))

        return {
            "act_emb": a_step,
            "deltas": deltas,
            "delta_hat": delta_mean,
            "z_hat_next": z_hat_next,
            "z_hat_branches": z_hat_branches,
            "epi_std": epi_std,
            "event_logit": event_logit,
            "calibrated_logit": calibrated_logit,
            "event_risk": torch.sigmoid(calibrated_logit),
            "event_temp": effective_temp,
            "pred_err": pred_err,
            "value_next": value_next,
        }

    def predict(
        self,
        *,
        code: torch.Tensor | None = None,
        code_hunk_mask: torch.Tensor | None = None,
        term: torch.Tensor | None = None,
        term_num: torch.Tensor | None = None,
        term_act_num: torch.Tensor | None = None,
        dom: torch.Tensor | None = None,
        vis_patches: torch.Tensor | None = None,
        vis_global: torch.Tensor | None = None,
        act_code: torch.Tensor,
        act_hunk_mask: torch.Tensor | None = None,
        topo: torch.Tensor,
        code_ast: torch.Tensor | None = None,
        code_spec: torch.Tensor | None = None,
        spec_emb: torch.Tensor | None = None,
        step_idx: int = 0,
        event_modality: str = "shared",
        apply_modality_dropout: bool = False,
    ) -> dict[str, Any]:
        no_state_inputs = all(t is None for t in (code, term, dom, vis_patches, vis_global))
        inferred_bsz = int(act_code.shape[0]) if no_state_inputs else None
        z0 = self.online_enc(
            code=code,
            code_hunk_mask=code_hunk_mask,
            term=term,
            dom=dom,
            vis_patches=vis_patches,
            vis_global=vis_global,
            apply_modality_dropout=apply_modality_dropout,
            batch_size=inferred_bsz,
        )
        act_emb = self.encode_action(act_code, topo, act_hunk_mask=act_hunk_mask)
        ev_res, ctx_mask, ast_mask, ev_scale = self._compute_event_logit_terms(
            event_modality=event_modality,
            act_code=act_code,
            topo=topo,
            act_hunk_mask=act_hunk_mask,
            code=code,
            code_hunk_mask=code_hunk_mask,
            code_ast=code_ast,
            term=term,
            term_num=term_num,
            term_act_num=term_act_num,
        )
        spec_sem: torch.Tensor | None = None
        if code_spec is not None and spec_emb is not None and self.code_spec_head is not None:
            spec_sem = self._compute_spec_semantic_alignment(spec_emb, act_code, act_hunk_mask, code, code_hunk_mask)
        step_out = self.predict_from_latent(
            z0["z_shared"],
            act_emb,
            step_idx=step_idx,
            event_modality=event_modality,
            event_logit_residual=ev_res,
            event_logit_scale=ev_scale,
            context_active_mask=ctx_mask,
            ast_active_mask=ast_mask,
            code_spec=code_spec,
            spec_sem=spec_sem,
        )
        step_out["value_cur"] = torch.sigmoid(self.value_head(z0["z_shared"]).squeeze(-1))
        return {**z0, **step_out}

    def rollout(
        self,
        *,
        code_0: torch.Tensor | None = None,
        code_hunk_mask_0: torch.Tensor | None = None,
        term_0: torch.Tensor | None = None,
        term_num_0: torch.Tensor | None = None,
        dom_0: torch.Tensor | None = None,
        vis_patches_0: torch.Tensor | None = None,
        vis_global_0: torch.Tensor | None = None,
        act_codes: list[torch.Tensor],
        topos: list[torch.Tensor],
        act_hunk_masks: list[torch.Tensor | None] | None = None,
        code_asts: list[torch.Tensor | None] | None = None,
        code_specs: list[torch.Tensor | None] | None = None,
        spec_emb: torch.Tensor | None = None,
        term_act_nums: list[torch.Tensor | None] | None = None,
        event_modality: str = "shared",
        detach_between_steps: bool = False,
    ) -> dict[str, Any]:
        """Autoregressive latent pushforward rollout over `H = len(act_codes)` steps (0 browser renders)."""
        if len(act_codes) != len(topos) or len(act_codes) == 0:
            raise ValueError("`act_codes` and `topos` must be non-empty lists of equal length.")
        z0 = self.online_enc(
            code=code_0,
            code_hunk_mask=code_hunk_mask_0,
            term=term_0,
            dom=dom_0,
            vis_patches=vis_patches_0,
            vis_global=vis_global_0,
            apply_modality_dropout=False,
        )
        z_cur = z0["z_shared"]
        steps: list[dict[str, Any]] = []
        masks = act_hunk_masks or [None] * len(act_codes)
        for h, (ac, tp, mk) in enumerate(zip(act_codes, topos, masks)):
            act_emb = self.encode_action(ac, tp, act_hunk_mask=mk)
            tan_h = term_act_nums[h] if term_act_nums is not None and h < len(term_act_nums) else None
            ast_h = code_asts[h] if code_asts is not None and h < len(code_asts) else None
            spec_h = code_specs[h] if code_specs is not None and h < len(code_specs) else None
            ev_res, ctx_mask_h, ast_mask_h, ev_scale_h = self._compute_event_logit_terms(
                event_modality=event_modality,
                act_code=ac,
                topo=tp,
                act_hunk_mask=mk,
                code=code_0,
                code_hunk_mask=code_hunk_mask_0,
                code_ast=ast_h,
                term=term_0 if h == 0 else None,
                term_num=term_num_0 if h == 0 else None,
                term_act_num=tan_h,
            )
            spec_sem_h = (
                self._compute_spec_semantic_alignment(spec_emb, ac, mk, code_0, code_hunk_mask_0)
                if (spec_h is not None and spec_emb is not None and self.code_spec_head is not None)
                else None
            )
            out_h = self.predict_from_latent(
                z_cur,
                act_emb,
                step_idx=h,
                event_modality=event_modality,
                event_logit_residual=ev_res,
                event_logit_scale=ev_scale_h,
                context_active_mask=ctx_mask_h,
                ast_active_mask=ast_mask_h,
                code_spec=spec_h,
                spec_sem=spec_sem_h,
            )
            steps.append(out_h)
            z_cur = out_h["z_hat_next"].detach() if detach_between_steps else out_h["z_hat_next"]

        risks = torch.stack([s["event_risk"] for s in steps], dim=1)  # (B, H)
        values = torch.stack([s["value_next"] for s in steps], dim=1)  # (B, H)
        epis = torch.stack([s["epi_std"] for s in steps], dim=1)  # (B, H)
        return {
            "z0": z0,
            "steps": steps,
            "z_final": z_cur,
            "risk_trajectory": risks,
            "value_trajectory": values,
            "epi_trajectory": epis,
            "plan_score": values[:, -1] - 0.5 * risks.max(dim=1).values - 0.1 * epis.mean(dim=1),
        }

    def compute_loss(
        self,
        *,
        code_0: torch.Tensor | None = None,
        code_hunk_mask_0: torch.Tensor | None = None,
        term_0: torch.Tensor | None = None,
        term_num_0: torch.Tensor | None = None,
        term_act_num: torch.Tensor | None = None,
        dom_0: torch.Tensor | None = None,
        vis_patches_0: torch.Tensor | None = None,
        vis_global_0: torch.Tensor | None = None,
        code_1: torch.Tensor | None = None,
        code_hunk_mask_1: torch.Tensor | None = None,
        term_1: torch.Tensor | None = None,
        dom_1: torch.Tensor | None = None,
        vis_patches_1: torch.Tensor | None = None,
        vis_global_1: torch.Tensor | None = None,
        act_code: torch.Tensor,
        act_hunk_mask: torch.Tensor | None = None,
        topo: torch.Tensor,
        event_label: torch.Tensor,
        reward: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
        step_idx: int = 0,
        event_modality: str = "shared",
        compute_state_loss: bool = True,
        apply_modality_dropout: bool = True,
    ) -> dict[str, Any]:
        out = self.predict(
            code=code_0,
            code_hunk_mask=code_hunk_mask_0,
            term=term_0,
            term_num=term_num_0,
            term_act_num=term_act_num,
            dom=dom_0,
            vis_patches=vis_patches_0,
            vis_global=vis_global_0,
            act_code=act_code,
            act_hunk_mask=act_hunk_mask,
            topo=topo,
            step_idx=step_idx,
            event_modality=event_modality,
            apply_modality_dropout=apply_modality_dropout,
        )
        dev = out["z_shared"].device
        zero_t = torch.tensor(0.0, device=dev, dtype=torch.float32)
        state_loss = zero_t
        delta_loss = zero_t
        branch_loss = zero_t
        cal_loss = zero_t
        td_loss = zero_t

        has_next = any(t is not None for t in (code_1, term_1, dom_1, vis_patches_1, vis_global_1))
        if compute_state_loss and has_next:
            with torch.no_grad():
                z0_tgt = self.target_enc(
                    code=code_0, code_hunk_mask=code_hunk_mask_0,
                    term=term_0, dom=dom_0,
                    vis_patches=vis_patches_0, vis_global=vis_global_0,
                    apply_modality_dropout=False,
                )
                z1_tgt = self.target_enc(
                    code=code_1, code_hunk_mask=code_hunk_mask_1,
                    term=term_1, dom=dom_1,
                    vis_patches=vis_patches_1, vis_global=vis_global_1,
                    apply_modality_dropout=False,
                )
                delta_tgt = z1_tgt["z_shared"] - z0_tgt["z_shared"]

            zh_n = F.normalize(out["z_hat_next"].float(), dim=-1)
            zt_n = F.normalize(z1_tgt["z_shared"].float(), dim=-1)
            state_loss = F.smooth_l1_loss(zh_n, zt_n) + 0.5 * (1.0 - (zh_n * zt_n).sum(dim=-1).mean())

            dh = out["delta_hat"].float()
            dt = delta_tgt.float()
            d_cos = 1.0 - F.cosine_similarity(dh, dt, dim=-1).clamp(-1.0, 1.0).mean()
            delta_loss = 0.5 * d_cos + F.smooth_l1_loss(dh, dt)

            # Supervise only target modalities that are actually present at t+1
            present_next = {
                "code": code_1 is not None,
                "term": term_1 is not None,
                "dom": dom_1 is not None,
                "vis": (vis_patches_1 is not None) or (vis_global_1 is not None),
            }
            b_losses: list[torch.Tensor] = []
            for m, is_pres in present_next.items():
                if is_pres:
                    bh = F.normalize(out["z_hat_branches"][m].float(), dim=-1)
                    bt = F.normalize(z1_tgt[f"z_{m}"].float(), dim=-1)
                    b_losses.append(F.smooth_l1_loss(bh, bt) + 0.5 * (1.0 - (bh * bt).sum(dim=-1).mean()))
            if b_losses:
                branch_loss = torch.stack(b_losses).mean()

            with torch.no_grad():
                actual_err = (zh_n - zt_n).norm(dim=-1)
            cal_loss = F.smooth_l1_loss(out["pred_err"].float(), actual_err)

            if reward is not None:
                with torch.no_grad():
                    v1_tgt = torch.sigmoid(self.target_value_head(z1_tgt["z_shared"]).squeeze(-1)).float()
                    done_f = done.float() if done is not None else torch.ones_like(v1_tgt)
                    td_target = (reward.float() + self.cfg.td_gamma * (1.0 - done_f) * v1_tgt).clamp(0.0, 1.0)
                td_loss = F.smooth_l1_loss(out["value_cur"].float(), td_target)

        event_loss = F.binary_cross_entropy_with_logits(
            out["calibrated_logit"].float(),
            event_label.float().clamp(0.0, 1.0),
        )

        sig_loss = zero_t
        r_eff_raw = 0.0
        r_eff_cen = 0.0
        if self.cfg.use_sigreg:
            s0, st0 = hybrid_sigreg_loss_torch(out["z_shared"], centered_weight=self.cfg.centered_sigreg_weight)
            s1, st1 = hybrid_sigreg_loss_torch(out["z_hat_next"], centered_weight=self.cfg.centered_sigreg_weight)
            sig_loss = 0.5 * (s0 + s1)
            r_eff_raw = 0.5 * (st0["eff_rank_raw"] + st1["eff_rank_raw"])
            r_eff_cen = 0.5 * (st0["eff_rank_centered"] + st1["eff_rank_centered"])

        total = (
            self.cfg.lambda_state * state_loss
            + self.cfg.lambda_delta * delta_loss
            + self.cfg.lambda_branch * branch_loss
            + self.cfg.lambda_event * event_loss
            + self.cfg.lambda_td * td_loss
            + self.cfg.lambda_reg * sig_loss
            + self.cfg.lambda_cal * cal_loss
        )
        return {
            "loss": total,
            "state_loss": float(state_loss.detach().item()),
            "delta_loss": float(delta_loss.detach().item()),
            "branch_loss": float(branch_loss.detach().item()),
            "event_loss": float(event_loss.detach().item()),
            "td_loss": float(td_loss.detach().item()),
            "sigreg_loss": float(sig_loss.detach().item()),
            "cal_loss": float(cal_loss.detach().item()),
            "r_eff_raw": r_eff_raw,
            "r_eff_centered": r_eff_cen,
        }

    def save_checkpoint(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        out = Path(path)
        if out.is_symlink():
            raise ValueError(f"Refusing to write checkpoint through symlink: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(out.parent), prefix=f".{out.name}.", suffix=".tmp")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save({"config": self.cfg.to_dict(), "state_dict": self.state_dict(), "extra": extra or {}}, tmp_path)
            os.replace(tmp_path, out)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["OmniWorldJEPAV3", dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get("config"), dict) or not isinstance(ckpt.get("state_dict"), dict):
            raise ValueError("Invalid OmniWorldJEPAV3 checkpoint schema")
        model = cls(OmniWorldV3Config(**ckpt["config"]))
        sd = dict(ckpt["state_dict"])
        # Backward compatibility: legacy V3.0/V3.0b/V3.0c checkpoints have no event_logit_bias keys (zero bias)
        for name in EVENT_HEAD_NAMES:
            k = f"event_logit_bias.{name}"
            if k not in sd:
                sd[k] = torch.zeros(1, device=map_location)
        model.load_state_dict(sd, strict=True)
        extra = ckpt.get("extra", {})
        return model, extra if isinstance(extra, dict) else {}


class OmniWorldV3BeamPlanner:
    """Zero-browser multi-step Beam-Search MPC planner over `OmniWorldJEPAV3` latent space."""

    def __init__(self, model: OmniWorldJEPAV3, device: torch.device | str = "cpu") -> None:
        self.model = model
        self.device = torch.device(device)

    @staticmethod
    def _to_batch_1(t: torch.Tensor | None, expected_ndim: int, device: torch.device) -> torch.Tensor | None:
        if t is None:
            return None
        x = t.to(device=device)
        if x.ndim == expected_ndim - 1:
            x = x.unsqueeze(0)
        return x

    @torch.no_grad()
    def plan_beam(
        self,
        *,
        candidate_actions: list[dict[str, Any]],
        code_0: torch.Tensor | None = None,
        code_hunk_mask_0: torch.Tensor | None = None,
        term_0: torch.Tensor | None = None,
        term_num_0: torch.Tensor | None = None,
        dom_0: torch.Tensor | None = None,
        vis_patches_0: torch.Tensor | None = None,
        vis_global_0: torch.Tensor | None = None,
        horizon: int = 2,
        beam_width: int = 4,
        allow_repeat: bool = False,
        top_k: int = 5,
        event_modality: str = "shared",
        lambda_epi: float = 0.10,
        use_l1_gate: bool = True,
        spec_text: str = "",
        spec_emb: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        if not candidate_actions:
            return []

        self.model.eval()
        dev = self.device
        requested_horizon = int(horizon)
        H = max(1, min(int(self.model.cfg.max_horizon), requested_horizon))
        B_w = max(1, int(beam_width))
        k_out = max(1, int(top_k))

        # Pre-encode initial state z0 ONCE
        c0 = code_0.to(dev) if code_0 is not None else None
        if c0 is not None and c0.ndim == 1:
            c0 = c0.unsqueeze(0)
        elif c0 is not None and c0.ndim == 2 and c0.shape[0] != 1:
            c0 = c0.unsqueeze(0)
        cm0 = code_hunk_mask_0.to(dev) if code_hunk_mask_0 is not None else None
        if cm0 is not None and cm0.ndim == 1:
            cm0 = cm0.unsqueeze(0)
        t0 = term_0.to(dev) if term_0 is not None else None
        if t0 is not None and t0.ndim == 1:
            t0 = t0.unsqueeze(0)
        tn0 = term_num_0.to(dev) if term_num_0 is not None else None
        if tn0 is not None and tn0.ndim == 1:
            tn0 = tn0.unsqueeze(0)
        d0 = dom_0.to(dev) if dom_0 is not None else None
        if d0 is not None and d0.ndim == 1:
            d0 = d0.unsqueeze(0)
        vp0 = vis_patches_0.to(dev) if vis_patches_0 is not None else None
        if vp0 is not None and vp0.ndim == 2:
            vp0 = vp0.unsqueeze(0)
        vg0 = vis_global_0.to(dev) if vis_global_0 is not None else None
        if vg0 is not None and vg0.ndim == 1:
            vg0 = vg0.unsqueeze(0)

        no_state_inputs = all(t is None for t in (c0, t0, d0, vp0, vg0))
        z0 = self.model.online_enc(
            code=c0,
            code_hunk_mask=cm0,
            term=t0,
            dom=d0,
            vis_patches=vp0,
            vis_global=vg0,
            apply_modality_dropout=False,
            batch_size=1 if no_state_inputs else None,
        )["z_shared"]  # (1, S)

        # Pre-encode candidate action embeddings and orthogonal L1 gates ONCE
        n_cands = len(candidate_actions)
        names: list[str] = []
        diffs: list[str] = []
        patch_keys: list[str] = []
        act_embs: list[torch.Tensor] = []
        ev_res_list: list[torch.Tensor | None] = []
        ev_scale_list: list[torch.Tensor | None] = []
        ctx_mask_list: list[torch.Tensor | None] = []
        ast_mask_list: list[torch.Tensor | None] = []
        spec_list: list[torch.Tensor | None] = []
        spec_sem_list: list[torch.Tensor | None] = []
        l1_gates: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidate_actions):
            names.append(str(cand.get("name") or f"action_{idx}"))
            diff_txt = str(cand.get("diff") or "")
            diffs.append(diff_txt)
            patch_keys.append(diff_txt.strip() if diff_txt.strip() else f"__idx_{idx}")
            ac = cand["act_code"].to(dev)
            if ac.ndim == 1:
                ac = ac.unsqueeze(0)
            elif ac.ndim == 2 and ac.shape[1] == self.model.cfg.code_dim:
                ac = ac.unsqueeze(0)
            am = cand.get("act_hunk_mask")
            if am is not None:
                am = am.to(dev)
                if am.ndim == 1:
                    am = am.unsqueeze(0)
            tp = cand["topo"].to(dev)
            if tp.ndim == 1:
                tp = tp.unsqueeze(0)
            tan = cand.get("term_act_num")
            if tan is not None:
                tan = tan.to(dev)
                if tan.ndim == 1:
                    tan = tan.unsqueeze(0)
            cand_ast = cand.get("code_ast")
            if cand_ast is not None:
                cand_ast = cand_ast.to(dev)
                if cand_ast.ndim == 1:
                    cand_ast = cand_ast.unsqueeze(0)
            elif (
                event_modality == "code"
                and self.model.code_ast_head is not None
                and diff_txt.strip()
            ):
                if self.model.code_fe_ast_head is not None or self.model.cfg.code_ast_dim >= 48:
                    from .spatial_true_jepa import extract_code_delta_ast_telemetry
                    ast_vec = extract_code_delta_ast_telemetry(diff_txt, current_code=str(cand.get("current_code") or ""))
                else:
                    from .spatial_true_jepa import extract_code_ast_telemetry
                    ast_vec = extract_code_ast_telemetry(diff_txt, current_code=str(cand.get("current_code") or ""))
                cand_ast = torch.tensor(ast_vec, dtype=torch.float32, device=dev).unsqueeze(0)
            cand_spec = cand.get("code_spec")
            if cand_spec is not None:
                cand_spec = cand_spec.to(dev)
                if cand_spec.ndim == 1:
                    cand_spec = cand_spec.unsqueeze(0)
            elif (
                event_modality in ("code", "dom")
                and self.model.code_spec_head is not None
                and str(cand.get("spec_text") or spec_text).strip()
            ):
                from .spatial_true_jepa import extract_code_spec_contract_telemetry
                spec_vec = extract_code_spec_contract_telemetry(
                    str(cand.get("spec_text") or spec_text),
                    diff_txt,
                    current_code=str(cand.get("current_code") or ""),
                )
                cand_spec = torch.tensor(spec_vec, dtype=torch.float32, device=dev).unsqueeze(0)
            spec_list.append(cand_spec.squeeze(0) if cand_spec is not None else None)
            cand_spec_emb = cand.get("spec_emb", spec_emb)
            if cand_spec is not None and cand_spec_emb is not None and self.model.code_spec_head is not None:
                c_sem = self.model._compute_spec_semantic_alignment(
                    cand_spec_emb.to(dev), ac, am, c0, cm0
                ).squeeze(0)
            else:
                c_sem = None
            spec_sem_list.append(c_sem)
            act_embs.append(self.model.encode_action(ac, tp, act_hunk_mask=am).squeeze(0))
            # Reuse initial code_0 context across H>=2 steps because intermediate mutated files are not materialized.
            ev_res, cm_cand, am_cand, ev_scale_c = self.model._compute_event_logit_terms(
                event_modality=event_modality,
                act_code=ac,
                topo=tp,
                act_hunk_mask=am,
                code=c0,
                code_hunk_mask=cm0,
                code_ast=cand_ast,
                term=t0,
                term_num=tn0,
                term_act_num=tan,
            )
            ev_res_list.append(ev_res.squeeze(0) if ev_res is not None else None)
            ev_scale_list.append(ev_scale_c.squeeze(0) if ev_scale_c is not None else None)
            ctx_mask_list.append(cm_cand.squeeze(0) if cm_cand is not None else None)
            ast_mask_list.append(am_cand.squeeze(0) if am_cand is not None else None)
            l1_gates.append(evaluate_orthogonal_l1_contract_gate(diff_txt))
        act_bank = torch.stack(act_embs, dim=0)  # (N, S)
        has_ev_res = any(x is not None for x in ev_res_list)
        ev_res_bank = (
            torch.stack([x if x is not None else torch.zeros((), device=dev) for x in ev_res_list], dim=0)
            if has_ev_res
            else None
        )
        has_ev_scale = any(x is not None for x in ev_scale_list)
        ev_scale_bank = (
            torch.stack([x if x is not None else torch.ones((), device=dev) for x in ev_scale_list], dim=0)
            if has_ev_scale
            else None
        )
        has_ctx_mask = any(x is not None for x in ctx_mask_list)
        ctx_mask_bank = (
            torch.stack([x if x is not None else torch.zeros((), dtype=torch.bool, device=dev) for x in ctx_mask_list], dim=0)
            if has_ctx_mask
            else None
        )
        has_ast_mask = any(x is not None for x in ast_mask_list)
        ast_mask_bank = (
            torch.stack([x if x is not None else torch.zeros((), dtype=torch.bool, device=dev) for x in ast_mask_list], dim=0)
            if has_ast_mask
            else None
        )
        has_spec = any(x is not None for x in spec_list)
        spec_dim = int(getattr(self.model.cfg, "code_spec_dim", 24))
        spec_bank = (
            torch.stack([x if x is not None else torch.zeros(spec_dim, device=dev) for x in spec_list], dim=0)
            if has_spec
            else None
        )
        has_spec_sem = any(x is not None for x in spec_sem_list)
        spec_sem_bank = (
            torch.stack([x if x is not None else torch.zeros(3, device=dev) for x in spec_sem_list], dim=0)
            if has_spec_sem
            else None
        )

        # Beam entries hold latent state + cumulative telemetry
        beams: list[dict[str, Any]] = [
            {
                "z": z0.squeeze(0),
                "action_indices": [],
                "used_patch_keys": set(),
                "step_risks": [],
                "step_neural_risks": [],
                "step_values": [],
                "step_epis": [],
                "l1_flags": [],
                "any_hard_block": False,
                "plan_score": 0.0,
            }
        ]

        for step_idx in range(H):
            pairs: list[tuple[int, int]] = []
            for bi, beam in enumerate(beams):
                for ci in range(n_cands):
                    if (not allow_repeat) and (
                        (ci in beam["action_indices"]) or (patch_keys[ci] in beam["used_patch_keys"])
                    ):
                        continue
                    pairs.append((bi, ci))
            if not pairs:
                break

            z_batch = torch.stack([beams[bi]["z"] for bi, _ in pairs], dim=0)
            a_batch = torch.stack([act_bank[ci] for _, ci in pairs], dim=0)
            r_batch = torch.stack([ev_res_bank[ci] for _, ci in pairs], dim=0) if ev_res_bank is not None else None
            s_batch = torch.stack([ev_scale_bank[ci] for _, ci in pairs], dim=0) if ev_scale_bank is not None else None
            cm_batch = torch.stack([ctx_mask_bank[ci] for _, ci in pairs], dim=0) if ctx_mask_bank is not None else None
            am_batch = torch.stack([ast_mask_bank[ci] for _, ci in pairs], dim=0) if ast_mask_bank is not None else None
            sp_batch = torch.stack([spec_bank[ci] for _, ci in pairs], dim=0) if spec_bank is not None else None
            ss_batch = torch.stack([spec_sem_bank[ci] for _, ci in pairs], dim=0) if spec_sem_bank is not None else None
            out = self.model.predict_from_latent(
                z_batch,
                a_batch,
                step_idx=step_idx,
                event_modality=event_modality,
                event_logit_residual=r_batch,
                event_logit_scale=s_batch,
                context_active_mask=cm_batch,
                ast_active_mask=am_batch,
                code_spec=sp_batch,
                spec_sem=ss_batch,
            )
            z_next_all = out["z_hat_next"]
            risks_all = out["event_risk"].detach().cpu().tolist()
            vals_all = out["value_next"].detach().cpu().tolist()
            epis_all = out["epi_std"].detach().cpu().tolist()

            next_beams: list[dict[str, Any]] = []
            for k, (bi, ci) in enumerate(pairs):
                prev = beams[bi]
                nr = float(risks_all[k])
                if use_l1_gate:
                    l1_g = l1_gates[ci]
                    l1_pen = float(l1_g["l1_penalty"])
                    hard_blk = bool(l1_g["hard_block"])
                    comb = 1.0 if hard_blk else min(1.0, max(nr, 0.55 * nr + 0.45 * l1_pen))
                    flags = list(prev["l1_flags"])
                    for fl in l1_g["flags"]:
                        if fl not in flags:
                            flags.append(fl)
                    any_hb = bool(prev["any_hard_block"] or hard_blk)
                else:
                    comb = nr
                    flags = list(prev["l1_flags"])
                    any_hb = False

                s_risks = [*prev["step_risks"], comb]
                s_nrisks = [*prev["step_neural_risks"], nr]
                s_vals = [*prev["step_values"], float(vals_all[k])]
                s_epis = [*prev["step_epis"], float(epis_all[k])]

                max_r = max(s_risks)
                mean_r = sum(s_risks) / len(s_risks)
                mean_e = sum(s_epis) / len(s_epis)
                val_end = s_vals[-1]
                score = (
                    val_end
                    - 0.55 * max_r
                    - 0.15 * mean_r
                    - float(lambda_epi) * mean_e
                    - (2.0 if any_hb else 0.0)
                )
                next_beams.append(
                    {
                        "z": z_next_all[k],
                        "action_indices": [*prev["action_indices"], ci],
                        "used_patch_keys": prev["used_patch_keys"] | {patch_keys[ci]},
                        "step_risks": s_risks,
                        "step_neural_risks": s_nrisks,
                        "step_values": s_vals,
                        "step_epis": s_epis,
                        "l1_flags": flags,
                        "any_hard_block": any_hb,
                        "plan_score": float(score),
                    }
                )

            next_beams.sort(key=lambda item: item["plan_score"], reverse=True)
            beams = next_beams[:B_w]

        results: list[dict[str, Any]] = []
        for beam in beams[:k_out]:
            s_r = beam["step_risks"]
            steps_planned = len(beam["action_indices"])
            results.append(
                {
                    "actions": [names[i] for i in beam["action_indices"]],
                    "action_indices": list(beam["action_indices"]),
                    "steps_planned": steps_planned,
                    "requested_horizon": requested_horizon,
                    "effective_horizon": H,
                    "incomplete": bool(steps_planned < requested_horizon),
                    "plan_score": round(float(beam["plan_score"]), 4),
                    "final_value": round(float(beam["step_values"][-1]), 4) if beam["step_values"] else 0.0,
                    "max_risk": round(float(max(s_r)), 4) if s_r else 0.0,
                    "mean_risk": round(float(sum(s_r) / len(s_r)), 4) if s_r else 0.0,
                    "step_risks": [round(float(x), 4) for x in s_r],
                    "step_neural_risks": [round(float(x), 4) for x in beam["step_neural_risks"]],
                    "step_values": [round(float(x), 4) for x in beam["step_values"]],
                    "step_epis": [round(float(x), 4) for x in beam["step_epis"]],
                    "l1_flags": list(beam["l1_flags"]),
                    "any_hard_block": bool(beam["any_hard_block"]),
                }
            )
        return results
