"""Omni-H-JEPA: Unified 3-Modality Hierarchical Latent World Model with TD-MPC2 Value Head.

Fuses all 3 frozen modality representations into a single unified latent state `z_t in R^{d_model}`:
  - Code modality:     UniXcoder (`768`-dim)
  - Terminal modality: BGE-small (`384`-dim) + optional numeric telemetry
  - Visual modality:   CLIP ViT-B/32 global/pooled spatial (`512`-dim)

Core architectural properties (RTX 4060 Laptop 8 GB friendly, ~12-35M trainable params):
  1. Learned per-modality `[MASK]` tokens + random modality dropout during training so any
     subset of `{Code, Terminal, Visual}` works seamlessly at inference.
  2. Dual-timescale H-JEPA dynamics:
       - Fast 1-step predictor:  `z_hat_{t+1} = z_t + f_fast(z_t, a_t)`
       - Slow macro predictor:   `z_hat_macro = z_t + f_slow(z_t, a_macro)`
  3. Slow EMA Target Encoder (`stop_gradient`) + strict FP32 `SIGReg` anti-collapse.
  4. TD-MPC2 style Temporal-Difference (TD) value head `V(z_t) in (0, 1)` trained via
     Bellman bootstrap `y_t = r_t + gamma * (1 - done_t) * V_target(z_{t+1})` (with optional
     contrastive/ranking auxiliary reward calibration for prototype evaluation).
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .torch_terminal_jepa import RMSNorm, sigreg_loss_torch


@dataclass
class OmniHJEPAConfig:
    code_dim: int = 768
    term_dim: int = 384
    vis_dim: int = 512
    action_dim: int = 768
    d_model: int = 512
    n_heads: int = 8
    n_fusion_layers: int = 2
    n_pred_layers: int = 2
    dropout: float = 0.10
    ema_tau_start: float = 0.990
    ema_tau_end: float = 0.998
    sigreg_weight: float = 0.30
    td_gamma: float = 0.90
    td_loss_weight: float = 1.0
    slow_macro_weight: float = 0.40
    modality_dropout_prob: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _OmniEncoder(nn.Module):
    """Cross-modal Transformer encoder mapping any subset of `{Code, Terminal, Visual}` to `z_t`."""

    def __init__(self, cfg: OmniHJEPAConfig) -> None:
        super().__init__()
        D = cfg.d_model
        self.code_proj = nn.Sequential(nn.LayerNorm(cfg.code_dim), nn.Linear(cfg.code_dim, D), nn.GELU(), nn.Linear(D, D))
        self.term_proj = nn.Sequential(nn.LayerNorm(cfg.term_dim), nn.Linear(cfg.term_dim, D), nn.GELU(), nn.Linear(D, D))
        self.vis_proj = nn.Sequential(nn.LayerNorm(cfg.vis_dim), nn.Linear(cfg.vis_dim, D), nn.GELU(), nn.Linear(D, D))

        # Modality type embeddings + learned [MASK] tokens for missing modalities
        self.mod_type_emb = nn.Parameter(torch.randn(1, 4, D) * 0.02)  # [CLS, CODE, TERM, VIS]
        self.cls_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.mask_code = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.mask_term = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.mask_vis = nn.Parameter(torch.randn(1, 1, D) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=cfg.n_heads,
            dim_feedforward=D * 3,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_fusion_layers)
        self.out_norm = RMSNorm(D)

    def forward(
        self,
        code_emb: torch.Tensor | None = None,
        term_emb: torch.Tensor | None = None,
        vis_emb: torch.Tensor | None = None,
        *,
        code_mask: torch.Tensor | None = None,  # (B,) bool True = present
        term_mask: torch.Tensor | None = None,  # (B,) bool True = present
        vis_mask: torch.Tensor | None = None,   # (B,) bool True = present
    ) -> torch.Tensor:
        ref = next(t for t in (code_emb, term_emb, vis_emb) if t is not None)
        B = ref.shape[0]
        device = ref.device
        dtype = ref.dtype

        if code_emb is None:
            t_code = self.mask_code.to(device=device, dtype=dtype).expand(B, -1, -1)
        else:
            t_code = self.code_proj(code_emb).unsqueeze(1)
            if code_mask is not None:
                m = code_mask.view(B, 1, 1).to(dtype=t_code.dtype)
                t_code = m * t_code + (1.0 - m) * self.mask_code.to(device=device, dtype=t_code.dtype)

        if term_emb is None:
            t_term = self.mask_term.to(device=device, dtype=dtype).expand(B, -1, -1)
        else:
            t_term = self.term_proj(term_emb).unsqueeze(1)
            if term_mask is not None:
                m = term_mask.view(B, 1, 1).to(dtype=t_term.dtype)
                t_term = m * t_term + (1.0 - m) * self.mask_term.to(device=device, dtype=t_term.dtype)

        if vis_emb is None:
            t_vis = self.mask_vis.to(device=device, dtype=dtype).expand(B, -1, -1)
        else:
            t_vis = self.vis_proj(vis_emb).unsqueeze(1)
            if vis_mask is not None:
                m = vis_mask.view(B, 1, 1).to(dtype=t_vis.dtype)
                t_vis = m * t_vis + (1.0 - m) * self.mask_vis.to(device=device, dtype=t_vis.dtype)

        cls_tok = self.cls_token.to(device=device, dtype=t_code.dtype).expand(B, -1, -1)
        seq = torch.cat([cls_tok, t_code, t_term, t_vis], dim=1) + self.mod_type_emb.to(device=device, dtype=t_code.dtype)
        h = self.fusion(seq)
        return self.out_norm(h[:, 0, :])  # (B, D)


class _ResidualPredictor(nn.Module):
    def __init__(self, d_model: int, action_dim: int, n_layers: int, dropout: float) -> None:
        super().__init__()
        self.act_proj = nn.Sequential(nn.LayerNorm(action_dim), nn.Linear(action_dim, d_model), nn.GELU())
        layers: list[nn.Module] = [nn.Linear(d_model * 2, d_model), RMSNorm(d_model), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(max(0, n_layers - 1)):
            layers.extend([nn.Linear(d_model, d_model), RMSNorm(d_model), nn.GELU(), nn.Dropout(dropout)])
        layers.append(nn.Linear(d_model, d_model))
        self.net = nn.Sequential(*layers)
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_cur: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        a = self.act_proj(act_emb)
        return z_cur + self.net(torch.cat([z_cur, a], dim=-1))


class OmniHJEPA(nn.Module):
    """Unified 3-Modality Dual-Timescale H-JEPA + TD-MPC2 Value Head."""

    def __init__(self, cfg: OmniHJEPAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or OmniHJEPAConfig()
        D = self.cfg.d_model

        self.online_enc = _OmniEncoder(self.cfg)
        self.target_enc = copy.deepcopy(self.online_enc)
        for p in self.target_enc.parameters():
            p.requires_grad_(False)

        self.fast_pred = _ResidualPredictor(D, self.cfg.action_dim, self.cfg.n_pred_layers, self.cfg.dropout)
        self.slow_pred = _ResidualPredictor(D, self.cfg.action_dim, self.cfg.n_pred_layers, self.cfg.dropout)

        # TD-MPC2 style value head V(z_t) in (0, 1) representing expected discounted success/cleanliness
        self.value_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(D // 2, 1),
        )
        self.target_value_head = copy.deepcopy(self.value_head)
        for p in self.target_value_head.parameters():
            p.requires_grad_(False)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def update_ema(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        tau = self.cfg.ema_tau_end - 0.5 * (self.cfg.ema_tau_end - self.cfg.ema_tau_start) * (1.0 + math.cos(math.pi * p))
        for ps, pt in zip(self.online_enc.parameters(), self.target_enc.parameters()):
            pt.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)
        for ps, pt in zip(self.value_head.parameters(), self.target_value_head.parameters()):
            pt.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)
        return tau

    def encode(
        self,
        code_emb: torch.Tensor | None = None,
        term_emb: torch.Tensor | None = None,
        vis_emb: torch.Tensor | None = None,
        *,
        code_mask: torch.Tensor | None = None,
        term_mask: torch.Tensor | None = None,
        vis_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.online_enc(
            code_emb, term_emb, vis_emb, code_mask=code_mask, term_mask=term_mask, vis_mask=vis_mask
        )

    def predict_value(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.value_head(z).squeeze(-1))

    def imagine_fast(self, z_cur: torch.Tensor, act_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_next = self.fast_pred(z_cur, act_emb)
        v_next = self.predict_value(z_next)
        return z_next, v_next

    def imagine_slow(self, z_cur: torch.Tensor, macro_act_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_macro = self.slow_pred(z_cur, macro_act_emb)
        v_macro = self.predict_value(z_macro)
        return z_macro, v_macro

    def compute_loss(
        self,
        *,
        code_0: torch.Tensor | None,
        term_0: torch.Tensor | None,
        vis_0: torch.Tensor | None,
        code_1: torch.Tensor | None,
        term_1: torch.Tensor | None,
        vis_1: torch.Tensor | None,
        act_0: torch.Tensor,
        reward_0: torch.Tensor,         # (B,) in [0, 1]
        done_0: torch.Tensor,           # (B,) float 0/1
        code_mask: torch.Tensor | None = None,
        term_mask: torch.Tensor | None = None,
        vis_mask: torch.Tensor | None = None,
        macro_act: torch.Tensor | None = None,
        vis_macro: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Combined H-JEPA latent dynamics + FP32 SIGReg + TD-MPC2 Bellman value loss."""
        z_0 = self.online_enc(code_0, term_0, vis_0, code_mask=code_mask, term_mask=term_mask, vis_mask=vis_mask)
        z_hat_1 = self.fast_pred(z_0, act_0)
        with torch.no_grad():
            z_tgt_1 = self.target_enc(code_1, term_1, vis_1, code_mask=code_mask, term_mask=term_mask, vis_mask=vis_mask)
            v_tgt_1 = torch.sigmoid(self.target_value_head(z_tgt_1).squeeze(-1)).float()
            td_target = (reward_0.float() + self.cfg.td_gamma * (1.0 - done_0.float()) * v_tgt_1).clamp(0.0, 1.0)

        z_h_n = F.normalize(z_hat_1.float(), dim=-1)
        z_t_n = F.normalize(z_tgt_1.float(), dim=-1)
        fast_loss = F.smooth_l1_loss(z_h_n, z_t_n) + 0.5 * (1.0 - (z_h_n * z_t_n).sum(dim=-1).mean())

        # Optional slow macro H-JEPA prediction (e.g., 2-step summary action -> t+2 state)
        slow_loss = torch.tensor(0.0, device=z_0.device, dtype=torch.float32)
        if macro_act is not None and vis_macro is not None:
            z_hat_m = self.slow_pred(z_0, macro_act)
            with torch.no_grad():
                z_tgt_m = self.target_enc(None, None, vis_macro)
            zm_h = F.normalize(z_hat_m.float(), dim=-1)
            zm_t = F.normalize(z_tgt_m.float(), dim=-1)
            slow_loss = F.smooth_l1_loss(zm_h, zm_t) + 0.5 * (1.0 - (zm_h * zm_t).sum(dim=-1).mean())

        # TD value loss (autocast-safe logits BCE + Bellman MSE on both z_0 and imagined z_hat_1)
        v_logit_0 = self.value_head(z_0).squeeze(-1).float()
        v_pred_0 = torch.sigmoid(v_logit_0)
        v_logit_1 = self.value_head(z_hat_1).squeeze(-1).float()
        rew_f = reward_0.float().clamp(0.0, 1.0)
        td_loss = (
            F.mse_loss(v_pred_0, td_target)
            + 0.5 * F.binary_cross_entropy_with_logits(v_logit_0, rew_f)
            + 0.5 * F.binary_cross_entropy_with_logits(v_logit_1, rew_f)
        )

        # FP32 SIGReg anti-collapse on unified latent space
        sig_0, st_0 = sigreg_loss_torch(z_0.float())
        sig_1, st_1 = sigreg_loss_torch(z_hat_1.float())
        sig_loss = 0.5 * (sig_0 + sig_1)
        r_eff = 0.5 * float(st_0.get("eff_rank", 0.0) + st_1.get("eff_rank", 0.0))

        total = (
            fast_loss
            + self.cfg.slow_macro_weight * slow_loss
            + self.cfg.td_loss_weight * td_loss
            + self.cfg.sigreg_weight * sig_loss
        )
        return {
            "loss": total,
            "fast_loss": float(fast_loss.detach().item()),
            "slow_loss": float(slow_loss.detach().item()),
            "td_loss": float(td_loss.detach().item()),
            "sigreg_loss": float(sig_loss.detach().item()),
            "r_eff": r_eff,
        }

    def save_checkpoint(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.cfg.to_dict(), "state_dict": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load_checkpoint(cls, path: Path, map_location: str | torch.device = "cpu") -> tuple["OmniHJEPA", dict[str, Any]]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(OmniHJEPAConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"], strict=True)
        return model, ckpt.get("extra", {})
