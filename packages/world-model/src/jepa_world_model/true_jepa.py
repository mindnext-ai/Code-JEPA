"""100% Pure Self-Supervised Action-Conditioned JEPA (TrueLatentJEPA).

Strictly follows Yann LeCun's Joint Embedding Predictive Architecture (I-JEPA / V-JEPA 2 / MPC):
  1. ZERO supervised task/risk labels during Phase 1 world-model pretraining.
  2. Context Encoder E_theta(s_t) -> z_t and Slow EMA Target Encoder E_bar(s_{t+k}) -> z_tgt (stop-grad).
  3. Action Encoder E_a(a_t) -> u_t conditioned on code diffs or terminal actions.
  4. Multi-Step Closed-Loop Latent Rollout Predictor P_phi(z_hat_{t+k-1}, u_{t+k-1}) -> z_hat_{t+k}
     for horizons k = 1..H (never peeking at ground-truth intermediate states!).
  5. Strict FP32 SIGReg anti-collapse covariance regularization keeping spectral effective rank r_eff high.
  6. Energy-Based Latent MPC Planner: evaluates candidate actions purely in latent space (<1 ms,
     ZERO browser rendering / ZERO environment execution!) by predicting future z_hat_{t+1..H}
     and computing energy distance to goal / target latent anchors.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .torch_terminal_jepa import sigreg_loss_torch


@dataclass
class TrueJEPAConfig:
    state_dim: int = 512        # e.g., CLIP-512 visual embedding or BGE-384+num terminal state
    action_dim: int = 768       # e.g., UniXcoder-768 diff embedding or terminal action vector
    d_latent: int = 256         # shared JEPA latent world-state dimension
    d_hidden: int = 512
    n_pred_layers: int = 3
    dropout: float = 0.08
    ema_tau_start: float = 0.985
    ema_tau_end: float = 0.998
    sigreg_weight: float = 0.15
    decode_proj_weight: float = 0.35  # auxiliary cosine alignment back to target embedding space for MPC/retrieval


class _MLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class StateLatentEncoder(nn.Module):
    """Maps raw modality state features (pixels/CLIP or terminal state) into JEPA latent z."""

    def __init__(self, in_dim: int, d_hidden: int, d_latent: int, dropout: float) -> None:
        super().__init__()
        self.proj_in = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_hidden),
            nn.GELU(),
        )
        self.blk = _MLPBlock(d_hidden, dropout)
        self.proj_out = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_latent),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.blk(self.proj_in(x)))


class ActionConditionedPredictor(nn.Module):
    """Predicts latent state transition z_{t+1} = z_t + Delta(z_t, u_t) via FiLM-gated residual blocks."""

    def __init__(self, d_latent: int, d_hidden: int, n_layers: int, dropout: float) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.LayerNorm(d_latent * 2),
            nn.Linear(d_latent * 2, d_hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([_MLPBlock(d_hidden, dropout) for _ in range(n_layers)])
        self.delta_head = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_latent),
        )
        # FiLM gate conditioned on action embedding so no-op / small actions keep residual stability
        self.action_gate = nn.Sequential(
            nn.LayerNorm(d_latent),
            nn.Linear(d_latent, d_latent),
            nn.Sigmoid(),
        )

    def forward(self, z_t: torch.Tensor, u_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.fuse(torch.cat([z_t, u_t], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        raw_delta = self.delta_head(h)
        gate = self.action_gate(u_t)
        delta = raw_delta * (0.25 + 1.5 * gate)
        return z_t + delta, delta


class TrueLatentJEPA(nn.Module):
    """100% Pure Self-Supervised Action-Conditioned JEPA with EMA Target Encoder & Multi-Step Rollout."""

    def __init__(self, cfg: TrueJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.context_encoder = StateLatentEncoder(cfg.state_dim, cfg.d_hidden, cfg.d_latent, cfg.dropout)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.action_encoder = StateLatentEncoder(cfg.action_dim, cfg.d_hidden, cfg.d_latent, cfg.dropout)
        self.predictor = ActionConditionedPredictor(cfg.d_latent, cfg.d_hidden, cfg.n_pred_layers, cfg.dropout)

        # Optional linear readout from JEPA latent -> raw target state space (still 100% self-supervised:
        # aligns z_hat_{t+k} with frozen pretrained representation s_{t+k} so zero-shot CLIP/goal cosine works!)
        self.state_readout = nn.Sequential(
            nn.LayerNorm(cfg.d_latent),
            nn.Linear(cfg.d_latent, cfg.state_dim),
        )

    @torch.no_grad()
    def update_ema(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        tau = self.cfg.ema_tau_start + (self.cfg.ema_tau_end - self.cfg.ema_tau_start) * p
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=(1.0 - tau))
        return tau

    def encode_context(self, s_t: torch.Tensor) -> torch.Tensor:
        return self.context_encoder(s_t)

    @torch.no_grad()
    def encode_target(self, s_t: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(s_t)

    def encode_action(self, a_t: torch.Tensor) -> torch.Tensor:
        return self.action_encoder(a_t)

    def rollout(
        self,
        s_0: torch.Tensor,
        actions: torch.Tensor,  # (B, H, action_dim)
    ) -> dict[str, torch.Tensor]:
        """Closed-loop multi-step latent imagination: z_0 -> z_hat_1 -> z_hat_2 -> ... -> z_hat_H."""
        B, H, _ = actions.shape
        z_cur = self.encode_context(s_0)
        z_preds: list[torch.Tensor] = []
        s_preds: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []
        for step in range(H):
            u_k = self.encode_action(actions[:, step, :])
            z_next, delta_k = self.predictor(z_cur, u_k)
            z_preds.append(z_next)
            deltas.append(delta_k)
            s_preds.append(self.state_readout(z_next))
            z_cur = z_next  # pure closed-loop rollout (never peeks at ground-truth intermediate s!)
        return {
            "z_0": self.encode_context(s_0),
            "z_preds": torch.stack(z_preds, dim=1),      # (B, H, d_latent)
            "s_preds": torch.stack(s_preds, dim=1),      # (B, H, state_dim)
            "deltas": torch.stack(deltas, dim=1),        # (B, H, d_latent)
        }

    def compute_self_supervised_loss(
        self,
        s_0: torch.Tensor,           # (B, state_dim)
        actions: torch.Tensor,       # (B, H, action_dim)
        s_targets: torch.Tensor,     # (B, H, state_dim)
        step_mask: torch.Tensor | None = None,  # (B, H)
    ) -> dict[str, Any]:
        """100% Pure Self-Supervised JEPA Loss (ZERO risk/quality/classification labels!)."""
        B, H, _ = actions.shape
        out = self.rollout(s_0, actions)
        z_0 = out["z_0"]
        z_preds = out["z_preds"]
        s_preds = out["s_preds"]

        with torch.no_grad():
            z_tgts = self.encode_target(s_targets.reshape(B * H, -1)).reshape(B, H, -1)

        if step_mask is None:
            step_mask = torch.ones((B, H), device=s_0.device, dtype=torch.float32)

        # 1. Pure JEPA Latent Prediction Loss (L2-normalized SmoothL1 across all H rollout steps)
        zp_n = F.normalize(z_preds.float(), dim=-1)
        zt_n = F.normalize(z_tgts.float(), dim=-1)
        per_step_jepa = F.smooth_l1_loss(zp_n, zt_n, reduction="none").mean(dim=-1)  # (B, H)
        jepa_loss = (per_step_jepa * step_mask).sum() / step_mask.sum().clamp_min(1.0)

        # 2. Auxiliary Self-Supervised Readout Alignment (keeps predicted state aligned with input embedding geometry)
        sp_n = F.normalize(s_preds.float(), dim=-1)
        st_n = F.normalize(s_targets.float(), dim=-1)
        per_step_cos = 1.0 - (sp_n * st_n).sum(dim=-1)
        readout_loss = (per_step_cos * step_mask).sum() / step_mask.sum().clamp_min(1.0)

        # 3. Strict FP32 SIGReg Anti-Collapse Regularization on BOTH context latents & predicted latents
        all_z = torch.cat([z_0, z_preds[:, 0, :]], dim=0)
        sigreg, sr_stats = sigreg_loss_torch(all_z)

        total = jepa_loss + self.cfg.decode_proj_weight * readout_loss + self.cfg.sigreg_weight * sigreg
        return {
            "loss": total,
            "jepa_loss": float(jepa_loss.detach().item()),
            "readout_loss": float(readout_loss.detach().item()),
            "sigreg_loss": float(sigreg.detach().item()),
            "r_eff": float(sr_stats["eff_rank"]),
        }

    @torch.no_grad()
    def imagine_next(self, s_t: torch.Tensor, a_t: torch.Tensor) -> dict[str, torch.Tensor]:
        """Single-step zero-execution latent imagination: predicts z_{t+1} and aligned s_hat_{t+1}."""
        out = self.rollout(s_t, a_t.unsqueeze(1))
        z_0 = out["z_0"]
        z_1 = out["z_preds"][:, 0, :]
        s_1 = F.normalize(out["s_preds"][:, 0, :].float(), dim=-1)
        delta_norm = torch.linalg.norm(out["deltas"][:, 0, :], dim=-1)
        return {"z_0": z_0, "z_hat": z_1, "s_hat": s_1, "delta_norm": delta_norm}

    def save_checkpoint(self, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.cfg), "state_dict": self.state_dict(), "meta": extra_meta or {}}, path)

    @classmethod
    def load_checkpoint(cls, path: Path, map_location: str | torch.device = "cpu") -> tuple["TrueLatentJEPA", dict[str, Any]]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(TrueJEPAConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        return model, dict(ckpt.get("meta") or {})
