"""RTX 4060 PyTorch Semantic-Dynamics Terminal Project-State JEPA (Stage 3 `P2` Architecture).

Designed to run inside `.venv-torch` (PyTorch CUDA BF16 on RTX 4060 8 GB):
  1. Frozen pretrained lightweight semantic/code encoder (e.g., `BAAI/bge-small-en-v1.5`, 384-dim FP16)
     produces dense semantic embeddings for code diffs, commit contexts, and terminal state/action snippets.
  2. Context Encoder `E_theta` fuses `(sem_emb, numeric_state_O_t)` into latent `z_t in R^{d_model}`.
  3. Slow EMA Target Encoder `E_bar` (`ema_tau` cosine-scheduled 0.99 -> 0.999, stop-gradient) computes
     stable targets `z_{t+1}^target` to prevent representational collapse.
  4. Causal Transformer Dynamics Predictor `P_phi` (~9M–14M trainable params: 4-layer Pre-LN Transformer)
     predicts future latent state residual `z_hat_{t+1} = z_t + Delta_phi(z_{<=t}, a_{<=t})` over
     multi-step context windows `L >= 1`.
  5. LeWorldModel `SIGReg` isotropic Gaussian regularizer monitors and maximizes spectral effective rank
     `r_eff` across `z_t`, `z_{t+1}`, and latent deltas `Delta z`.
  6. Dual-Head Risk & Counterfactual Critic `E_psi` predicts:
       - `step_risk_logit`: immediate regression / bug-injection / failure risk
       - `future_regress_logit`: forward horizon-3 regression / stall risk
     trained jointly with BCE + counterfactual margin ranking loss.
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


@dataclass
class TerminalJEPAConfig:
    sem_dim: int = 384
    state_num_dim: int = 36
    action_num_dim: int = 20
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    ffn_dim: int = 1536
    max_seq_len: int = 8
    dropout: float = 0.1
    ema_tau_start: float = 0.990
    ema_tau_end: float = 0.999
    lambda_pred: float = 1.0
    lambda_sigreg: float = 0.35
    lambda_delta_sigreg: float = 0.15
    lambda_step_bce: float = 0.8
    lambda_future_bce: float = 0.8
    lambda_rank: float = 1.0
    margin: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class GatedStateEncoder(nn.Module):
    """Fuses pretrained semantic embedding `sem_emb` + numeric dynamics `num_state` into `R^{d_model}`."""

    def __init__(self, sem_dim: int, num_dim: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.sem_proj = nn.Sequential(
            nn.Linear(sem_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        self.num_proj = nn.Sequential(
            nn.Linear(num_dim, d_model // 2),
            RMSNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = RMSNorm(d_model)

    def forward(self, sem: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        hs = self.sem_proj(sem)
        hn = self.num_proj(num)
        fused = self.fuse(torch.cat([hs, hn], dim=-1))
        return self.out_norm(hs + 0.5 * hn + fused)


class ActionEncoder(nn.Module):
    """Fuses action semantic diff embedding + numeric action vector into `R^{d_model}`."""

    def __init__(self, sem_dim: int, action_num_dim: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sem_dim + action_num_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )

    def forward(self, act_sem: torch.Tensor, act_num: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([act_sem, act_num], dim=-1))


def sigreg_loss_torch(
    z: torch.Tensor,
    *,
    alpha_var: float = 1.0,
    alpha_cov: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Isotropic Gaussian SIGReg loss in strict FP32 (autocast disabled) + exact spectral effective rank."""
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        z32 = z.float().reshape(-1, z.shape[-1])
        n, d = z32.shape
        if n < 2 or d < 2:
            zero = z32.sum() * 0.0
            return zero, {"eff_rank": 1.0, "mean_var": 0.0, "offdiag_rms": 0.0}

        mu = z32.mean(dim=0)
        centered = z32 - mu.unsqueeze(0)
        cov = (centered.T @ centered) / float(n - 1)
        diag = torch.diagonal(cov)
        eye = torch.eye(d, device=z32.device, dtype=torch.bool)
        off = cov[~eye]

        loss_mean = (mu * mu).mean()
        loss_var = alpha_var * ((diag - 1.0) ** 2).mean()
        loss_cov = alpha_cov * (off * off).mean()
        loss = loss_mean + loss_var + loss_cov

        with torch.no_grad():
            eigvals = torch.linalg.eigvalsh(cov.float()).clamp(min=0.0)
            tot = eigvals.sum()
            if tot > 1e-12:
                probs = eigvals / tot
                probs = probs[probs > 1e-12]
                eff_rank = float(torch.exp(-(probs * torch.log(probs)).sum()).item())
            else:
                eff_rank = 1.0
            stats = {
                "eff_rank": eff_rank,
                "mean_var": float(diag.mean().item()),
                "offdiag_rms": float(torch.sqrt((off * off).mean() + 1e-12).item()),
            }
        return loss, stats


class TerminalProjectStateJEPA(nn.Module):
    """Causal Transformer Terminal-JEPA (`P2`) with EMA Target Encoder, SIGReg, and Dual Risk Critic."""

    def __init__(self, cfg: TerminalJEPAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TerminalJEPAConfig()
        d = self.cfg.d_model

        self.context_encoder = GatedStateEncoder(self.cfg.sem_dim, self.cfg.state_num_dim, d, self.cfg.dropout)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.action_encoder = ActionEncoder(self.cfg.sem_dim, self.cfg.action_num_dim, d, self.cfg.dropout)
        self.step_fuse = nn.Sequential(
            nn.Linear(d * 2, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, self.cfg.max_seq_len, d) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.ffn_dim,
            dropout=self.cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.predictor_transformer = nn.TransformerEncoder(
            enc_layer, num_layers=self.cfg.n_layers, enable_nested_tensor=False
        )
        self.predictor_head = nn.Sequential(
            RMSNorm(d),
            nn.Linear(d, d),
        )
        # Initialize residual delta output small for stable JEPA startup
        nn.init.normal_(self.predictor_head[-1].weight, std=0.02)
        nn.init.zeros_(self.predictor_head[-1].bias)

        # Dual Risk & Counterfactual Critic on (z_t, z_hat, norm_delta, act_emb)
        self.critic_trunk = nn.Sequential(
            nn.Linear(d * 4, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d // 2),
            RMSNorm(d // 2),
            nn.SiLU(),
        )
        self.step_risk_head = nn.Linear(d // 2, 1)
        self.future_regress_head = nn.Linear(d // 2, 1)

        # Running feature scalers (saved in state_dict)
        self.register_buffer("state_num_mean", torch.zeros(self.cfg.state_num_dim))
        self.register_buffer("state_num_std", torch.ones(self.cfg.state_num_dim))
        self.register_buffer("action_num_mean", torch.zeros(self.cfg.action_num_dim))
        self.register_buffer("action_num_std", torch.ones(self.cfg.action_num_dim))

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_scalers(
        self,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
    ) -> None:
        self.state_num_mean.copy_(state_mean)
        self.state_num_std.copy_(torch.where(state_std > 1e-6, state_std, torch.ones_like(state_std)))
        self.action_num_mean.copy_(action_mean)
        self.action_num_std.copy_(torch.where(action_std > 1e-6, action_std, torch.ones_like(action_std)))

    @torch.no_grad()
    def update_ema(self, progress: float) -> float:
        """Cosine-scheduled EMA update from `context_encoder` -> `target_encoder`."""
        p = max(0.0, min(1.0, float(progress)))
        tau = self.cfg.ema_tau_end - 0.5 * (self.cfg.ema_tau_end - self.cfg.ema_tau_start) * (1.0 + math.cos(math.pi * p))
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=(1.0 - tau))
        return tau

    def _norm_state_num(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.state_num_mean) / self.state_num_std

    def _norm_action_num(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.action_num_mean) / self.action_num_std

    def forward_sequence(
        self,
        s_sem: torch.Tensor,         # (B, L, sem_dim)
        s_num: torch.Tensor,         # (B, L, state_num_dim)
        a_sem: torch.Tensor,         # (B, L, sem_dim)
        a_num: torch.Tensor,         # (B, L, action_num_dim)
        s_next_sem: torch.Tensor | None = None,  # (B, L, sem_dim)
        s_next_num: torch.Tensor | None = None,  # (B, L, state_num_dim)
        detach_critic_trunk: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, L, _ = s_sem.shape
        if L > self.cfg.max_seq_len:
            s_sem = s_sem[:, -self.cfg.max_seq_len :]
            s_num = s_num[:, -self.cfg.max_seq_len :]
            a_sem = a_sem[:, -self.cfg.max_seq_len :]
            a_num = a_num[:, -self.cfg.max_seq_len :]
            if s_next_sem is not None and s_next_num is not None:
                s_next_sem = s_next_sem[:, -self.cfg.max_seq_len :]
                s_next_num = s_next_num[:, -self.cfg.max_seq_len :]
            L = self.cfg.max_seq_len

        sn = self._norm_state_num(s_num)
        an = self._norm_action_num(a_num)
        z_t = self.context_encoder(s_sem, sn)
        a_emb = self.action_encoder(a_sem, an)

        tokens = self.step_fuse(torch.cat([z_t, a_emb], dim=-1)) + self.pos_emb[:, :L, :]
        causal_mask = torch.triu(torch.ones((L, L), device=tokens.device, dtype=torch.bool), diagonal=1)
        pred_h = self.predictor_transformer(tokens, mask=causal_mask)
        delta_hat = self.predictor_head(pred_h)
        z_hat = z_t + delta_hat

        z_t_c = z_t.detach() if detach_critic_trunk else z_t
        z_hat_c = z_hat.detach() if detach_critic_trunk else z_hat
        a_emb_c = a_emb.detach() if detach_critic_trunk else a_emb
        delta_c = z_hat_c - z_t_c
        delta_rms = torch.sqrt(delta_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        critic_in = torch.cat([z_t_c, z_hat_c, delta_c / delta_rms, a_emb_c], dim=-1)
        c_h = self.critic_trunk(critic_in)
        step_logits = self.step_risk_head(c_h).squeeze(-1)
        future_logits = self.future_regress_head(c_h).squeeze(-1)

        out: dict[str, torch.Tensor] = {
            "z_t": z_t,
            "z_hat": z_hat,
            "delta_hat": delta_hat,
            "step_logits": step_logits,
            "future_logits": future_logits,
        }
        if s_next_sem is not None and s_next_num is not None:
            snn = self._norm_state_num(s_next_num)
            out["z_next_online"] = self.context_encoder(s_next_sem, snn)
            with torch.no_grad():
                out["z_next_target"] = self.target_encoder(s_next_sem, snn)
        return out

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        use_future_head: bool = True,
        detach_critic_trunk: bool = False,
        pos_weight_step: float = 1.0,
        pos_weight_future: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.forward_sequence(
            batch["s_sem"],
            batch["s_num"],
            batch["a_sem"],
            batch["a_num"],
            batch["s_next_sem"],
            batch["s_next_num"],
            detach_critic_trunk=detach_critic_trunk,
        )
        z_t = out["z_t"]
        z_hat = out["z_hat"]
        z_tgt = out["z_next_target"]
        z_next_on = out["z_next_online"]

        # 1. JEPA latent prediction loss against stop-grad EMA target encoder
        loss_pred = F.smooth_l1_loss(z_hat.float(), z_tgt.float())
        with torch.no_grad():
            pred_mse = float(F.mse_loss(z_hat.float(), z_tgt.float()).item())
            id_mse = float(F.mse_loss(z_t.float(), z_tgt.float()).item())

        # 2. SIGReg on context latents + latent deltas
        z_flat = torch.cat([z_t.reshape(-1, z_t.shape[-1]), z_next_on.reshape(-1, z_next_on.shape[-1])], dim=0)
        loss_sig, sig_stats = sigreg_loss_torch(z_flat)
        delta_true = (z_next_on - z_t).reshape(-1, z_t.shape[-1])
        loss_dsig, dsig_stats = sigreg_loss_torch(delta_true)

        # 3. Last-step risk BCE losses (with class-imbalance pos_weight support)
        step_logits_last = out["step_logits"][:, -1].float()
        y_step = batch["y_step"].float()
        pw_s = torch.tensor([pos_weight_step], device=step_logits_last.device, dtype=torch.float32)
        loss_step_bce = F.binary_cross_entropy_with_logits(step_logits_last, y_step, pos_weight=pw_s)

        if use_future_head and "y_future" in batch:
            fut_logits_last = out["future_logits"][:, -1].float()
            y_fut = batch["y_future"].float()
            pw_f = torch.tensor([pos_weight_future], device=fut_logits_last.device, dtype=torch.float32)
            loss_fut_bce = F.binary_cross_entropy_with_logits(fut_logits_last, y_fut, pos_weight=pw_f)
        else:
            loss_fut_bce = step_logits_last.sum() * 0.0

        # 4. Optional counterfactual pair margin ranking (good fix vs reverse bug injection)
        loss_rank = step_logits_last.sum() * 0.0
        if "pair_mask" in batch and batch["pair_mask"].any():
            probs = torch.sigmoid(step_logits_last)
            pos_idx = (y_step < 0.5) & batch["pair_mask"]
            neg_idx = (y_step > 0.5) & batch["pair_mask"]
            if pos_idx.any() and neg_idx.any():
                # Compare every risk-0 and risk-1 pair in batch (robust margin ranking)
                p_good = probs[pos_idx]
                p_bad = probs[neg_idx]
                k = min(p_good.shape[0], p_bad.shape[0])
                margin_viol = F.relu(self.cfg.margin + p_good[:k] - p_bad[:k])
                loss_rank = margin_viol.mean()

        total = (
            self.cfg.lambda_pred * loss_pred
            + self.cfg.lambda_sigreg * loss_sig
            + self.cfg.lambda_delta_sigreg * loss_dsig
            + self.cfg.lambda_step_bce * loss_step_bce
            + (self.cfg.lambda_future_bce * loss_fut_bce if use_future_head else 0.0)
            + self.cfg.lambda_rank * loss_rank
        )
        metrics = {
            "total_loss": float(total.item()),
            "loss_pred": float(loss_pred.item()),
            "pred_mse": pred_mse,
            "id_mse": id_mse,
            "mse_gain_pct": round(100.0 * (1.0 - pred_mse / max(id_mse, 1e-8)), 2),
            "loss_sigreg": float(loss_sig.item()),
            "loss_step_bce": float(loss_step_bce.item()),
            "loss_fut_bce": float(loss_fut_bce.item()),
            "loss_rank": float(loss_rank.item()),
            "eff_rank": round(sig_stats["eff_rank"], 3),
            "delta_eff_rank": round(dsig_stats["eff_rank"], 3),
        }
        return total, metrics

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.cfg.to_dict(),
                "state_dict": self.state_dict(),
                "extra_meta": extra_meta or {},
            },
            out,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, map_location: str | torch.device = "cpu") -> tuple[TerminalProjectStateJEPA, dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get("config"), dict) or not isinstance(ckpt.get("state_dict"), dict):
            raise ValueError("Invalid TerminalProjectStateJEPA checkpoint schema")
        cfg = TerminalJEPAConfig(**ckpt["config"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        extra = ckpt.get("extra_meta") or {}
        return model, dict(extra) if isinstance(extra, dict) else {}
