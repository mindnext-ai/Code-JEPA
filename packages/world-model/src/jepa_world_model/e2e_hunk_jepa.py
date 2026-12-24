"""Code-JEPA V3: End-to-End Unfrozen UniXcoder Top-Layers + Token Attention Pooling + JEPA SIGReg.

Directly solves the 1-Token Same-Size Semantic Bug bottleneck discovered in V1/V2:
  - Unfreezes the top `unfreeze_layers` (default 3) Transformer blocks of `microsoft/unixcoder-base`
    so self-attention learns to attend directly to boundary operators (`<=`/`<`, `>=`/`>`, `==`/`!=`,
    `and`/`or`, `+1`/`-1`, `None`/`not None`, `True`/`False`) in the context of surrounding code.
  - Replaces dilution-prone Mean Pooling with Learned Multi-Head Token Attention Pooling so a single
    wrong operator inside a 192-token hunk commands high attention weight.
  - Pairs JEPA latent prediction (`z_hat = z_ctx + P_phi(z_ctx, z_diff)` against EMA target + FP32
    `SIGReg`) with Paired Contrastive Logit-Margin loss on strictly symmetric same-size 1-token pairs.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .torch_terminal_jepa import RMSNorm, sigreg_loss_torch


@dataclass
class E2EHunkJEPAConfig:
    encoder_name: str = "microsoft/unixcoder-base"
    unfreeze_layers: int = 3
    d_model: int = 512
    dropout: float = 0.15
    ema_tau_start: float = 0.990
    ema_tau_end: float = 0.998
    lambda_jepa: float = 0.5
    lambda_sigreg: float = 1.0
    lambda_bce: float = 0.8
    lambda_pair: float = 2.0
    margin: float = 0.8
    local_files_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_offline_forced(local_files_only: bool) -> bool:
    return bool(
        local_files_only
        or os.environ.get("HF_HUB_OFFLINE") == "1"
        or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    )


class TokenAttentionPool(nn.Module):
    """Learned gated attention pooling over token sequence (focuses directly on edited operators)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.attn(hidden).squeeze(-1).float()  # (B, T)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1)  # (B, T)
        pooled = torch.bmm(weights.unsqueeze(1), hidden.float()).squeeze(1)  # (B, D)
        return pooled, weights


class EndToEndHunkJEPA(nn.Module):
    """End-to-End Unfrozen-UniXcoder Hunk-JEPA V3 for Microscopic 1-Token Semantic Defect Detection."""

    def __init__(self, cfg: E2EHunkJEPAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or E2EHunkJEPAConfig()
        if _is_offline_forced(self.cfg.local_files_only):
            self.encoder = AutoModel.from_pretrained(self.cfg.encoder_name, local_files_only=True)
        else:
            try:
                self.encoder = AutoModel.from_pretrained(self.cfg.encoder_name, local_files_only=True)
            except Exception:
                self.encoder = AutoModel.from_pretrained(self.cfg.encoder_name)

        # Freeze entire backbone first, then selectively unfreeze top N Transformer layers
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        layers = self.encoder.encoder.layer
        n_layers = len(layers)
        k = max(0, min(self.cfg.unfreeze_layers, n_layers))
        if k > 0:
            for blk in layers[n_layers - k :]:
                for p in blk.parameters():
                    p.requires_grad_(True)

        enc_dim = int(self.encoder.config.hidden_size)
        d = self.cfg.d_model

        self.token_pool = TokenAttentionPool(enc_dim)
        self.proj_online = nn.Sequential(
            nn.Linear(enc_dim * 2, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
            RMSNorm(d),
        )
        self.proj_target = copy.deepcopy(self.proj_online)
        for p in self.proj_target.parameters():
            p.requires_grad_(False)

        self.predictor = nn.Sequential(
            nn.Linear(d, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )
        nn.init.normal_(self.predictor[-1].weight, std=0.02)
        nn.init.zeros_(self.predictor[-1].bias)

        self.risk_head = nn.Sequential(
            nn.Linear(d * 2, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d // 2),
            RMSNorm(d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def update_ema(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        tau = self.cfg.ema_tau_end - 0.5 * (self.cfg.ema_tau_end - self.cfg.ema_tau_start) * (1.0 + math.cos(math.pi * p))
        for pc, pt in zip(self.proj_online.parameters(), self.proj_target.parameters()):
            pt.data.mul_(tau).add_(pc.data, alpha=(1.0 - tau))
        return tau

    def encode_hunk(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state  # (B, T, 768)
        attn_vec, attn_w = self.token_pool(h, attention_mask)
        mask_f = attention_mask.unsqueeze(-1).float()
        mean_vec = (h.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        combined = torch.cat([attn_vec, mean_vec], dim=-1)  # (B, 1536)

        z = self.proj_online(combined)
        with torch.no_grad():
            z_tgt = self.proj_target(combined.detach())
        z_hat = z + self.predictor(z)
        logit = self.risk_head(torch.cat([z, z_hat - z], dim=-1)).squeeze(-1)
        return {
            "z": z,
            "z_hat": z_hat,
            "z_tgt": z_tgt,
            "logit": logit,
            "attn_w": attn_w,
        }

    def compute_paired_loss(
        self,
        good_ids: torch.Tensor,
        good_mask: torch.Tensor,
        bad_ids: torch.Tensor,
        bad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        og = self.encode_hunk(good_ids, good_mask)
        ob = self.encode_hunk(bad_ids, bad_mask)

        # 1. Self-supervised JEPA prediction + FP32 SIGReg across good+bad latents
        z_all = torch.cat([og["z"], ob["z"]], dim=0)
        z_hat_all = torch.cat([og["z_hat"], ob["z_hat"]], dim=0)
        z_tgt_all = torch.cat([og["z_tgt"], ob["z_tgt"]], dim=0)
        loss_jepa = F.smooth_l1_loss(z_hat_all.float(), z_tgt_all.float())
        loss_sig, sig_s = sigreg_loss_torch(z_all)

        # 2. Balanced BCE + Sharp Paired Contrastive Logit-Margin Loss!
        lg = og["logit"].float()
        lb = ob["logit"].float()
        loss_bce = 0.5 * (
            F.binary_cross_entropy_with_logits(lg, torch.zeros_like(lg))
            + F.binary_cross_entropy_with_logits(lb, torch.ones_like(lb))
        )
        # Pairwise softplus margin encourages lb - lg >= margin directly on exact same-size pairs!
        loss_pair = F.softplus(self.cfg.margin - (lb - lg)).mean()

        total = (
            self.cfg.lambda_jepa * loss_jepa
            + self.cfg.lambda_sigreg * loss_sig
            + self.cfg.lambda_bce * loss_bce
            + self.cfg.lambda_pair * loss_pair
        )
        with torch.no_grad():
            pair_acc = float((lb > lg).float().mean().item())
        return total, {
            "total_loss": float(total.item()),
            "loss_pair": float(loss_pair.item()),
            "loss_bce": float(loss_bce.item()),
            "batch_pair_acc": round(pair_acc, 4),
            "eff_rank": round(sig_s["eff_rank"], 2),
        }

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Save ONLY trainable parameters + proj_target (keeps checkpoint compact ~110 MB!)
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        save_sd = {
            k: v.cpu()
            for k, v in self.state_dict().items()
            if (k in trainable_names or k.startswith("proj_target."))
        }
        torch.save(
            {"config": self.cfg.to_dict(), "trainable_state_dict": save_sd, "extra_meta": extra_meta or {}},
            out,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple[EndToEndHunkJEPA, dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get("config"), dict) or not isinstance(ckpt.get("trainable_state_dict"), dict):
            raise ValueError("Invalid EndToEndHunkJEPA checkpoint schema")
        model = cls(E2EHunkJEPAConfig(**ckpt["config"]))
        missing, unexpected = model.load_state_dict(ckpt["trainable_state_dict"], strict=False)
        _ = (missing, unexpected)
        extra = ckpt.get("extra_meta") or {}
        return model, dict(extra) if isinstance(extra, dict) else {}


def load_unixcoder_tokenizer(model_name: str = "microsoft/unixcoder-base", *, local_files_only: bool = False):
    if _is_offline_forced(local_files_only):
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name)
