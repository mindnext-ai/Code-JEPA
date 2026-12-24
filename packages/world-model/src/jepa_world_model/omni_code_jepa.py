"""Code-JEPA V4: Multi-Head, Multi-Domain Neural Code & Infra World Model (RTX 4060).

Upgrades single-scalar regression scoring into a 5-Head Diagnostic Radar:
  - Head 0 (`logic_regression`): general logic bug / boundary / regression risk
  - Head 1 (`security_vuln`): security vulnerability injection (auth, XSS, SQLi, traversal, escape, secrets)
  - Head 2 (`perf_resource`): concurrency / memory / lock / timeout / resource leak risk
  - Head 3 (`breaking_api_infra`): breaking API signature / export / Dockerfile / CI YAML / config breakage
  - Head 4 (`benign_refactor`): safe refactoring / simplification / typing / cleanup confidence (anti-false-positive!)

Uses a shared UniXcoder-768 + 20-dim zero-leakage code-feature JEPA Latent Trunk with
FP32 SIGReg covariance regularization (preventing representation collapse) and a
next-state latent delta predictor.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .torch_terminal_jepa import sigreg_loss_torch

OMNI_HEAD_NAMES: tuple[str, ...] = (
    "logic_regression",
    "security_vuln",
    "perf_resource",
    "breaking_api_infra",
    "benign_refactor",
)
OMNI_NUM_DIM: int = 20

_INFRA_FILE_RE = re.compile(r"(dockerfile|docker-compose|\.ya?ml$|\.toml$|\.sql$|\.conf$|\.ini$)", re.IGNORECASE)
_SEC_CODE_RE = re.compile(
    r"\b(auth|token|secret|password|passwd|csrf|xss|escape|sanitize|quote|sql|query|execute|eval|exec|pickle|"
    r"permission|forbidden|unauthorized|verify|signature|hmac|jwt|cookie|header|redirect|origin|cors|traversal|resolve|realpath)\b",
    re.IGNORECASE,
)
_PERF_CODE_RE = re.compile(
    r"\b(lock|mutex|rwmutex|unlock|defer|acquire|release|semaphore|atomic|async|await|timeout|cancel|abort|"
    r"close|dispose|free|malloc|cache|pool|buffer|stream|flush|memory|gc|thread|goroutine|channel|select)\b",
    re.IGNORECASE,
)
_API_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:pub\s+)?(?:async\s+)?(?:def|class|func|fn|function|interface|type|struct|enum|const)\s+\w+",
    re.IGNORECASE,
)


def compute_omni_numeric_features(
    base_16: list[float] | np.ndarray,
    diff_text: str,
    files: list[str],
    has_test: bool,
) -> np.ndarray:
    """Build 20-dim strictly code-derived numeric features (ZERO commit-message metadata leakage)."""
    out = np.zeros(OMNI_NUM_DIM, dtype=np.float32)
    b = np.asarray(base_16, dtype=np.float32).ravel()
    out[: min(16, len(b))] = b[: min(16, len(b))]
    out[16] = 1.0 if has_test else 0.0
    out[17] = 1.0 if any(_INFRA_FILE_RE.search(f) for f in files) else 0.0

    # Signed net delta of security-guard / resource-guard / public-API lines in +/- hunks
    sec_add = sec_del = perf_add = perf_del = api_add = api_del = 0
    for ln in diff_text.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            body = ln[1:]
            if _SEC_CODE_RE.search(body):
                sec_add += 1
            if _PERF_CODE_RE.search(body):
                perf_add += 1
            if _API_DEF_RE.match(body):
                api_add += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            body = ln[1:]
            if _SEC_CODE_RE.search(body):
                sec_del += 1
            if _PERF_CODE_RE.search(body):
                perf_del += 1
            if _API_DEF_RE.match(body):
                api_del += 1
    out[18] = float(np.tanh((sec_del - sec_add) / 3.0))  # >0 means net removal of security tokens
    out[19] = float(np.tanh((perf_del - perf_add + 0.5 * (api_del - api_add)) / 3.0))
    return out


@dataclass
class OmniCodeJEPAConfig:
    sem_dim: int = 768
    num_dim: int = OMNI_NUM_DIM
    d_model: int = 512
    d_latent: int = 256
    n_blocks: int = 3
    dropout: float = 0.12
    n_heads_out: int = len(OMNI_HEAD_NAMES)
    sigreg_weight: float = 0.05


class _ResBlock(nn.Module):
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


class OmniCodeJEPAV4(nn.Module):
    """5-Head Multi-Domain Code & Infra JEPA World Model."""

    def __init__(self, cfg: OmniCodeJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.sem_proj = nn.Sequential(
            nn.LayerNorm(cfg.sem_dim),
            nn.Linear(cfg.sem_dim, cfg.d_model),
            nn.GELU(),
        )
        self.num_proj = nn.Sequential(
            nn.LayerNorm(cfg.num_dim),
            nn.Linear(cfg.num_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(cfg.d_model + 128, cfg.d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([_ResBlock(cfg.d_model, cfg.dropout) for _ in range(cfg.n_blocks)])
        self.norm_out = nn.LayerNorm(cfg.d_model)
        self.latent_proj = nn.Linear(cfg.d_model, cfg.d_latent)

        # JEPA latent transition delta predictor (predicts normalized next-state shift)
        self.delta_predictor = nn.Sequential(
            nn.Linear(cfg.d_latent, cfg.d_latent),
            nn.GELU(),
            nn.Linear(cfg.d_latent, cfg.d_latent),
        )

        # 5 independent specialized heads (each gets latent + numeric skip for sharp calibration)
        head_in = cfg.d_latent + 128
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(head_in),
                    nn.Linear(head_in, 160),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(160, 1),
                )
                for _ in range(cfg.n_heads_out)
            ]
        )

    def forward(self, sem_emb: torch.Tensor, num_feat: torch.Tensor) -> dict[str, torch.Tensor]:
        hs = self.sem_proj(sem_emb)
        hn = self.num_proj(num_feat)
        h = self.fuse(torch.cat([hs, hn], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_out(h)
        z = self.latent_proj(h)
        delta_hat = self.delta_predictor(z)
        h_in = torch.cat([z, hn], dim=-1)
        logits = torch.cat([hd(h_in) for hd in self.heads], dim=-1)  # (B, 5)
        return {
            "z": z,
            "delta_hat": delta_hat,
            "logits": logits,
        }

    def compute_loss(
        self,
        sem_emb: torch.Tensor,
        num_feat: torch.Tensor,
        targets: torch.Tensor,
        masks: torch.Tensor,
        pos_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.forward(sem_emb, num_feat)
        logits = out["logits"]
        per_elem = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=pos_weights,
            reduction="none",
        )
        masked_loss = (per_elem * masks).sum() / masks.sum().clamp_min(1.0)
        sigreg, sr_stats = sigreg_loss_torch(out["z"])
        total = masked_loss + self.cfg.sigreg_weight * sigreg
        return {
            "loss": total,
            "bce_loss": masked_loss.detach(),
            "sigreg_loss": sigreg.detach(),
            "r_eff": float(sr_stats["eff_rank"]),
            "logits": logits.detach(),
        }

    def save_checkpoint(self, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.cfg),
                "state_dict": self.state_dict(),
                "head_names": list(OMNI_HEAD_NAMES),
                "meta": extra_meta or {},
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: Path, map_location: str | torch.device = "cpu") -> tuple["OmniCodeJEPAV4", dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get("config"), dict) or not isinstance(ckpt.get("state_dict"), dict):
            raise ValueError("Invalid OmniCodeJEPAV4 checkpoint schema")
        cfg = OmniCodeJEPAConfig(**ckpt["config"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        meta = ckpt.get("meta") or {}
        return model, dict(meta) if isinstance(meta, dict) else {}
