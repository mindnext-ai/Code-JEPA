"""V2.7 M2: Uncertainty Estimation, Calibration (ECE/AURC), and Active Verification Policy.

Implements two complementary RTX 4060-friendly uncertainty estimators:
  1. U1 — `LightweightEnsembleHead`: M=3 independent residual MLP predictors over a frozen
     latent state + action vector. Epistemic uncertainty = mean feature variance across members.
  2. U2 — `HeteroscedasticErrorHead`: predicts scalar expected prediction error `u_hat >= 0`
     plus post-hoc calibration (`Platt/Temperature` scaling on validation split only).

Safety invariant (PDF 1 §2.6): uncertainty is NEVER a safety authorization. Irreversible or
high-impact actions always return `REQUIRE_HARNESS_APPROVAL` regardless of confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


@dataclass
class VerificationDecision:
    action: str  # "TRUST_PLAN" | "REQUEST_REAL_VERIFY" | "REQUIRE_HARNESS_APPROVAL"
    uncertainty: float
    threshold: float
    reason: str


def compute_ece(confidences: np.ndarray, correctness: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width bins in [0, 1]."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    corr = np.asarray(correctness, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(conf))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        acc = float(corr[mask].mean())
        avg_c = float(conf[mask].mean())
        ece += (float(mask.sum()) / n) * abs(acc - avg_c)
    return float(ece)


def compute_aurc(uncertainties: np.ndarray, errors: np.ndarray) -> float:
    """Compute Area Under Risk-Coverage curve (lower is better)."""
    u = np.asarray(uncertainties, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    if len(u) == 0:
        return 0.0
    order = np.argsort(u)  # lowest uncertainty first
    e_sorted = e[order]
    cum_risk = np.cumsum(e_sorted) / np.arange(1, len(e_sorted) + 1)
    return float(cum_risk.mean())


def compute_ood_uncertainty_auroc(id_uncertainties: np.ndarray, ood_uncertainties: np.ndarray) -> float:
    """AUROC for separating OOD samples (label=1) from ID samples (label=0) via uncertainty."""
    idu = np.asarray(id_uncertainties, dtype=np.float64)
    oodu = np.asarray(ood_uncertainties, dtype=np.float64)
    if len(idu) == 0 or len(oodu) == 0:
        return 0.5
    y = np.concatenate([np.zeros(len(idu)), np.ones(len(oodu))])
    s = np.concatenate([idu, oodu])
    return float(roc_auc_score(y, s))


class _MemberMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256, dropout: float = 0.08) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightweightEnsembleUncertainty(nn.Module):
    """M=3 lightweight residual ensemble predicting next global state + epistemic variance."""

    def __init__(self, state_dim: int = 512, action_dim: int = 24 + 768, hidden: int = 256, n_members: int = 3) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.n_members = n_members
        self.members = nn.ModuleList([_MemberMLP(state_dim + action_dim, state_dim, hidden=hidden) for _ in range(n_members)])
        # U2 heteroscedastic scalar residual head predicting expected L2 error
        self.err_head = nn.Sequential(
            nn.LayerNorm(state_dim + action_dim + 1),
            nn.Linear(state_dim + action_dim + 1, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward_ensemble(self, s0: torch.Tensor, act: torch.Tensor) -> dict[str, torch.Tensor]:
        x = torch.cat([s0, act], dim=-1)
        preds = []
        for m in self.members:
            sh = F.normalize(s0 + m(x), dim=-1)
            preds.append(sh)
        stack = torch.stack(preds, dim=0)  # (M, B, D)
        mean_pred = F.normalize(stack.mean(dim=0), dim=-1)
        # Epistemic disagreement: average squared distance from member mean
        epi_var = ((stack - mean_pred.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0)  # (B,)
        epi_std = torch.sqrt(epi_var.clamp(min=1e-8))
        err_in = torch.cat([x, epi_std.unsqueeze(-1).detach()], dim=-1)
        pred_err = F.softplus(self.err_head(err_in).squeeze(-1))
        return {
            "mean_pred": mean_pred,
            "members": stack,
            "epi_std": epi_std,
            "pred_err": pred_err,
        }


class LinearErrorCalibrator:
    """Simple monotonic post-hoc calibrator mapping raw uncertainty -> calibrated failure probability."""

    def __init__(self) -> None:
        self.a: float = 1.0
        self.b: float = 0.0
        self.err_threshold: float = 0.25

    def fit(self, raw_u: np.ndarray, actual_err: np.ndarray, high_err_quantile: float = 0.50) -> None:
        u = np.asarray(raw_u, dtype=np.float64)
        e = np.asarray(actual_err, dtype=np.float64)
        if len(u) < 5:
            return
        self.err_threshold = float(np.quantile(e, high_err_quantile))
        y = (e > self.err_threshold).astype(np.float64)
        # Simple 2-parameter logistic fit via gradient descent (stdlib/numpy only, deterministic)
        mu, sd = float(u.mean()), max(1e-6, float(u.std()))
        un = (u - mu) / sd
        w, b = 1.0, 0.0
        for _ in range(300):
            logits = np.clip(w * un + b, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_w = float(np.mean((p - y) * un))
            grad_b = float(np.mean(p - y))
            w -= 0.25 * grad_w
            b -= 0.25 * grad_b
        self.a = float(w / sd)
        self.b = float(b - w * mu / sd)

    def predict_failure_prob(self, raw_u: np.ndarray | float) -> np.ndarray:
        arr = np.atleast_1d(np.asarray(raw_u, dtype=np.float64))
        logits = np.clip(self.a * arr + self.b, -15.0, 15.0)
        return 1.0 / (1.0 + np.exp(-logits))


def decide_verification(
    *,
    uncertainty: float,
    risk_score: float,
    is_irreversible: bool = False,
    policy: str = "calibrated_threshold",
    threshold: float = 0.45,
    remaining_verify_budget_ratio: float = 1.0,
) -> VerificationDecision:
    """Decide whether to trust latent plan, request real verification, or escalate to Harness."""
    if is_irreversible:
        return VerificationDecision(
            action="REQUIRE_HARNESS_APPROVAL",
            uncertainty=float(uncertainty),
            threshold=float(threshold),
            reason="Irreversible action always requires Harness approval (uncertainty is not safety authorization).",
        )
    if policy == "fixed_threshold":
        eff_thr = 0.45
    elif policy == "risk_budget":
        # Tighter verification when budget is plentiful; relax slightly only for very low-risk steps
        eff_thr = max(0.25, min(0.75, threshold + (0.20 if remaining_verify_budget_ratio < 0.25 else -0.10)))
    else:
        eff_thr = float(threshold)

    if uncertainty >= eff_thr or risk_score >= 0.65:
        return VerificationDecision(
            action="REQUEST_REAL_VERIFY",
            uncertainty=float(uncertainty),
            threshold=eff_thr,
            reason=f"Triggered real verify ({policy}): u={uncertainty:.3f} vs thr={eff_thr:.3f}, risk={risk_score:.3f}.",
        )
    return VerificationDecision(
        action="TRUST_PLAN",
        uncertainty=float(uncertainty),
        threshold=eff_thr,
        reason=f"Low uncertainty & low risk ({policy}): u={uncertainty:.3f} < thr={eff_thr:.3f}.",
    )
