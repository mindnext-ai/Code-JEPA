"""Pure-NumPy Continuous Latent-Space Code-JEPA + SIGReg + Fork-JEPA Critic (V4).

Implements the mathematical formulation from docs/code-jepa-theory.md:
  1. State Encoder:           z_t = E_theta(x_s) in R^d
  2. Residual Predictor:      z_hat = z_t + P_phi(z_t, x_a)
  3. LeWorldModel SIGReg:     L_SIGReg(Z) = zero-mean + unit-var + off-diag decorrelation
  4. Fork-JEPA Energy Critic: E_psi(z_hat, z_t) in (0, 1) trained with margin ranking + BCE
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .features import V4_ACTION_DIM, V4_STATE_DIM


def silu(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
    return x * s


def silu_grad(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    s = 1.0 / (1.0 + np.exp(-xc))
    return s * (1.0 + xc * (1.0 - s))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def compute_effective_rank(Z: np.ndarray, eps: float = 1e-12) -> float:
    """Compute spectral effective rank exp(-sum p_k log p_k) of batch covariance C."""
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim != 2 or Z_arr.shape[0] < 2:
        return 1.0
    centered = Z_arr - Z_arr.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, Z_arr.shape[0] - 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    total = float(eigvals.sum())
    if total <= eps:
        return 1.0
    probs = eigvals / total
    probs = probs[probs > eps]
    entropy = float(-np.sum(probs * np.log(probs)))
    return float(np.exp(entropy))


def sigreg_loss_and_grad(
    Z: np.ndarray,
    alpha_var: float = 1.0,
    alpha_cov: float = 1.0,
) -> tuple[float, np.ndarray, dict[str, float]]:
    """Isotropic Gaussian SIGReg objective & exact analytic gradient dL/dZ.

    L_SIGReg(Z) = (1/d) sum mu_j^2
                + (alpha_var / d) sum (C_jj - 1)^2
                + (alpha_cov / (d * (d - 1))) sum_{i != j} C_ij^2
    """
    Z_arr = np.asarray(Z, dtype=np.float64)
    N, d = Z_arr.shape
    if N < 2 or d < 2:
        return 0.0, np.zeros_like(Z_arr), {"mean_norm": 0.0, "mean_var": 0.0, "offdiag_rms": 0.0, "eff_rank": 1.0}

    mu = Z_arr.mean(axis=0)  # (d,)
    centered = Z_arr - mu[None, :]
    denom = float(N - 1)
    cov = (centered.T @ centered) / denom  # (d, d)

    diag = np.diag(cov)
    off_mask = ~np.eye(d, dtype=bool)
    off_vals = cov[off_mask]

    loss_mean = float(np.sum(mu * mu) / d)
    var_diff = diag - 1.0
    loss_var = float(alpha_var * np.sum(var_diff * var_diff) / d)
    loss_cov = float(alpha_cov * np.sum(off_vals * off_vals) / (d * (d - 1)))
    total_loss = loss_mean + loss_var + loss_cov

    # Exact gradient wrt mu -> Z
    grad_mean_Z = np.broadcast_to((2.0 / (N * d)) * mu[None, :], (N, d)).copy()

    # Exact gradient wrt symmetric covariance matrix C
    grad_cov = (2.0 * alpha_cov / (d * (d - 1))) * cov
    np.fill_diagonal(grad_cov, (2.0 * alpha_var / d) * var_diff)

    # dL/d(centered) = (2 / (N - 1)) * centered @ grad_cov  (since grad_cov is symmetric)
    grad_centered = (2.0 / denom) * (centered @ grad_cov)
    grad_cov_Z = grad_centered - grad_centered.mean(axis=0, keepdims=True)
    grad_Z = grad_mean_Z + grad_cov_Z

    stats = {
        "mean_norm": float(np.sqrt(np.mean(mu * mu))),
        "mean_var": float(np.mean(diag)),
        "offdiag_rms": float(np.sqrt(np.mean(off_vals * off_vals))),
        "eff_rank": compute_effective_rank(Z_arr),
    }
    return total_loss, grad_Z, stats


@dataclass
class CodeJEPAConfig:
    state_dim: int = V4_STATE_DIM
    action_dim: int = V4_ACTION_DIM
    latent_dim: int = 32
    hidden_dim: int = 64
    sem_state_dim: int = 0
    lr: float = 3e-3
    weight_decay: float = 1e-4
    lambda_sigreg: float = 0.5
    lambda_sigreg_end: float | None = None
    lambda_delta_sigreg: float = 0.0
    alpha_var: float = 1.0
    alpha_cov: float = 1.0
    margin: float = 0.25
    lambda_rank: float = 1.0
    lambda_bce: float = 0.6
    use_stop_grad: bool = True
    ema_tau: float = 0.0
    critic_grad_to_encoder: bool = False
    critic_mode: str = "v4_full"
    stage1_frac: float = 1.0
    critic_grad_scale: float = 1.0
    hard_mirage_weight: float = 1.0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CodeJEPAModel:
    """Trainable pure-NumPy Code-JEPA World Model (Single or Dual-Channel Encoder + Residual Predictor + Fork Critic)."""

    def __init__(self, config: CodeJEPAConfig | None = None) -> None:
        self.cfg = config or CodeJEPAConfig()
        rng = np.random.default_rng(self.cfg.seed)
        ds, da, d, h = self.cfg.state_dim, self.cfg.action_dim, self.cfg.latent_dim, self.cfg.hidden_dim

        def _init_w(fan_in: int, fan_out: int) -> np.ndarray:
            scale = np.sqrt(2.0 / max(1, fan_in))
            return (rng.standard_normal((fan_in, fan_out)) * scale).astype(np.float64)

        self._h_struct = h
        self._h_sem = 0
        self._ds_struct = ds

        if self.cfg.sem_state_dim > 0:
            if self.cfg.sem_state_dim >= ds:
                raise ValueError(f"sem_state_dim ({self.cfg.sem_state_dim}) must be < state_dim ({ds})")
            h_m = max(16, h // 3) if h >= 24 else max(2, h // 3)
            h_s = max(2, h - h_m)
            self._h_struct = h_s
            self._h_sem = h_m
            self._ds_struct = ds - self.cfg.sem_state_dim
            enc_params: dict[str, np.ndarray] = {
                "W_es1": _init_w(self._ds_struct, h_s),
                "b_es1": np.zeros(h_s, dtype=np.float64),
                "W_em1": _init_w(self.cfg.sem_state_dim, h_m),
                "b_em1": np.zeros(h_m, dtype=np.float64),
                "W_e2": _init_w(h_s + h_m, d),
                "b_e2": np.zeros(d, dtype=np.float64),
            }
        else:
            enc_params = {
                "W_e1": _init_w(ds, h),
                "b_e1": np.zeros(h, dtype=np.float64),
                "W_e2": _init_w(h, d),
                "b_e2": np.zeros(d, dtype=np.float64),
            }

        self.params: dict[str, np.ndarray] = {
            **enc_params,
            # Residual Predictor P_phi: (d + da) -> h -> d
            "W_p1": _init_w(d + da, h),
            "b_p1": np.zeros(h, dtype=np.float64),
            "W_p2": _init_w(h, d) * 0.25,
            "b_p2": np.zeros(d, dtype=np.float64),
            # Fork-JEPA Critic E_psi: 3d (v4_full) or d + da (delta_action) -> h -> 1
            "W_c1": _init_w((d + da) if self.cfg.critic_mode == "delta_action" else (3 * d), h),
            "b_c1": np.zeros(h, dtype=np.float64),
            "W_c2": _init_w(h, 1),
            "b_c2": np.zeros(1, dtype=np.float64),
        }

        # Normalization buffers (fit strictly on training split)
        self.state_mean = np.zeros(ds, dtype=np.float64)
        self.state_std = np.ones(ds, dtype=np.float64)
        self.action_mean = np.zeros(da, dtype=np.float64)
        self.action_std = np.ones(da, dtype=np.float64)

        # Slow EMA target encoder weights (used when cfg.ema_tau > 0)
        self._enc_keys: tuple[str, ...] = tuple(enc_params.keys())
        self.target_enc_params: dict[str, np.ndarray] = {k: self.params[k].copy() for k in self._enc_keys}

        # Adam state
        self._adam_t = 0
        self._m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

    def fit_scalers(self, transitions: list[dict[str, Any]]) -> None:
        if not transitions:
            return
        xs = np.array([t["x_s"] for t in transitions], dtype=np.float64)
        xsn = np.array([t["x_s_next"] for t in transitions], dtype=np.float64)
        xa = np.array([t["x_a"] for t in transitions], dtype=np.float64)
        all_s = np.vstack([xs, xsn])
        self.state_mean = all_s.mean(axis=0)
        self.state_std = np.where(all_s.std(axis=0) > 1e-6, all_s.std(axis=0), 1.0)
        self.action_mean = xa.mean(axis=0)
        self.action_std = np.where(xa.std(axis=0) > 1e-6, xa.std(axis=0), 1.0)

    def _norm_state(self, X_s: np.ndarray) -> np.ndarray:
        return (X_s - self.state_mean) / self.state_std

    def _norm_action(self, X_a: np.ndarray) -> np.ndarray:
        return (X_a - self.action_mean) / self.action_std

    def _encode_forward(
        self,
        X_s_norm: np.ndarray,
        params_src: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, tuple[Any, ...]]:
        p = self.params if params_src is None else params_src
        if self.cfg.sem_state_dim > 0:
            Xs_s = X_s_norm[:, : self._ds_struct]
            Xs_m = X_s_norm[:, self._ds_struct :]
            hs = Xs_s @ p["W_es1"] + p["b_es1"]
            hm = Xs_m @ p["W_em1"] + p["b_em1"]
            a_s = silu(hs)
            a_m = silu(hm)
            a1 = np.hstack([a_s, a_m])
            z = a1 @ p["W_e2"] + p["b_e2"]
            return z, (Xs_s, Xs_m, hs, hm, a1)
        h1 = X_s_norm @ p["W_e1"] + p["b_e1"]
        a1 = silu(h1)
        z = a1 @ p["W_e2"] + p["b_e2"]
        return z, (X_s_norm, h1, a1)

    def _update_ema_target(self) -> None:
        tau = float(self.cfg.ema_tau)
        if tau <= 0.0:
            return
        one_minus = 1.0 - tau
        for k in self._enc_keys:
            self.target_enc_params[k] = tau * self.target_enc_params[k] + one_minus * self.params[k]

    def _encode_backward(
        self,
        grad_z: np.ndarray,
        cache: tuple[Any, ...],
        grads: dict[str, np.ndarray],
    ) -> None:
        if self.cfg.sem_state_dim > 0:
            Xs_s, Xs_m, hs, hm, a1 = cache
            grads["W_e2"] += a1.T @ grad_z
            grads["b_e2"] += grad_z.sum(axis=0)
            ga1 = grad_z @ self.params["W_e2"].T
            ga_s = ga1[:, : self._h_struct]
            ga_m = ga1[:, self._h_struct :]
            gh_s = ga_s * silu_grad(hs)
            gh_m = ga_m * silu_grad(hm)
            grads["W_es1"] += Xs_s.T @ gh_s
            grads["b_es1"] += gh_s.sum(axis=0)
            grads["W_em1"] += Xs_m.T @ gh_m
            grads["b_em1"] += gh_m.sum(axis=0)
            return
        X_s_norm, h1, a1 = cache
        grads["W_e2"] += a1.T @ grad_z
        grads["b_e2"] += grad_z.sum(axis=0)
        ga1 = grad_z @ self.params["W_e2"].T
        gh1 = ga1 * silu_grad(h1)
        grads["W_e1"] += X_s_norm.T @ gh1
        grads["b_e1"] += gh1.sum(axis=0)

    def _pred_forward(
        self,
        z_t: np.ndarray,
        X_a_norm: np.ndarray,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        u = np.hstack([z_t, X_a_norm])
        hp = u @ self.params["W_p1"] + self.params["b_p1"]
        ap = silu(hp)
        delta = ap @ self.params["W_p2"] + self.params["b_p2"]
        z_hat = z_t + delta
        return z_hat, (u, hp, ap)

    def _pred_backward(
        self,
        grad_z_hat: np.ndarray,
        cache: tuple[np.ndarray, np.ndarray, np.ndarray],
        grads: dict[str, np.ndarray],
    ) -> np.ndarray:
        u, hp, ap = cache
        d = self.cfg.latent_dim
        grads["W_p2"] += ap.T @ grad_z_hat
        grads["b_p2"] += grad_z_hat.sum(axis=0)
        gap = grad_z_hat @ self.params["W_p2"].T
        ghp = gap * silu_grad(hp)
        grads["W_p1"] += u.T @ ghp
        grads["b_p1"] += ghp.sum(axis=0)
        gu = ghp @ self.params["W_p1"].T
        return grad_z_hat + gu[:, :d]

    def _critic_forward(
        self,
        z_hat: np.ndarray,
        z_t: np.ndarray,
        X_a_norm: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[Any, ...]]:
        if self.cfg.critic_mode == "delta_action":
            if X_a_norm is None:
                raise ValueError("X_a_norm is required when critic_mode='delta_action'")
            delta = z_hat - z_t
            rms = np.sqrt(np.mean(delta * delta, axis=1, keepdims=True) + 1e-6)
            delta_n = delta / rms
            f = np.hstack([delta_n, X_a_norm])
            hc = f @ self.params["W_c1"] + self.params["b_c1"]
            ac = silu(hc)
            logits = (ac @ self.params["W_c2"] + self.params["b_c2"]).squeeze(-1)
            probs = sigmoid(logits)
            return probs, logits, (f, hc, ac, delta_n, rms)
        f = np.hstack([z_hat, z_t, z_hat - z_t])
        hc = f @ self.params["W_c1"] + self.params["b_c1"]
        ac = silu(hc)
        logits = (ac @ self.params["W_c2"] + self.params["b_c2"]).squeeze(-1)
        probs = sigmoid(logits)
        return probs, logits, (f, hc, ac)

    def _critic_backward(
        self,
        grad_logits: np.ndarray,
        cache: tuple[Any, ...],
        grads: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        d = self.cfg.latent_dim
        gl = grad_logits[:, None]
        if self.cfg.critic_mode == "delta_action":
            f, hc, ac, delta_n, rms = cache
            grads["W_c2"] += ac.T @ gl
            grads["b_c2"] += np.array([grad_logits.sum()], dtype=np.float64)
            gac = gl @ self.params["W_c2"].T
            ghc = gac * silu_grad(hc)
            grads["W_c1"] += f.T @ ghc
            grads["b_c1"] += ghc.sum(axis=0)
            gf = ghc @ self.params["W_c1"].T
            g_dn = gf[:, :d]
            dot = np.mean(g_dn * delta_n, axis=1, keepdims=True)
            g_delta = (g_dn - delta_n * dot) / rms
            return g_delta, -g_delta
        f, hc, ac = cache
        grads["W_c2"] += ac.T @ gl
        grads["b_c2"] += np.array([grad_logits.sum()], dtype=np.float64)
        gac = gl @ self.params["W_c2"].T
        ghc = gac * silu_grad(hc)
        grads["W_c1"] += f.T @ ghc
        grads["b_c1"] += ghc.sum(axis=0)
        gf = ghc @ self.params["W_c1"].T
        gz_hat = gf[:, :d] + gf[:, 2 * d :]
        gz_t = gf[:, d : 2 * d] - gf[:, 2 * d :]
        return gz_hat, gz_t

    def compute_losses_and_grads(
        self,
        X_s: np.ndarray,
        X_a: np.ndarray,
        X_s_next: np.ndarray,
        y_hidden_fail: np.ndarray,
        pair_xs: np.ndarray | None = None,
        pair_xa_pos: np.ndarray | None = None,
        pair_xa_neg: np.ndarray | None = None,
        pair_weights: np.ndarray | None = None,
        lambda_sigreg_override: float | None = None,
        critic_grad_to_encoder_override: bool | None = None,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Exact forward + analytic backward pass returning loss metrics and parameter gradients."""
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        B = X_s.shape[0]
        d = self.cfg.latent_dim
        eff_sigreg = float(self.cfg.lambda_sigreg if lambda_sigreg_override is None else lambda_sigreg_override)
        eff_c2e = bool(self.cfg.critic_grad_to_encoder if critic_grad_to_encoder_override is None else critic_grad_to_encoder_override)
        c_scale = float(self.cfg.critic_grad_scale)

        Xs_n = self._norm_state(X_s)
        Xsn_n = self._norm_state(X_s_next)
        Xa_n = self._norm_action(X_a)

        # 1. Self-supervised JEPA forward: E_theta(s_t), E_bar(s_{t+1}) [EMA when ema_tau>0], P_phi(z_t, a_t)
        use_ema = float(self.cfg.ema_tau) > 0.0
        z_t, cache_et = self._encode_forward(Xs_n)
        z_next, cache_en = self._encode_forward(Xsn_n)
        if use_ema:
            z_next_target, _ = self._encode_forward(Xsn_n, params_src=self.target_enc_params)
        else:
            z_next_target = z_next
        z_hat, cache_p = self._pred_forward(z_t, Xa_n)

        diff = z_hat - z_next_target
        loss_pred = float(np.mean(diff * diff))
        grad_diff = (2.0 / (B * d)) * diff
        grad_zhat_pred = grad_diff
        grad_znext_pred = np.zeros_like(z_next) if (self.cfg.use_stop_grad or use_ema) else -grad_diff

        grad_zt_from_pred = self._pred_backward(grad_zhat_pred, cache_p, grads)

        # 2. SIGReg isotropic Gaussian regularizer on combined latent batch [z_t; z_{t+1}]
        Z_all = np.vstack([z_t, z_next])
        raw_sigreg, grad_Z_sig, sig_stats = sigreg_loss_and_grad(
            Z_all,
            alpha_var=self.cfg.alpha_var,
            alpha_cov=self.cfg.alpha_cov,
        )
        loss_sigreg = float(eff_sigreg * raw_sigreg)
        grad_Z_sig_scaled = eff_sigreg * grad_Z_sig

        # 2b. Delta-SIGReg isotropic Gaussian regularizer on transition deltas (z_{t+1} - z_t)
        delta_z_true = z_next - z_t
        raw_dsigreg, grad_dZ_sig, dsig_stats = sigreg_loss_and_grad(
            delta_z_true,
            alpha_var=self.cfg.alpha_var,
            alpha_cov=self.cfg.alpha_cov,
        )
        eff_dsigreg = float(self.cfg.lambda_delta_sigreg)
        loss_delta_sigreg = float(eff_dsigreg * raw_dsigreg)
        grad_dZ_sig_scaled = eff_dsigreg * grad_dZ_sig

        # 3. Critic BCE loss against real hidden failure outcome y_hidden_fail in {0, 1}
        probs, _, cache_c = self._critic_forward(z_hat, z_t, X_a_norm=Xa_n)
        eps = 1e-7
        p_clip = np.clip(probs, eps, 1.0 - eps)
        loss_bce_raw = float(-np.mean(y_hidden_fail * np.log(p_clip) + (1.0 - y_hidden_fail) * np.log(1.0 - p_clip)))
        loss_bce = float(self.cfg.lambda_bce * loss_bce_raw)
        grad_logits_bce = (self.cfg.lambda_bce / B) * (probs - y_hidden_fail)
        gzhat_c_bce, gzt_c_bce = self._critic_backward(grad_logits_bce, cache_c, grads)

        # 4. Fork-JEPA Paired Counterfactual Margin Ranking loss (with optional Hard-Mirage weights)
        loss_rank = 0.0
        if pair_xs is not None and pair_xa_pos is not None and pair_xa_neg is not None and len(pair_xs) > 0:
            P = len(pair_xs)
            pxs_n = self._norm_state(pair_xs)
            pxap_n = self._norm_action(pair_xa_pos)
            pxan_n = self._norm_action(pair_xa_neg)

            pz_t, cache_pe = self._encode_forward(pxs_n)
            pz_hat_pos, cache_pp = self._pred_forward(pz_t, pxap_n)
            pz_hat_neg, cache_pn = self._pred_forward(pz_t, pxan_n)

            e_pos, _, cache_cp = self._critic_forward(pz_hat_pos, pz_t, X_a_norm=pxap_n)
            e_neg, _, cache_cn = self._critic_forward(pz_hat_neg, pz_t, X_a_norm=pxan_n)

            if pair_weights is not None:
                w_arr = np.asarray(pair_weights, dtype=np.float64)
                w = w_arr / max(1e-8, float(np.mean(w_arr)))
            else:
                w = np.ones(P, dtype=np.float64)

            hinge = self.cfg.margin + e_pos - e_neg
            active = (hinge > 0.0).astype(np.float64)
            loss_rank_raw = float(np.mean(w * np.maximum(0.0, hinge)))
            loss_rank = float(self.cfg.lambda_rank * loss_rank_raw)

            scale_r = (self.cfg.lambda_rank / P) * w
            gl_pos = scale_r * active * (e_pos * (1.0 - e_pos))
            gl_neg = -scale_r * active * (e_neg * (1.0 - e_neg))
            gzhat_pos, gzt_pos = self._critic_backward(gl_pos, cache_cp, grads)
            gzhat_neg, gzt_neg = self._critic_backward(gl_neg, cache_cn, grads)

            if eff_c2e:
                gzt_p = self._pred_backward(c_scale * gzhat_pos, cache_pp, grads)
                gzt_n = self._pred_backward(c_scale * gzhat_neg, cache_pn, grads)
                self._encode_backward(c_scale * (gzt_pos + gzt_neg) + gzt_p + gzt_n, cache_pe, grads)

        # Accumulate gradients into Encoder E_theta
        total_grad_zt = grad_zt_from_pred + grad_Z_sig_scaled[:B] - grad_dZ_sig_scaled
        total_grad_zn = grad_znext_pred + grad_Z_sig_scaled[B:] + grad_dZ_sig_scaled
        if eff_c2e:
            gzt_from_bce_p = self._pred_backward(c_scale * gzhat_c_bce, cache_p, grads)
            total_grad_zt = total_grad_zt + c_scale * gzt_c_bce + gzt_from_bce_p

        self._encode_backward(total_grad_zt, cache_et, grads)
        self._encode_backward(total_grad_zn, cache_en, grads)

        # L2 weight decay on weight matrices only
        wd_loss = 0.0
        if self.cfg.weight_decay > 0.0:
            for k, p in self.params.items():
                if k.startswith("W_"):
                    wd_loss += 0.5 * self.cfg.weight_decay * float(np.sum(p * p))
                    grads[k] += self.cfg.weight_decay * p

        total_loss = loss_pred + loss_sigreg + loss_delta_sigreg + loss_bce + loss_rank + wd_loss
        metrics = {
            "total_loss": total_loss,
            "loss_pred": loss_pred,
            "loss_sigreg": loss_sigreg,
            "loss_delta_sigreg": loss_delta_sigreg,
            "loss_bce": loss_bce,
            "loss_rank": loss_rank,
            "eff_rank": sig_stats["eff_rank"],
            "delta_eff_rank": dsig_stats["eff_rank"],
            "mean_var": sig_stats["mean_var"],
            "offdiag_rms": sig_stats["offdiag_rms"],
        }
        return metrics, grads

    def _adam_step(self, grads: dict[str, np.ndarray], lr_override: float | None = None) -> None:
        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        lr = self.cfg.lr if lr_override is None else float(lr_override)
        bc1 = 1.0 - b1**self._adam_t
        bc2 = 1.0 - b2**self._adam_t
        for k, g in grads.items():
            g_clipped = np.clip(g, -5.0, 5.0)
            self._m[k] = b1 * self._m[k] + (1.0 - b1) * g_clipped
            self._v[k] = b2 * self._v[k] + (1.0 - b2) * (g_clipped * g_clipped)
            m_hat = self._m[k] / bc1
            v_hat = self._v[k] / bc2
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        self._update_ema_target()

    def fit(
        self,
        transitions: list[dict[str, Any]],
        pairs: list[dict[str, Any]] | None = None,
        epochs: int = 240,
        batch_size: int = 32,
        fit_scalers: bool = True,
    ) -> list[dict[str, float]]:
        if not transitions:
            return []
        if fit_scalers:
            self.fit_scalers(transitions)

        X_s = np.array([t["x_s"] for t in transitions], dtype=np.float64)
        X_a = np.array([t["x_a"] for t in transitions], dtype=np.float64)
        X_sn = np.array([t["x_s_next"] for t in transitions], dtype=np.float64)
        y_fail = np.array([0.0 if t.get("hidden_passed") else 1.0 for t in transitions], dtype=np.float64)

        has_pairs = bool(pairs)
        if has_pairs and pairs is not None:
            P_xs = np.array([p["x_s"] for p in pairs], dtype=np.float64)
            P_xap = np.array([p["x_a_pos"] for p in pairs], dtype=np.float64)
            P_xan = np.array([p["x_a_neg"] for p in pairs], dtype=np.float64)
            P_w = np.array(
                [self.cfg.hard_mirage_weight if p.get("is_hard_mirage_pair") else 1.0 for p in pairs],
                dtype=np.float64,
            )
        else:
            P_xs = P_xap = P_xan = P_w = None

        rng = np.random.default_rng(self.cfg.seed + 101)
        N = len(transitions)
        bs = max(4, min(batch_size, N))
        history: list[dict[str, float]] = []
        stage1_cutoff = int(epochs * self.cfg.stage1_frac) if self.cfg.stage1_frac < 1.0 else epochs

        for epoch in range(1, epochs + 1):
            if self.cfg.lambda_sigreg_end is not None:
                progress = (epoch - 1) / max(1, epochs - 1)
                eff_sigreg = float(
                    self.cfg.lambda_sigreg_end
                    + 0.5 * (self.cfg.lambda_sigreg - self.cfg.lambda_sigreg_end) * (1.0 + math.cos(math.pi * progress))
                )
            else:
                eff_sigreg = self.cfg.lambda_sigreg

            if self.cfg.stage1_frac < 1.0:
                eff_c2e = epoch > stage1_cutoff
            else:
                eff_c2e = self.cfg.critic_grad_to_encoder

            perm = rng.permutation(N)
            epoch_stats: list[dict[str, float]] = []
            for start in range(0, N, bs):
                idx = perm[start : start + bs]
                if len(idx) < 2:
                    continue
                if has_pairs and P_xs is not None and P_xap is not None and P_xan is not None and P_w is not None:
                    p_bs = min(len(P_xs), bs)
                    p_idx = rng.integers(0, len(P_xs), size=p_bs)
                    b_pxs, b_pxap, b_pxan, b_pw = P_xs[p_idx], P_xap[p_idx], P_xan[p_idx], P_w[p_idx]
                else:
                    b_pxs = b_pxap = b_pxan = b_pw = None

                m, g = self.compute_losses_and_grads(
                    X_s[idx],
                    X_a[idx],
                    X_sn[idx],
                    y_fail[idx],
                    pair_xs=b_pxs,
                    pair_xa_pos=b_pxap,
                    pair_xa_neg=b_pxan,
                    pair_weights=b_pw,
                    lambda_sigreg_override=eff_sigreg,
                    critic_grad_to_encoder_override=eff_c2e,
                )
                self._adam_step(g)
                epoch_stats.append(m)

            if epoch_stats:
                avg = {
                    k: round(float(np.mean([s[k] for s in epoch_stats])), 6)
                    for k in epoch_stats[0]
                }
                avg["epoch"] = float(epoch)
                history.append(avg)
        return history

    def consolidate_surprise(
        self,
        observed_transitions: list[dict[str, Any]],
        replay_transitions: list[dict[str, Any]] | None = None,
        observed_pairs: list[dict[str, Any]] | None = None,
        surprise_quantile: float = 0.65,
        steps: int = 25,
        lr_scale: float = 0.25,
    ) -> dict[str, float]:
        """Online Surprise-Driven Hard-Negative Consolidation with SIGReg & Replay Protection."""
        if len(observed_transitions) < 2:
            return {
                "mean_surprise_before": 0.0,
                "mean_surprise_after": 0.0,
                "eff_rank_before": 1.0,
                "eff_rank_after": 1.0,
                "selected_count": 0.0,
            }

        eff_before = self.representation_metrics(observed_transitions)["eff_rank"]
        scored: list[tuple[float, dict[str, Any]]] = []
        raw_surprises_before: list[float] = []
        for t in observed_transitions:
            actual_fail = 0.0 if t.get("hidden_passed") else 1.0
            sp = self.compute_latent_surprise(t["x_s"], t["x_a"], t["x_s_next"], actual_fail)
            raw_s = float(sp["total_surprise"])
            raw_surprises_before.append(raw_s)
            # Prioritize high-surprise & false-negative Public Mirages (not hidden_passed yet predicted low energy)
            mirage_fn_boost = 0.35 if (not t.get("hidden_passed") and sp["predicted_energy"] < 0.5) else 0.0
            scored.append((raw_s + mirage_fn_boost, t))

        scored.sort(key=lambda item: item[0], reverse=True)
        k_sel = max(2, min(len(scored), int(math.ceil((1.0 - surprise_quantile) * len(scored)))))
        selected = [item[1] for item in scored[:k_sel]]

        # Build same-parent contrast pairs if not explicitly provided
        pair_list: list[dict[str, Any]] = list(observed_pairs or [])
        if not pair_list:
            by_repo: dict[str, list[dict[str, Any]]] = {}
            for t in observed_transitions:
                by_repo.setdefault(str(t.get("repo_name", "default")), []).append(t)
            for r_rows in by_repo.values():
                pos_r = [r for r in r_rows if r.get("hidden_passed")]
                neg_r = [r for r in r_rows if not r.get("hidden_passed")]
                for p in pos_r:
                    for n in neg_r:
                        pair_list.append(
                            {
                                "x_s": p["x_s"],
                                "x_a_pos": p["x_a"],
                                "x_a_neg": n["x_a"],
                                "is_hard_mirage_pair": bool(p.get("pub_passed") and n.get("pub_passed")),
                            }
                        )
                        if len(pair_list) >= 32:
                            break
                    if len(pair_list) >= 32:
                        break

        rng = np.random.default_rng(self.cfg.seed + 707)
        eff_sigreg = max(
            0.10,
            float(self.cfg.lambda_sigreg_end if self.cfg.lambda_sigreg_end is not None else self.cfg.lambda_sigreg),
        )
        consol_lr = self.cfg.lr * lr_scale

        if pair_list:
            P_xs = np.array([p["x_s"] for p in pair_list], dtype=np.float64)
            P_xap = np.array([p["x_a_pos"] for p in pair_list], dtype=np.float64)
            P_xan = np.array([p["x_a_neg"] for p in pair_list], dtype=np.float64)
            P_w = np.array(
                [self.cfg.hard_mirage_weight if p.get("is_hard_mirage_pair") else 1.0 for p in pair_list],
                dtype=np.float64,
            )
        else:
            P_xs = P_xap = P_xan = P_w = None

        orig_lr = self.cfg.lr
        try:
            for _ in range(max(1, steps)):
                batch = list(selected)
                if replay_transitions:
                    rep_k = min(len(replay_transitions), max(8, len(selected) * 2))
                    rep_idx = rng.integers(0, len(replay_transitions), size=rep_k)
                    batch.extend(replay_transitions[int(i)] for i in rep_idx)

                X_s = np.array([t["x_s"] for t in batch], dtype=np.float64)
                X_a = np.array([t["x_a"] for t in batch], dtype=np.float64)
                X_sn = np.array([t["x_s_next"] for t in batch], dtype=np.float64)
                y_fail = np.array([0.0 if t.get("hidden_passed") else 1.0 for t in batch], dtype=np.float64)

                if P_xs is not None and P_xap is not None and P_xan is not None and P_w is not None:
                    p_bs = min(len(P_xs), len(batch))
                    p_idx = rng.integers(0, len(P_xs), size=p_bs)
                    b_pxs, b_pxap, b_pxan, b_pw = P_xs[p_idx], P_xap[p_idx], P_xan[p_idx], P_w[p_idx]
                else:
                    b_pxs = b_pxap = b_pxan = b_pw = None

                _, g = self.compute_losses_and_grads(
                    X_s,
                    X_a,
                    X_sn,
                    y_fail,
                    pair_xs=b_pxs,
                    pair_xa_pos=b_pxap,
                    pair_xa_neg=b_pxan,
                    pair_weights=b_pw,
                    lambda_sigreg_override=eff_sigreg,
                    critic_grad_to_encoder_override=self.cfg.critic_grad_to_encoder,
                )
                self._adam_step(g, lr_override=consol_lr)
        finally:
            self.cfg.lr = orig_lr

        raw_surprises_after: list[float] = []
        for t in observed_transitions:
            actual_fail = 0.0 if t.get("hidden_passed") else 1.0
            sp = self.compute_latent_surprise(t["x_s"], t["x_a"], t["x_s_next"], actual_fail)
            raw_surprises_after.append(float(sp["total_surprise"]))
        eff_after = self.representation_metrics(observed_transitions)["eff_rank"]

        return {
            "mean_surprise_before": round(float(np.mean(raw_surprises_before)), 6),
            "mean_surprise_after": round(float(np.mean(raw_surprises_after)), 6),
            "eff_rank_before": round(eff_before, 4),
            "eff_rank_after": round(eff_after, 4),
            "selected_count": float(len(selected)),
        }

    def encode_state(self, x_s: list[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(x_s, dtype=np.float64)
        single = arr.ndim == 1
        mat = arr[None, :] if single else arr
        z, _ = self._encode_forward(self._norm_state(mat))
        return z[0] if single else z

    def predict_next_latent(
        self,
        z_t: np.ndarray,
        x_a: list[float] | np.ndarray,
    ) -> np.ndarray:
        z_arr = np.asarray(z_t, dtype=np.float64)
        a_arr = np.asarray(x_a, dtype=np.float64)
        single = z_arr.ndim == 1
        z_mat = z_arr[None, :] if single else z_arr
        a_mat = a_arr[None, :] if single else a_arr
        z_hat, _ = self._pred_forward(z_mat, self._norm_action(a_mat))
        return z_hat[0] if single else z_hat

    def predict_energy(
        self,
        x_s: list[float] | np.ndarray,
        x_a: list[float] | np.ndarray,
    ) -> tuple[float, np.ndarray]:
        z_t = self.encode_state(x_s)
        z_hat = self.predict_next_latent(z_t, x_a)
        xa_n = self._norm_action(np.asarray(x_a, dtype=np.float64)[None, :])
        probs, _, _ = self._critic_forward(z_hat[None, :], z_t[None, :], X_a_norm=xa_n)
        return float(probs[0]), z_hat

    def predict_energies_batch(
        self,
        X_s: np.ndarray,
        X_a: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_t = self.encode_state(X_s)
        z_hat = self.predict_next_latent(z_t, X_a)
        xa_n = self._norm_action(np.asarray(X_a, dtype=np.float64))
        probs, _, _ = self._critic_forward(z_hat, z_t, X_a_norm=xa_n)
        return probs, z_t, z_hat

    def compute_latent_surprise(
        self,
        x_s: list[float] | np.ndarray,
        x_a: list[float] | np.ndarray,
        x_s_next: list[float] | np.ndarray,
        actual_energy: float,
        alpha: float = 0.5,
    ) -> dict[str, float]:
        pred_e, z_hat = self.predict_energy(x_s, x_a)
        z_actual = self.encode_state(x_s_next)
        latent_mse = float(np.mean((z_actual - z_hat) ** 2))
        energy_err = abs(float(actual_energy) - pred_e)
        return {
            "predicted_energy": round(pred_e, 6),
            "actual_energy": round(float(actual_energy), 6),
            "latent_mse": round(latent_mse, 6),
            "energy_error": round(energy_err, 6),
            "total_surprise": round(latent_mse + alpha * energy_err, 6),
        }

    def representation_metrics(self, transitions: list[dict[str, Any]]) -> dict[str, float]:
        X_s = np.array([t["x_s"] for t in transitions], dtype=np.float64)
        X_a = np.array([t["x_a"] for t in transitions], dtype=np.float64)
        X_sn = np.array([t["x_s_next"] for t in transitions], dtype=np.float64)
        Z_t = self.encode_state(X_s)
        Z_n = self.encode_state(X_sn)
        Z_hat = self.predict_next_latent(Z_t, X_a)
        Z_all = np.vstack([Z_t, Z_n])
        _, _, stats = sigreg_loss_and_grad(Z_all, self.cfg.alpha_var, self.cfg.alpha_cov)
        _, _, dstats = sigreg_loss_and_grad(Z_n - Z_t, self.cfg.alpha_var, self.cfg.alpha_cov)
        stats["delta_eff_rank"] = round(float(dstats["eff_rank"]), 4)
        stats["pred_mse"] = round(float(np.mean((Z_hat - Z_n) ** 2)), 6)
        return stats

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            **self.params,
            **{f"ema_{k}": v for k, v in self.target_enc_params.items()},
            "state_mean": self.state_mean,
            "state_std": self.state_std,
            "action_mean": self.action_mean,
            "action_std": self.action_std,
            "config_json": np.array([json_dumps_cfg(self.cfg)]),
        }
        np.savez(out, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> CodeJEPAModel:
        import json

        data = np.load(Path(path), allow_pickle=False)
        cfg_dict = json.loads(str(data["config_json"][0]))
        valid_keys = set(CodeJEPAConfig.__dataclass_fields__.keys())
        filtered_cfg = {k: v for k, v in cfg_dict.items() if k in valid_keys}
        model = cls(CodeJEPAConfig(**filtered_cfg))
        for k in list(model.params.keys()):
            model.params[k] = np.array(data[k], dtype=np.float64)
        for k in model._enc_keys:
            ema_key = f"ema_{k}"
            model.target_enc_params[k] = (
                np.array(data[ema_key], dtype=np.float64) if ema_key in data else model.params[k].copy()
            )
        model.state_mean = np.array(data["state_mean"], dtype=np.float64)
        model.state_std = np.array(data["state_std"], dtype=np.float64)
        model.action_mean = np.array(data["action_mean"], dtype=np.float64)
        model.action_std = np.array(data["action_std"], dtype=np.float64)
        return model


def json_dumps_cfg(cfg: CodeJEPAConfig) -> str:
    import json

    return json.dumps(cfg.to_dict(), sort_keys=True)
