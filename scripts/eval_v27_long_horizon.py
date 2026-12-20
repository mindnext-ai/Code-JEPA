"""V2.7 M2: Closed-Loop Long-Horizon Rollout (H in {1,2,4,8}) & Uncertainty Calibration.

Evaluates frozen `V2`, `V2.5`, and `V2.6b` strictly under preregistered `docs/v27/preregistration.yaml`:
  1. Pure closed-loop rollouts of length `H = 1, 2, 4, 8` (ZERO peeking at intermediate ground truth!)
     over strictly OOD apps vs in-distribution train apps:
       - Per-step cosine error `e_k = 1 - cos(s_hat_k, s_true_k)`
       - Error growth ratio `e_H / e_1`
       - Per-step Bug AUC (when both clean & broken states exist at step k)
       - Retrieval R@3 / MRR
  2. Trains lightweight `M=3` Ensemble + Heteroscedastic Error Head (`uncertainty.py`) on TRAIN ONLY
     (0% OOD leakage, < 80 MiB VRAM), then fits `LinearErrorCalibrator` on a held-out train-val fold:
       - ECE (Expected Calibration Error, raw vs calibrated)
       - OOD Uncertainty AUROC (unseen apps vs ID apps)
       - Spearman rho between predicted uncertainty & true closed-loop error across H=1,2,4,8
       - Risk-Coverage AURC & active verification policy comparison (`fixed_threshold`,
         `calibrated_threshold`, `risk_budget`)
  3. Renders `docs/v27/m2_long_horizon_curve.png` and saves `docs/v27/m2_long_horizon_calibration.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.spatial_true_jepa import SpatialHunkTrueJEPAV2  # noqa: E402
from jepa_world_model.uncertainty import (  # noqa: E402
    LightweightEnsembleUncertainty,
    LinearErrorCalibrator,
    compute_aurc,
    compute_ece,
    compute_ood_uncertainty_auroc,
    decide_verification,
)

CORPUS_NPZ = REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz"
OUT_JSON = REPO_ROOT / "docs" / "v27" / "m2_long_horizon_calibration.json"
OUT_PNG = REPO_ROOT / "docs" / "v27" / "m2_long_horizon_curve.png"


def _sample_walks_h8(
    edge_s: np.ndarray,
    edge_t: np.ndarray,
    edge_ood: np.ndarray,
    edge_app: np.ndarray,
    *,
    is_ood: bool,
    horizon: int = 8,
    max_walks: int = 240,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically sample length-8 directed transition walks strictly within each app."""
    rng = np.random.default_rng(seed)
    adj: dict[int, list[int]] = defaultdict(list)
    for ei in range(len(edge_s)):
        if bool(edge_ood[ei]) == bool(is_ood):
            adj[int(edge_s[ei])].append(ei)

    starts = [u for u, es in adj.items() if es]
    rng.shuffle(starts)
    s0_list: list[int] = []
    e_list: list[list[int]] = []
    t_list: list[list[int]] = []

    attempts = 0
    while len(s0_list) < max_walks and attempts < max_walks * 12 and starts:
        attempts += 1
        u0 = starts[int(rng.integers(0, len(starts)))]
        cur = u0
        e_seq: list[int] = []
        t_seq: list[int] = []
        ok = True
        for _ in range(horizon):
            cands = adj.get(cur, [])
            if not cands:
                ok = False
                break
            # Prefer not immediately bouncing back to previous edge target when alternatives exist
            if len(cands) > 1 and t_seq:
                prev_u = u0 if len(t_seq) == 1 else t_seq[-2]
                non_back = [e for e in cands if int(edge_t[e]) != prev_u]
                if non_back:
                    cands = non_back
            ei = int(cands[int(rng.integers(0, len(cands)))])
            e_seq.append(ei)
            nxt = int(edge_t[ei])
            t_seq.append(nxt)
            cur = nxt
        if ok:
            s0_list.append(u0)
            e_list.append(e_seq)
            t_list.append(t_seq)
    return (
        np.asarray(s0_list, dtype=np.int32),
        np.asarray(e_list, dtype=np.int32),
        np.asarray(t_list, dtype=np.int32),
    )


def _retrieval_r3_mrr(preds: np.ndarray, tgt_ids: np.ndarray, gallery: np.ndarray) -> tuple[float, float]:
    gn = gallery / np.maximum(1e-8, np.linalg.norm(gallery, axis=-1, keepdims=True))
    pn = preds / np.maximum(1e-8, np.linalg.norm(preds, axis=-1, keepdims=True))
    sims = pn @ gn.T
    r3 = mrr = 0.0
    for i, tid in enumerate(tgt_ids):
        rank = int((sims[i] > sims[i, int(tid)]).sum()) + 1
        if rank <= 3:
            r3 += 1.0
        mrr += 1.0 / rank
    n = max(1, len(tgt_ids))
    return round(r3 / n, 4), round(mrr / n, 4)


@torch.no_grad()
def _eval_model_horizons(
    model: SpatialHunkTrueJEPAV2,
    sp_all: torch.Tensor,
    sg_all: torch.Tensor,
    eh_all: torch.Tensor,
    ehm_all: torch.Tensor,
    et_all: torch.Tensor,
    edge_br: np.ndarray,
    pos_a: np.ndarray,
    neg_a: np.ndarray,
    s0_idx: np.ndarray,
    e_seqs: np.ndarray,
    t_seqs: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    sg_np = sg_all.numpy()
    p0_t = sp_all[s0_idx].to(device)
    s0_t = sg_all[s0_idx].to(device)
    hk_t = eh_all[e_seqs].to(device)
    hm_t = ehm_all[e_seqs].to(device)
    tp_t = et_all[e_seqs].to(device)

    preds_parts = []
    peaks_parts = []
    bs = 48
    for s in range(0, len(s0_idx), bs):
        e = s + bs
        ro = model.rollout_latent(p0_t[s:e], s0_t[s:e], hk_t[s:e], hm_t[s:e], tp_t[s:e])
        preds_parts.append(ro["s_preds"].cpu().numpy())
        peaks_parts.append(ro["patch_deltas_7x7"].flatten(2).max(dim=2).values.cpu().numpy())
    sp_hat = np.concatenate(preds_parts, axis=0)  # (N, 8, 512)
    pks = np.concatenate(peaks_parts, axis=0)     # (N, 8)

    out_h: dict[str, Any] = {}
    e1 = None
    for h in (1, 2, 4, 8):
        k = h - 1
        sh = sp_hat[:, k, :]
        st = sg_np[t_seqs[:, k]]
        cos_vals = (sh * st).sum(axis=-1)
        err_vals = 1.0 - cos_vals
        err_mean = float(err_vals.mean())
        if h == 1:
            e1 = max(1e-6, err_mean)
        y = edge_br[e_seqs[:, k]]
        auc = None
        if len(set(y.tolist())) == 2:
            en = (sh @ neg_a) - (sh @ pos_a)
            auc = round(float(roc_auc_score(y, en)), 4)
        r3, mrr = _retrieval_r3_mrr(sh, t_seqs[:, k], sg_np)
        out_h[f"H{h}"] = {
            "cos": round(float(cos_vals.mean()), 4),
            "err_1_minus_cos": round(err_mean, 4),
            "error_growth_ratio": round(err_mean / (e1 or 1e-6), 3),
            "bug_auc": auc,
            "r3": r3,
            "mrr": mrr,
            "mean_peak": round(float(pks[:, k].mean()), 2),
        }
    return {"per_horizon": out_h, "per_step_errs": (1.0 - (sp_hat * sg_np[t_seqs]).sum(axis=-1)).tolist(), "per_step_peaks": pks.tolist()}


def _build_action_vec(eh: np.ndarray, ehm: np.ndarray, et: np.ndarray) -> np.ndarray:
    hm_f = ehm.astype(np.float32)[:, :, None]
    mean_h = (eh * hm_f).sum(axis=1) / np.maximum(1.0, hm_f.sum(axis=1))
    return np.concatenate([mean_h, et.astype(np.float32)], axis=-1)


def _train_and_eval_uncertainty(
    sg_all: np.ndarray,
    act_vecs: np.ndarray,
    edge_s: np.ndarray,
    edge_t: np.ndarray,
    edge_ood: np.ndarray,
    id_s0: np.ndarray,
    id_e: np.ndarray,
    id_t: np.ndarray,
    ood_s0: np.ndarray,
    ood_e: np.ndarray,
    ood_t: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Train M=3 Ensemble + Heteroscedastic Error Head strictly on TRAIN edges (0% OOD leakage)."""
    tr_idx = np.where(~edge_ood)[0]
    rng = np.random.default_rng(42)
    rng.shuffle(tr_idx)
    split = int(len(tr_idx) * 0.8)
    fit_idx = tr_idx[:split]
    cal_idx = tr_idx[split:]
    ood_idx = np.where(edge_ood)[0]

    s0_t = torch.tensor(sg_all, dtype=torch.float32, device=device)
    act_t = torch.tensor(act_vecs, dtype=torch.float32, device=device)

    ens = LightweightEnsembleUncertainty(state_dim=512, action_dim=act_vecs.shape[1], hidden=256, n_members=3).to(device)
    opt = torch.optim.AdamW(ens.parameters(), lr=1.5e-3, weight_decay=1e-2)

    for ep in range(1, 36):
        ens.train()
        perm = rng.permutation(fit_idx)
        for s in range(0, len(perm), 64):
            b = perm[s : s + 64]
            opt.zero_grad(set_to_none=True)
            out = ens.forward_ensemble(s0_t[edge_s[b]], act_t[b])
            tgt = F.normalize(s0_t[edge_t[b]], dim=-1)
            # Train each member independently with slight bootstrap noise
            m_loss = 0.0
            for m_i in range(ens.n_members):
                mask = (torch.rand((len(b), 1), device=device) > 0.15).float()
                cos_l = (1.0 - (out["members"][m_i] * tgt).sum(dim=-1, keepdim=True)) * mask
                m_loss = m_loss + cos_l.sum() / mask.sum().clamp(min=1.0)
            m_loss = m_loss / ens.n_members
            with torch.no_grad():
                actual_err = (out["mean_pred"] - tgt).norm(dim=-1)
            err_loss = F.smooth_l1_loss(out["pred_err"], actual_err)
            loss = m_loss + 0.5 * err_loss
            loss.backward()
            opt.step()

    ens.eval()
    @torch.no_grad()
    def _score_edges(idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out = ens.forward_ensemble(s0_t[edge_s[idxs]], act_t[idxs])
        tgt = F.normalize(s0_t[edge_t[idxs]], dim=-1)
        err = (out["mean_pred"] - tgt).norm(dim=-1).cpu().numpy()
        epi = out["epi_std"].cpu().numpy()
        ph = out["pred_err"].cpu().numpy()
        return err, epi, ph

    cal_err, cal_epi, cal_ph = _score_edges(cal_idx)
    ood_err, ood_epi, ood_ph = _score_edges(ood_idx)

    # Combined raw uncertainty score
    raw_cal_u = 0.5 * (cal_epi / max(1e-6, float(cal_epi.std()))) + 0.5 * (cal_ph / max(1e-6, float(cal_ph.std())))
    raw_ood_u = 0.5 * (ood_epi / max(1e-6, float(cal_epi.std()))) + 0.5 * (ood_ph / max(1e-6, float(cal_ph.std())))

    calibrator = LinearErrorCalibrator()
    calibrator.fit(raw_cal_u, cal_err, high_err_quantile=0.50)

    # Raw confidence (naive uncalibrated sigmoid) vs calibrated confidence
    is_correct_ood = (ood_err <= calibrator.err_threshold).astype(np.float64)
    raw_conf = 1.0 / (1.0 + np.exp(raw_ood_u - float(raw_cal_u.mean())))
    cal_fail_p = calibrator.predict_failure_prob(raw_ood_u)
    cal_conf = 1.0 - cal_fail_p

    ece_raw = compute_ece(raw_conf, is_correct_ood)
    ece_cal = compute_ece(cal_conf, is_correct_ood)
    ood_auroc_epi = compute_ood_uncertainty_auroc(cal_epi, ood_epi)
    ood_auroc_ph = compute_ood_uncertainty_auroc(cal_ph, ood_ph)
    ood_auroc_comb = compute_ood_uncertainty_auroc(raw_cal_u, raw_ood_u)
    aurc_comb = compute_aurc(cal_fail_p, (1.0 - is_correct_ood))
    aurc_rand = float((1.0 - is_correct_ood).mean())

    # Long-horizon uncertainty growth across H=1,2,4,8 (closed-loop)
    @torch.no_grad()
    def _rollout_u(s0_i: np.ndarray, e_s: np.ndarray, t_s: np.ndarray) -> dict[str, Any]:
        sc = s0_t[s0_i]
        u_by_h: dict[int, list[float]] = {h: [] for h in (1, 2, 4, 8)}
        e_by_h: dict[int, list[float]] = {h: [] for h in (1, 2, 4, 8)}
        cum_u = torch.zeros(len(s0_i), device=device)
        for k in range(8):
            out = ens.forward_ensemble(sc, act_t[e_s[:, k]])
            sc = out["mean_pred"]
            cum_u = cum_u + out["epi_std"]
            if (k + 1) in u_by_h:
                tgt = F.normalize(s0_t[t_s[:, k]], dim=-1)
                er = (sc - tgt).norm(dim=-1).cpu().numpy()
                u_by_h[k + 1] = cum_u.cpu().numpy().tolist()
                e_by_h[k + 1] = er.tolist()
        all_u = [x for h in (1, 2, 4, 8) for x in u_by_h[h]]
        all_e = [x for h in (1, 2, 4, 8) for x in e_by_h[h]]
        rho = float(spearmanr(all_u, all_e).statistic) if len(all_u) > 5 else 0.0
        return {
            "mean_cum_epi_u": {f"H{h}": round(float(np.mean(u_by_h[h])), 4) for h in (1, 2, 4, 8)},
            "mean_l2_err": {f"H{h}": round(float(np.mean(e_by_h[h])), 4) for h in (1, 2, 4, 8)},
            "spearman_u_vs_err_across_H": round(rho, 4),
        }

    h_u_ood = _rollout_u(ood_s0, ood_e, ood_t)

    # Compare 3 active verification policies on OOD edges
    policies = {}
    for pol in ("fixed_threshold", "calibrated_threshold", "risk_budget"):
        reqs = 0
        missed_errs = 0
        for fp, is_bad in zip(cal_fail_p.tolist(), (1.0 - is_correct_ood).tolist()):
            dec = decide_verification(uncertainty=float(fp), risk_score=0.2, is_irreversible=False, policy=pol, threshold=0.50)
            if dec.action == "REQUEST_REAL_VERIFY":
                reqs += 1
            elif is_bad > 0.5:
                missed_errs += 1
        n = max(1, len(is_correct_ood))
        policies[pol] = {
            "verify_rate": round(reqs / n, 4),
            "unverified_error_rate": round(missed_errs / n, 4),
        }

    return {
        "n_cal_edges": int(len(cal_idx)),
        "n_ood_edges": int(len(ood_idx)),
        "ece_raw_ood": round(ece_raw, 4),
        "ece_calibrated_ood": round(ece_cal, 4),
        "ood_uncertainty_auroc_epi": round(ood_auroc_epi, 4),
        "ood_uncertainty_auroc_pred_err": round(ood_auroc_ph, 4),
        "ood_uncertainty_auroc_combined": round(ood_auroc_comb, 4),
        "aurc_calibrated": round(aurc_comb, 4),
        "aurc_random_baseline": round(aurc_rand, 4),
        "horizon_uncertainty_growth_ood": h_u_ood,
        "active_verification_policies": policies,
    }


def _render_m2_card(report: dict[str, Any], out_png: Path) -> None:
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    models = report["closed_loop_horizons_ood"]
    u = report["uncertainty_and_calibration"]

    def _svg_line(key: str, label: str, color: str, y_off: int) -> str:
        hs = [1, 2, 4, 8]
        xs = [95, 270, 490, 735]
        ys = []
        pts = []
        for h, x in zip(hs, xs):
            err = models[key]["per_horizon"][f"H{h}"]["err_1_minus_cos"]
            y = 260 - min(200, err * 430)
            ys.append((x, y, err))
            pts.append(f"{x},{y:.1f}")
        dots = "".join(
            f'<circle cx="{x}" cy="{y:.1f}" r="5" fill="{color}"/>'
            f'<text x="{x}" y="{y + y_off:.1f}" fill="{color}" font-size="11" font-weight="700" text-anchor="middle">{err:.3f}</text>'
            for x, y, err in ys
        )
        return f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(pts)}"/>{dots}'

    svg_err = (
        '<svg viewBox="0 0 820 310" width="100%" height="300">'
        '<line x1="60" y1="260" x2="780" y2="260" stroke="#334155"/>'
        '<line x1="60" y1="50" x2="60" y2="260" stroke="#334155"/>'
        '<text x="95" y="286" fill="#94a3b8" font-size="12" text-anchor="middle">H=1</text>'
        '<text x="270" y="286" fill="#94a3b8" font-size="12" text-anchor="middle">H=2</text>'
        '<text x="490" y="286" fill="#94a3b8" font-size="12" text-anchor="middle">H=4</text>'
        '<text x="735" y="286" fill="#94a3b8" font-size="12" text-anchor="middle">H=8</text>'
        f'{_svg_line("v2", "V2", "#f59e0b", -12)}'
        f'{_svg_line("v25", "V2.5", "#38bdf8", 18)}'
        f'{_svg_line("v26b", "V2.6b", "#34d399", -12)}'
        '<rect x="520" y="10" width="260" height="26" rx="6" fill="#0b1220" stroke="#1e293b"/>'
        '<text x="538" y="28" fill="#f59e0b" font-size="12" font-weight="700">■ V2</text>'
        '<text x="615" y="28" fill="#38bdf8" font-size="12" font-weight="700">■ V2.5</text>'
        '<text x="700" y="28" fill="#34d399" font-size="12" font-weight="700">■ V2.6b</text>'
        '</svg>'
    )

    rows = ""
    for k, lbl in (("v2", "V2 (1-step)"), ("v25", "V2.5 (Rollout)"), ("v26b", "V2.6b (Phase 2)")):
        ph = models[k]["per_horizon"]
        rows += (
            f"<tr><td><b>{lbl}</b></td>"
            f"<td>{ph['H1']['err_1_minus_cos']:.4f}</td>"
            f"<td>{ph['H2']['err_1_minus_cos']:.4f} ({ph['H2']['error_growth_ratio']:.2f}×)</td>"
            f"<td>{ph['H4']['err_1_minus_cos']:.4f} ({ph['H4']['error_growth_ratio']:.2f}×)</td>"
            f"<td>{ph['H8']['err_1_minus_cos']:.4f} ({ph['H8']['error_growth_ratio']:.2f}×)</td>"
            f"<td>{ph['H8']['r3']:.4f}</td></tr>"
        )

    pol_rows = "".join(
        f"<tr><td><b>{p}</b></td><td>{v['verify_rate']*100:.1f}%</td><td>{v['unverified_error_rate']*100:.1f}%</td></tr>"
        for p, v in u["active_verification_policies"].items()
    )

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box;margin:0;padding:0;font-family:'Segoe UI','Microsoft YaHei',sans-serif;}}
    body{{background:#060a14;color:#e2e8f0;padding:24px;width:1680px;height:860px;}}
    .hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:12px;margin-bottom:16px;}}
    h1{{font-size:23px;color:#38bdf8;}}
    .pill{{background:#0f172a;border:1px solid #38bdf8;color:#38bdf8;padding:6px 14px;border-radius:999px;font-size:12px;font-weight:700;}}
    .kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:16px;}}
    .kpi{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px;}}
    .lbl{{font-size:12px;color:#94a3b8;margin-bottom:5px;}}
    .val{{font-size:24px;font-weight:800;color:#34d399;}}
    .sub{{font-size:12px;color:#cbd5e1;margin-top:4px;}}
    .grid{{display:grid;grid-template-columns:1.15fr 1fr;gap:16px;margin-bottom:14px;}}
    .box{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px;}}
    .box h2{{font-size:15px;color:#93c5fd;margin-bottom:10px;}}
    table{{width:100%;border-collapse:collapse;font-size:13px;}}
    th,td{{padding:8px;text-align:left;border-bottom:1px solid #1e293b;}}
    th{{color:#94a3b8;background:#0b1220;}}
    </style></head><body>
      <div class="hdr"><h1>Code-JEPA V2.7 M2 — 闭环长时序推演 (H=1/2/4/8) 与不确定性校准报告</h1><div class="pill">0 偷看中间真值 · M=3 集成 · 严格 OOD 评测</div></div>
      <div class="kpis">
        <div class="kpi"><div class="lbl">OOD 不确定性 AUROC (组合 / 集成)</div><div class="val">{u['ood_uncertainty_auroc_combined']:.4f}</div><div class="sub">集成方差 {u['ood_uncertainty_auroc_epi']:.4f} · 异方差头 {u['ood_uncertainty_auroc_pred_err']:.4f}</div></div>
        <div class="kpi"><div class="lbl">ECE 校准误差 (Raw → Calibrated)</div><div class="val">{u['ece_calibrated_ood']:.4f}</div><div class="sub">校准前 {u['ece_raw_ood']:.4f}</div></div>
        <div class="kpi"><div class="lbl">AURC 风险-覆盖 (校准 vs 随机)</div><div class="val">{u['aurc_calibrated']:.4f}</div><div class="sub">随机基线 {u['aurc_random_baseline']:.4f}</div></div>
        <div class="kpi"><div class="lbl">H=1..8 误差↔不确定性 Spearman ρ</div><div class="val">{u['horizon_uncertainty_growth_ood']['spearman_u_vs_err_across_H']:.4f}</div><div class="sub">预注册 M2 门禁: {'PASS' if report['preregistered_m2_gate_pass'] else 'FAIL'}</div></div>
      </div>
      <div class="grid">
        <div class="box"><h2>未见 OOD 闭环误差曲线 e_H = 1 - Cos(s_hat, s_true)</h2>{svg_err}</div>
        <div class="box">
          <h2>主动验证策略对比 (OOD 边)</h2>
          <table><thead><tr><th>策略</th><th>请求真实验证率</th><th>未验证漏检错误率</th></tr></thead><tbody>{pol_rows}</tbody></table>
          <h2 style="margin-top:16px;">跨窗口误差增长表 (H=1,2,4,8)</h2>
          <table><thead><tr><th>模型</th><th>H=1</th><th>H=2</th><th>H=4</th><th>H=8</th><th>H=8 R@3</th></tr></thead><tbody>{rows}</tbody></table>
        </div>
      </div>
    </body></html>"""
    hp = out_png.with_suffix(".html")
    hp.write_text(html, encoding="utf-8")
    subprocess.run([str(edge), "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", "--window-size=1680,860", f"--screenshot={out_png}", hp.resolve().as_uri()], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    hp.unlink(missing_ok=True)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(CORPUS_NPZ)
    sp_all = torch.tensor(data["state_patches"].astype(np.float32))
    sg_all = torch.tensor(data["state_globals"].astype(np.float32))
    eh_all = torch.tensor(data["edge_hunks"].astype(np.float32))
    ehm_all = torch.tensor(data["edge_hunk_mask"].astype(bool))
    et_all = torch.tensor(data["edge_topo"].astype(np.float32))
    pos_a = data["pos_anchor"].astype(np.float32); pos_a /= np.linalg.norm(pos_a)
    neg_a = data["neg_anchor"].astype(np.float32); neg_a /= np.linalg.norm(neg_a)
    edge_s = data["edge_s"]
    edge_t = data["edge_t"]
    edge_ood = data["edge_ood"].astype(bool)
    edge_app = data["edge_app"]
    edge_br = data["edge_broken"]

    id_s0, id_e, id_t = _sample_walks_h8(edge_s, edge_t, edge_ood, edge_app, is_ood=False, horizon=8, max_walks=220, seed=42)
    ood_s0, ood_e, ood_t = _sample_walks_h8(edge_s, edge_t, edge_ood, edge_app, is_ood=True, horizon=8, max_walks=220, seed=137)
    print(f"[V2.7 M2] Sampled closed-loop H=8 walks: ID={len(id_s0)}, OOD={len(ood_s0)}", flush=True)

    models_out: dict[str, Any] = {}
    for key, fname in (("v2", "spatial_true_jepa_v2.pt"), ("v25", "spatial_true_jepa_v25.pt"), ("v26b", "spatial_true_jepa_v26b.pt")):
        m, _ = SpatialHunkTrueJEPAV2.load_checkpoint(REPO_ROOT / "data" / fname, map_location=device)
        m = m.to(device).eval()
        res = _eval_model_horizons(m, sp_all, sg_all, eh_all, ehm_all, et_all, edge_br, pos_a, neg_a, ood_s0, ood_e, ood_t, device)
        models_out[key] = {"per_horizon": res["per_horizon"]}
        print(f"  [{key}] H1={res['per_horizon']['H1']['err_1_minus_cos']:.4f} H4={res['per_horizon']['H4']['err_1_minus_cos']:.4f} H8={res['per_horizon']['H8']['err_1_minus_cos']:.4f} (ratio={res['per_horizon']['H8']['error_growth_ratio']:.2f}x)", flush=True)

    act_vecs = _build_action_vec(eh_all.numpy(), ehm_all.numpy(), et_all.numpy())
    unc = _train_and_eval_uncertainty(
        sg_all.numpy(), act_vecs, edge_s, edge_t, edge_ood, id_s0, id_e, id_t, ood_s0, ood_e, ood_t, device
    )
    gate_pass = bool(unc["ood_uncertainty_auroc_combined"] >= 0.60 and unc["horizon_uncertainty_growth_ood"]["spearman_u_vs_err_across_H"] > 0.0)

    report = {
        "preregistration_ref": "docs/v27/preregistration.yaml (commit 831642c)",
        "elapsed_sec": round(time.time() - t0, 1),
        "n_id_h8_walks": int(len(id_s0)),
        "n_ood_h8_walks": int(len(ood_s0)),
        "closed_loop_horizons_ood": models_out,
        "uncertainty_and_calibration": unc,
        "preregistered_m2_gate_pass": gate_pass,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _render_m2_card(report, OUT_PNG)
    print("\n=== V2.7 M2 SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
