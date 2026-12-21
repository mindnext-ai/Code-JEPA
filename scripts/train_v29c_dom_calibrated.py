"""V2.9c Training & Probability Calibration: CDP-Fixed Full-Stack + Real OSS Runtime DOM.

Builds strictly on top of `code_jepa_v27c.pt` (never overwriting `V2.9` checkpoint or logs):
  - Stream 1: CDP-fixed 12 full-stack apps (`data/v29c_exec_fullstack_corpus.jsonl`,
    `8` train = `104` / `4` OOD = `52`, with `bug_fe_css_clip_overflow` ground truth corrected).
  - Stream 2: Real open-source interactive web apps executed in headless Edge CDP
    (`data/v29c_real_oss_dom_corpus.jsonl`, `16` train from first 37 `50projects50days` /
    `13` strictly unseen OOD = canonical last 12 `50projects50days` + `gabrielecirulli/2048`).
  - Stream 3: Replay of `29,380` real GitHub commits to preserve external sealed performance.

Evaluates:
  1) Pre-execution OOD risk (`diff + dom_0` ONLY — zero peeking at `dom_1` or runtime errors)
     on BOTH the 4 unseen full-stack apps AND the 13 strictly unseen real OSS apps.
  2) `dom_1` latent transition cosine (`z_hat_next` vs `target_enc(code, dom_1)`).
  3) Retention (no DOM) on 11 sealed external repos, `M4-C2`, and `M1 CF-120`.
  4) Strict out-of-sample risk calibration (**Platt / Temperature scaling** fitted ONLY via
     validation folds / separate split — NEVER fitted on the test set): reports `ECE`, `Brier`,
     `NLL`, optimal F1 threshold, and `TPR @ FPR <= 10%` before vs after calibration.
  5) Leave-One-Bug-Family-Out check on `bug_be_silent_except_pass` + `bug_fe_css_clip_overflow`
     to test whether calibrated absolute risk closes the `silent_except` threshold gap or
     still requires orthogonal L1 deterministic gating.

Saves (additive):
  - `data/code_jepa_v29c_dom.pt`
  - `docs/v29/v29c_dom_calibrated_report.json`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import SUBTLE_PAIRS, _static_rule_diff_risk  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CONTRACT_ACTION_DIM,
    CodeJEPAV27,
    evaluate_orthogonal_l1_contract_gate,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    OMNI_EMB_CACHE,
    OMNI_STRUCT_CACHE,
    V28_SEALED_JSONL,
    _combine_l1,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
    _score_code,
)

V29C_FS_JSONL = REPO_ROOT / "data" / "v29c_exec_fullstack_corpus.jsonl"
V29C_OSS_JSONL = REPO_ROOT / "data" / "v29c_real_oss_dom_corpus.jsonl"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
V29_OLD_CKPT = REPO_ROOT / "data" / "code_jepa_v29_dom.pt"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v29c_dom.pt"
OUT_JSON = REPO_ROOT / "docs" / "v29" / "v29c_dom_calibrated_report.json"


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _fit_temperature_and_platt(probs_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
    """Fit scalar temperature `T` (logit/T) and Platt (`a*logit + b`) by NLL on validation split only."""
    z = torch.tensor(_logit(probs_val), dtype=torch.float64)
    y = torch.tensor(y_val.astype(np.float64), dtype=torch.float64)

    # 1. Temperature scaling (1 parameter: log_T)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt_t = torch.optim.LBFGS([log_t], lr=0.2, max_iter=60)

    def _cl_t() -> torch.Tensor:
        opt_t.zero_grad()
        temp = torch.exp(log_t.clamp(-3.0, 3.0))
        loss = F.binary_cross_entropy_with_logits(z / temp, y)
        loss.backward()
        return loss

    opt_t.step(_cl_t)
    temp_val = float(torch.exp(log_t.detach().clamp(-3.0, 3.0)).item())

    # 2. Platt scaling (2 parameters: a, b with a > 0)
    log_a = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt_p = torch.optim.LBFGS([log_a, b], lr=0.2, max_iter=80)

    def _cl_p() -> torch.Tensor:
        opt_p.zero_grad()
        a = torch.exp(log_a.clamp(-3.0, 3.0))
        loss = F.binary_cross_entropy_with_logits(a * z + b, y)
        loss.backward()
        return loss

    opt_p.step(_cl_p)
    return {
        "temperature": round(temp_val, 4),
        "platt_a": round(float(torch.exp(log_a.detach().clamp(-3.0, 3.0)).item()), 4),
        "platt_b": round(float(b.detach().item()), 4),
    }


def _ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    probs = np.clip(probs, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(probs[mask])) - float(np.mean(y[mask])))
    return round(float(ece), 4)


def _calibration_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    pc = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    y_i = y.astype(int)
    auc = round(float(roc_auc_score(y_i, pc)), 4) if len(set(y_i.tolist())) > 1 else None
    brier = round(float(brier_score_loss(y_i, pc)), 4)
    nll = round(float(log_loss(y_i, pc, labels=[0, 1])), 4)
    ece = _ece(pc, y_i)
    # TPR at FPR <= 0.10 (highest threshold with FPR <= 0.10)
    neg = pc[y_i == 0]
    pos = pc[y_i == 1]
    tpr_at_fpr10 = None
    thr_fpr10 = None
    if len(neg) > 0 and len(pos) > 0:
        thr = float(np.quantile(neg, 0.90))
        thr_fpr10 = round(thr, 4)
        tpr_at_fpr10 = round(float(np.mean(pos > thr)), 4)
    return {
        "auc": auc,
        "ece": ece,
        "brier": brier,
        "nll": nll,
        "acc_at_0.5": round(float(np.mean((pc >= 0.5).astype(int) == y_i)), 4),
        "tpr_at_fpr10": tpr_at_fpr10,
        "thr_fpr10": thr_fpr10,
    }


def _eval_pre_exec(
    model: CodeJEPAV27,
    emb: np.ndarray,
    dom0: np.ndarray,
    dom1: np.ndarray,
    topo: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    *,
    use_dom: bool,
) -> tuple[np.ndarray, float, float]:
    zero_ct = torch.zeros((len(emb), CONTRACT_ACTION_DIM), dtype=torch.float32, device=device)
    with torch.no_grad():
        e_t = torch.tensor(emb, device=device)
        d0_t = torch.tensor(dom0, device=device) if use_dom else None
        d1_t = torch.tensor(dom1, device=device)
        tp_t = torch.tensor(topo, device=device)
        out = model.predict(
            code=e_t, dom=d0_t, act_text=e_t, topo=tp_t, contract=zero_ct,
            event_modality="code" if model.cfg.use_code_event_head else "shared",
        )
        z1_tgt = model.target_enc(code=e_t, dom=d1_t)["z_shared"]
        cos_dom = float(F.cosine_similarity(out["z_hat_next"], z1_tgt, dim=-1).mean().item())
        risks = out["event_risk"].cpu().numpy()
    auc = float(roc_auc_score(y, risks)) if len(set(y.astype(int).tolist())) > 1 else 0.5
    return risks, round(auc, 4), round(cos_dom, 4)


def _encode_dataset(enc: FrozenCodeEncoder, rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "emb": enc.encode_texts([r["diff"][:1600] for r in rows], batch_size=32).astype(np.float32),
        "dom0": np.asarray([r["dom_0"] for r in rows], dtype=np.float32),
        "dom1": np.asarray([r["dom_1"] for r in rows], dtype=np.float32),
        "topo": np.asarray([r["topo_24"] for r in rows], dtype=np.float32),
        "y": np.asarray([float(r["exec_fail"]) for r in rows], dtype=np.float32),
        "l1": np.asarray([evaluate_orthogonal_l1_contract_gate(r["diff"])["l1_penalty"] for r in rows], dtype=np.float32),
        "rule": np.asarray([_static_rule_diff_risk(r["diff"]) for r in rows], dtype=np.float32),
    }


def _train_model(
    base_ckpt: Path,
    fs_tr: dict[str, np.ndarray],
    oss_tr: dict[str, np.ndarray],
    old_emb: torch.Tensor,
    old_tp: torch.Tensor,
    old_y: torch.Tensor,
    old_tr_idx: np.ndarray,
    device: torch.device,
    *,
    seed: int = 42,
    epochs: int = 20,
    steps_per_ep: int = 20,
    lr: float = 2.5e-4,
    w_fs: float = 0.30,
    w_oss: float = 0.35,
    w_old: float = 0.35,
) -> CodeJEPAV27:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, _ = CodeJEPAV27.load_checkpoint(base_ckpt, map_location=device)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    fs_e, fs_d0, fs_d1, fs_tp, fs_y = (torch.tensor(fs_tr[k]) for k in ("emb", "dom0", "dom1", "topo", "y"))
    os_e, os_d0, os_d1, os_tp, os_y = (torch.tensor(oss_tr[k]) for k in ("emb", "dom0", "dom1", "topo", "y"))
    zero_c = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32)

    b_fs = min(48, len(fs_tr["y"]))
    b_os = min(48, len(oss_tr["y"]))
    step = 0
    for _ep in range(epochs):
        model.train()
        for _bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss_total = torch.zeros((), device=device)
                if w_fs > 0 and b_fs > 0:
                    ifs = rng.choice(len(fs_tr["y"]), size=b_fs, replace=False)
                    r_fs = model.compute_loss(
                        code_0=fs_e[ifs].to(device),
                        dom_0=fs_d0[ifs].to(device),
                        code_1=fs_e[ifs].to(device),
                        dom_1=fs_d1[ifs].to(device),
                        act_text=fs_e[ifs].to(device),
                        topo=fs_tp[ifs].to(device),
                        contract=zero_c.expand(b_fs, -1).to(device),
                        event_label=fs_y[ifs].to(device),
                        event_modality="code",
                        compute_state_loss=True,
                    )
                    loss_total = loss_total + w_fs * r_fs["loss"]
                if w_oss > 0 and b_os > 0:
                    ios = rng.choice(len(oss_tr["y"]), size=b_os, replace=False)
                    r_os = model.compute_loss(
                        code_0=os_e[ios].to(device),
                        dom_0=os_d0[ios].to(device),
                        code_1=os_e[ios].to(device),
                        dom_1=os_d1[ios].to(device),
                        act_text=os_e[ios].to(device),
                        topo=os_tp[ios].to(device),
                        contract=zero_c.expand(b_os, -1).to(device),
                        event_label=os_y[ios].to(device),
                        event_modality="code",
                        compute_state_loss=True,
                    )
                    loss_total = loss_total + w_oss * r_os["loss"]
                ic = rng.choice(old_tr_idx, size=128, replace=False)
                r_old = model.compute_loss(
                    code_0=old_emb[ic].to(device),
                    act_text=old_emb[ic].to(device),
                    topo=old_tp[ic].to(device),
                    contract=zero_c.expand(len(ic), -1).to(device),
                    event_label=old_y[ic].to(device),
                    event_modality="code",
                    compute_state_loss=False,
                )
                loss_total = loss_total + w_old * r_old["loss"]
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_ema(step / max(1, total_steps))
    model.eval()
    return model


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    fs_rows = _load_jsonl(V29C_FS_JSONL)
    oss_rows = _load_jsonl(V29C_OSS_JSONL)
    fs_tr_rows = [r for r in fs_rows if r["split"] == "train"]
    fs_ood_rows = [r for r in fs_rows if r["split"] == "ood"]
    oss_tr_rows = [r for r in oss_rows if r["split"] == "train"]
    oss_ood_rows = [r for r in oss_rows if r["split"] == "ood"]
    print(
        f"[V2.9c] FS: {len(fs_tr_rows)} tr / {len(fs_ood_rows)} ood | "
        f"Real OSS: {len(oss_tr_rows)} tr / {len(oss_ood_rows)} ood",
        flush=True,
    )

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    fs_tr = _encode_dataset(enc, fs_tr_rows)
    fs_ood = _encode_dataset(enc, fs_ood_rows)
    oss_tr = _encode_dataset(enc, oss_tr_rows)
    oss_ood = _encode_dataset(enc, oss_ood_rows)

    # Retention datasets (no DOM)
    dg = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    c2_eg = enc.encode_texts([d[:1600] for d in dg], batch_size=32).astype(np.float32)
    c2_eb = enc.encode_texts([d[:1600] for d in db], batch_size=32).astype(np.float32)
    c2_tg = np.stack([extract_zero_truncation_diff_topology(d) for d in dg]).astype(np.float32)
    c2_tb = np.stack([extract_zero_truncation_diff_topology(d) for d in db]).astype(np.float32)
    c2_lg = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dg], dtype=np.float32)
    c2_lb = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db], dtype=np.float32)

    m1_items = _load_m1_pairs_cached(enc)
    m1_ea = np.stack([x["ea"] for x in m1_items]).astype(np.float32)
    m1_eb = np.stack([x["eb"] for x in m1_items]).astype(np.float32)
    m1_ta = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    m1_tb = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    by_pid: dict[str, dict[str, str]] = {}
    for ln in (REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    m1_la = np.asarray([evaluate_orthogonal_l1_contract_gate(by_pid[x["pair_id"]]["A"])["l1_penalty"] for x in m1_items], dtype=np.float32)
    m1_lb = np.asarray([evaluate_orthogonal_l1_contract_gate(by_pid[x["pair_id"]]["B"])["l1_penalty"] for x in m1_items], dtype=np.float32)

    sealed_pairs = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))
    sf_emb = enc.encode_texts([p["forward"][:1600] for p in sealed_pairs], batch_size=64).astype(np.float32)
    sr_emb = enc.encode_texts([p["reverse_bug"][:1600] for p in sealed_pairs], batch_size=64).astype(np.float32)
    sf_tp = np.stack([extract_zero_truncation_diff_topology(p["forward"]) for p in sealed_pairs]).astype(np.float32)
    sr_tp = np.stack([extract_zero_truncation_diff_topology(p["reverse_bug"]) for p in sealed_pairs]).astype(np.float32)

    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    c_struct = np.load(OMNI_STRUCT_CACHE, allow_pickle=False)
    old_emb = torch.tensor(np.load(OMNI_EMB_CACHE)["embs"].astype(np.float32))
    old_tp = torch.tensor(c_struct["topo"].astype(np.float32))
    old_y = torch.tensor(c_struct["y_logic"].astype(np.float32))
    old_tr_idx = np.where(~c_struct["is_ood"].astype(bool))[0]

    # Baselines: V2.7c (untrained dom) & previous V2.9 (trained on pre-fix synthetic only)
    m_v27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_v27c = m_v27c.to(device).eval()
    v27c_fs_r, v27c_fs_auc, v27c_fs_cos = _eval_pre_exec(m_v27c, fs_ood["emb"], fs_ood["dom0"], fs_ood["dom1"], fs_ood["topo"], fs_ood["y"], device, use_dom=False)
    _, v27c_fs_dom_auc, _ = _eval_pre_exec(m_v27c, fs_ood["emb"], fs_ood["dom0"], fs_ood["dom1"], fs_ood["topo"], fs_ood["y"], device, use_dom=True)
    v27c_oss_r, v27c_oss_auc, v27c_oss_cos = _eval_pre_exec(m_v27c, oss_ood["emb"], oss_ood["dom0"], oss_ood["dom1"], oss_ood["topo"], oss_ood["y"], device, use_dom=False)
    _, v27c_oss_dom_auc, _ = _eval_pre_exec(m_v27c, oss_ood["emb"], oss_ood["dom0"], oss_ood["dom1"], oss_ood["topo"], oss_ood["y"], device, use_dom=True)

    m_v29, _ = CodeJEPAV27.load_checkpoint(V29_OLD_CKPT, map_location=device)
    m_v29 = m_v29.to(device).eval()
    v29_fs_r, v29_fs_auc, v29_fs_cos = _eval_pre_exec(m_v29, fs_ood["emb"], fs_ood["dom0"], fs_ood["dom1"], fs_ood["topo"], fs_ood["y"], device, use_dom=True)
    v29_oss_r, v29_oss_auc, v29_oss_cos = _eval_pre_exec(m_v29, oss_ood["emb"], oss_ood["dom0"], oss_ood["dom1"], oss_ood["topo"], oss_ood["y"], device, use_dom=True)

    print(
        f"  [Baselines] FS AUC: v27c={v27c_fs_auc:.4f} v29_old={v29_fs_auc:.4f} | "
        f"Real OSS AUC: v27c={v27c_oss_auc:.4f} v29_old={v29_oss_auc:.4f}",
        flush=True,
    )

    # Train V2.9c jointly on CDP-fixed FS + Real OSS runtime DOM + old GitHub commit replay
    print("[V2.9c] Training V2.9c (CDP-fixed FS + Real OSS DOM + 29,380 commit replay) ...", flush=True)
    m_v29c = _train_model(
        V27C_CKPT, fs_tr, oss_tr, old_emb, old_tp, old_y, old_tr_idx, device,
        seed=42, epochs=20, steps_per_ep=20, lr=2.5e-4, w_fs=0.30, w_oss=0.35, w_old=0.35,
    )
    peak_vram_mb = round((torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1)

    v29c_fs_r, v29c_fs_auc, v29c_fs_cos = _eval_pre_exec(m_v29c, fs_ood["emb"], fs_ood["dom0"], fs_ood["dom1"], fs_ood["topo"], fs_ood["y"], device, use_dom=True)
    v29c_oss_r, v29c_oss_auc, v29c_oss_cos = _eval_pre_exec(m_v29c, oss_ood["emb"], oss_ood["dom0"], oss_ood["dom1"], oss_ood["topo"], oss_ood["y"], device, use_dom=True)

    # Per-split calibration: fit temperature + Platt on STRICTLY SEPARATE validation set (train apps are NOT test;
    # here we use a 4-app/4-app split of the 8 real OSS train apps via cross-validation inside `train`, never touching OOD!)
    # Better yet: fit on `oss_tr` OOD predictions from a 2-fold app-disjoint split inside train so logits mimic real unseen OOD variance!
    oss_tr_apps = sorted({r["app"] for r in oss_tr_rows})
    half = len(oss_tr_apps) // 2
    oof_probs, oof_y = [], []
    for fi, val_apps in enumerate((set(oss_tr_apps[:half]), set(oss_tr_apps[half:]))):
        sub_tr_idx = [i for i, r in enumerate(oss_tr_rows) if r["app"] not in val_apps]
        sub_va_idx = [i for i, r in enumerate(oss_tr_rows) if r["app"] in val_apps]
        sub_oss_tr = {k: v[sub_tr_idx] for k, v in oss_tr.items()}
        sub_oss_va = {k: v[sub_va_idx] for k, v in oss_tr.items()}
        m_fold = _train_model(
            V27C_CKPT, fs_tr, sub_oss_tr, old_emb, old_tp, old_y, old_tr_idx, device,
            seed=100 + fi, epochs=15, steps_per_ep=16, lr=2.5e-4, w_fs=0.30, w_oss=0.35, w_old=0.35,
        )
        pr_va, _, _ = _eval_pre_exec(m_fold, sub_oss_va["emb"], sub_oss_va["dom0"], sub_oss_va["dom1"], sub_oss_va["topo"], sub_oss_va["y"], device, use_dom=True)
        oof_probs.append(pr_va)
        oof_y.append(sub_oss_va["y"])
    oof_p_arr = np.concatenate(oof_probs)
    oof_y_arr = np.concatenate(oof_y)
    cal_params = _fit_temperature_and_platt(oof_p_arr, oof_y_arr)
    temp, pa, pb = cal_params["temperature"], cal_params["platt_a"], cal_params["platt_b"]

    def _apply_temp(p: np.ndarray) -> np.ndarray:
        return _sigmoid(_logit(p) / temp)

    def _apply_platt(p: np.ndarray) -> np.ndarray:
        return _sigmoid(pa * _logit(p) + pb)

    # Also fit a dedicated calibration on old GitHub commit OOD validation split (no DOM) -> check on 11 sealed repos!
    old_ood_idx = np.where(c_struct["is_ood"].astype(bool))[0]
    old_ood_r = _score_code(m_v29c, old_emb[old_ood_idx].numpy(), old_tp[old_ood_idx].numpy(), device)
    old_ood_y = old_y[old_ood_idx].numpy()
    cal_code_params = _fit_temperature_and_platt(old_ood_r, old_ood_y)

    # Targeted LOBFO audit on the two critical families: `bug_fe_css_clip_overflow` (now FIXED!) and `bug_be_silent_except_pass`
    lobfo_target: dict[str, Any] = {}
    for held in ("bug_fe_css_clip_overflow", "bug_be_silent_except_pass"):
        sub_idx = [i for i, r in enumerate(fs_tr_rows) if r["mutation"] != held]
        sub_fs_tr = {k: v[sub_idx] for k, v in fs_tr.items()}
        m_lo = _train_model(
            V27C_CKPT, sub_fs_tr, oss_tr, old_emb, old_tp, old_y, old_tr_idx, device,
            seed=42, epochs=20, steps_per_ep=20, lr=2.5e-4, w_fs=0.30, w_oss=0.35, w_old=0.35,
        )
        pr_lo, _, _ = _eval_pre_exec(m_lo, fs_ood["emb"], fs_ood["dom0"], fs_ood["dom1"], fs_ood["topo"], fs_ood["y"], device, use_dom=True)
        pr_lo_t = _apply_temp(pr_lo)
        pr_lo_p = _apply_platt(pr_lo)
        clean_i = [i for i, r in enumerate(fs_ood_rows) if r["exec_fail"] == 0]
        held_i = [i for i, r in enumerate(fs_ood_rows) if r["mutation"] == held]
        yy = np.asarray([0] * len(clean_i) + [1] * len(held_i))
        ss_raw = np.concatenate([pr_lo[clean_i], pr_lo[held_i]])
        ss_t = np.concatenate([pr_lo_t[clean_i], pr_lo_t[held_i]])
        ss_p = np.concatenate([pr_lo_p[clean_i], pr_lo_p[held_i]])
        lobfo_target[held] = {
            "raw_auc": round(float(roc_auc_score(yy, ss_raw)), 4),
            "clean_mean_raw": round(float(np.mean(pr_lo[clean_i])), 4),
            "held_mean_raw": round(float(np.mean(pr_lo[held_i])), 4),
            "clean_mean_temp": round(float(np.mean(pr_lo_t[clean_i])), 4),
            "held_mean_temp": round(float(np.mean(pr_lo_t[held_i])), 4),
            "clean_mean_platt": round(float(np.mean(pr_lo_p[clean_i])), 4),
            "held_mean_platt": round(float(np.mean(pr_lo_p[held_i])), 4),
            "recall_at_0.5_raw": round(float(np.mean(pr_lo[held_i] >= 0.5)), 4),
            "recall_at_0.5_temp": round(float(np.mean(pr_lo_t[held_i] >= 0.5)), 4),
            "recall_at_0.5_platt": round(float(np.mean(pr_lo_p[held_i] >= 0.5)), 4),
        }
        del m_lo

    # Per-mutation breakdowns
    fs_clean_mean = float(np.mean([v29c_fs_r[i] for i, r in enumerate(fs_ood_rows) if r["exec_fail"] == 0]))
    fs_by_mut: dict[str, dict[str, Any]] = {}
    for mut in sorted({r["mutation"] for r in fs_ood_rows}):
        ii = [i for i, r in enumerate(fs_ood_rows) if r["mutation"] == mut]
        fs_by_mut[mut] = {
            "exec_fail_rate": round(float(np.mean(fs_ood["y"][ii])), 2),
            "v29_old_mean": round(float(np.mean(v29_fs_r[ii])), 4),
            "v29c_mean": round(float(np.mean(v29c_fs_r[ii])), 4),
        }

    oss_by_mut: dict[str, dict[str, Any]] = {}
    for mut in sorted({r["mutation"] for r in oss_ood_rows}):
        ii = [i for i, r in enumerate(oss_ood_rows) if r["mutation"] == mut]
        oss_by_mut[mut] = {
            "count": len(ii),
            "exec_fail_rate": round(float(np.mean(oss_ood["y"][ii])), 4),
            "static_rule_mean": round(float(np.mean(oss_ood["rule"][ii])), 4),
            "v27c_mean": round(float(np.mean(v27c_oss_r[ii])), 4),
            "v29_old_mean": round(float(np.mean(v29_oss_r[ii])), 4),
            "v29c_mean": round(float(np.mean(v29c_oss_r[ii])), 4),
        }

    # Retention check across 11 sealed repos, M4-C2, M1 CF-120
    sf29c, sr29c = _score_code(m_v29c, sf_emb, sf_tp, device), _score_code(m_v29c, sr_emb, sr_tp, device)
    c2g, c2b = _score_code(m_v29c, c2_eg, c2_tg, device), _score_code(m_v29c, c2_eb, c2_tb, device)
    m1a, m1b = _score_code(m_v29c, m1_ea, m1_ta, device), _score_code(m_v29c, m1_eb, m1_tb, device)

    # Save V2.9c checkpoint with calibration parameters embedded in metadata!
    w_diff = float(sum((p1 - p2).abs().sum().item() for p1, p2 in zip(m_v29c.online_enc.dom_branch.parameters(), m_v27c.online_enc.dom_branch.parameters())))
    m_v29c.save_checkpoint(
        OUT_CKPT,
        extra={
            "version": "v2.9c_real_oss_dom_cdp_fixed_calibrated",
            "warm_started_from": "code_jepa_v27c.pt",
            "peak_vram_mb": peak_vram_mb,
            "dom_calibration": cal_params,
            "code_calibration": cal_code_params,
            "zero_ood_app_overlap": True,
        },
    )

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        "dom_branch_weight_l1_delta": round(w_diff, 4),
        "fs_ood_4apps_cdp_fixed": {
            "n_transitions": len(fs_ood_rows),
            "fail_rate": round(float(np.mean(fs_ood["y"])), 4),
            "static_rule_auc": round(float(roc_auc_score(fs_ood["y"], fs_ood["rule"])), 4),
            "l1_gate_only_auc": round(float(roc_auc_score(fs_ood["y"], fs_ood["l1"])), 4),
            "v27c_code_only_auc": v27c_fs_auc,
            "v27c_untrained_dom_auc": v27c_fs_dom_auc,
            "v29_old_auc": v29_fs_auc,
            "v29c_code_plus_dom0_auc": v29c_fs_auc,
            "v29c_plus_ortho_l1_auc": round(float(roc_auc_score(fs_ood["y"], _combine_l1(v29c_fs_r, fs_ood["l1"]))), 4),
            "latent_cos_dom1": {"v27c": v27c_fs_cos, "v29_old": v29_fs_cos, "v29c": v29c_fs_cos},
            "v29c_clean_mean_risk": round(fs_clean_mean, 4),
            "by_mutation": fs_by_mut,
        },
        "real_oss_ood_13apps": {
            "n_apps": len({r["app"] for r in oss_ood_rows}),
            "n_transitions": len(oss_ood_rows),
            "fail_rate": round(float(np.mean(oss_ood["y"])), 4),
            "static_rule_auc": round(float(roc_auc_score(oss_ood["y"], oss_ood["rule"])), 4),
            "l1_gate_only_auc": round(float(roc_auc_score(oss_ood["y"], oss_ood["l1"])), 4),
            "v27c_code_only_auc": v27c_oss_auc,
            "v27c_untrained_dom_auc": v27c_oss_dom_auc,
            "v29_old_auc": v29_oss_auc,
            "v29c_code_plus_dom0_auc": v29c_oss_auc,
            "v29c_plus_ortho_l1_auc": round(float(roc_auc_score(oss_ood["y"], _combine_l1(v29c_oss_r, oss_ood["l1"]))), 4),
            "latent_cos_dom1": {"v27c": v27c_oss_cos, "v29_old": v29_oss_cos, "v29c": v29c_oss_cos},
            "by_mutation": oss_by_mut,
        },
        "calibration": {
            "dom_fit_method": "2-fold app-disjoint OOF inside oss_train (zero test leakage)",
            "dom_params": cal_params,
            "real_oss_ood_raw": _calibration_metrics(v29c_oss_r, oss_ood["y"]),
            "real_oss_ood_temp_scaled": _calibration_metrics(_apply_temp(v29c_oss_r), oss_ood["y"]),
            "real_oss_ood_platt_scaled": _calibration_metrics(_apply_platt(v29c_oss_r), oss_ood["y"]),
            "fs_ood_raw": _calibration_metrics(v29c_fs_r, fs_ood["y"]),
            "fs_ood_temp_scaled": _calibration_metrics(_apply_temp(v29c_fs_r), fs_ood["y"]),
            "fs_ood_platt_scaled": _calibration_metrics(_apply_platt(v29c_fs_r), fs_ood["y"]),
            "code_no_dom_fit_method": "old 4-repo OOD (werkzeug/serde/gin/zod)",
            "code_params": cal_code_params,
            "sealed_11repos_raw": _calibration_metrics(np.concatenate([sf29c, sr29c]), np.asarray([0] * len(sf29c) + [1] * len(sr29c))),
            "sealed_11repos_temp_scaled": _calibration_metrics(
                _sigmoid(_logit(np.concatenate([sf29c, sr29c])) / cal_code_params["temperature"]),
                np.asarray([0] * len(sf29c) + [1] * len(sr29c)),
            ),
            "sealed_11repos_platt_scaled": _calibration_metrics(
                _sigmoid(cal_code_params["platt_a"] * _logit(np.concatenate([sf29c, sr29c])) + cal_code_params["platt_b"]),
                np.asarray([0] * len(sf29c) + [1] * len(sr29c)),
            ),
        },
        "lobfo_targeted_audit": lobfo_target,
        "retention_checks_no_dom": {
            "sealed_11repos_trunc1600_acc": _pair_acc(sf29c, sr29c),
            "sealed_11repos_trunc1600_auc": _pair_auc(sf29c, sr29c),
            "m4c2_clean_acc": _pair_acc(c2g, c2b),
            "m4c2_plus_l1_acc": _pair_acc(_combine_l1(c2g, c2_lg), _combine_l1(c2b, c2_lb)),
            "m1_cf120_clean_acc": _pair_acc(m1a, m1b),
            "m1_cf120_plus_l1_acc": _pair_acc(_combine_l1(m1a, m1_la), _combine_l1(m1b, m1_lb)),
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.9c REAL OSS DOM + CALIBRATION SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
