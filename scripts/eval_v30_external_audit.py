"""V3.0 External Non-Template Audit & F1-F4 Falsification Gate Check.

Evaluates the newly trained `data/code_jepa_v30_omni.pt` across EVERY external zero-overlap
benchmark NOT included in `train_v30_omni_world_model.py`:
  1) 13 Real OSS OOD Web Apps (`104` rows, `dom_0` padded 16d->20d with `clipped_count=0`
     compat — vs `V2.9c 0.9616` / `static_rule 0.6278`)
  2) 11 Sealed External Repos (`250` real pairs, `multihunk_6` — vs `V2.8b 0.9279` / `V2.7c 0.8783`)
  3) `M4-C2` Short Subtle Regressions (`24` pairs — vs `V2.7c 0.7500 / +L1 0.7917`)
  4) `M1 CF-120` Counterfactuals (`120` pairs — vs `V2.7c +L1 0.9333` / `tri_expert +L1 0.9000`)
  5) `more-itertools` 16 Real Executable Commits (`good_rc==0, bad_rc!=0` — vs `static_rule 0.7500`)

Also checks preregistered `F1–F4` falsification gates from `docs/v30/preregistration.yaml`
and saves `docs/v30/v30_external_audit.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import SUBTLE_PAIRS  # noqa: E402
from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    extract_zero_truncation_diff_topology,
    split_diff_into_multi_hunks,
)
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from jepa_world_model.v27_world_model import evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    V28_SEALED_JSONL,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
)


def _combine_l1(neural: np.ndarray, l1_pen: np.ndarray) -> np.ndarray:
    """V3.1 probabilistic Noisy-OR orthogonal L1 fusion (matches score_with_orthogonal_l1)."""
    n = np.clip(neural, 0.0, 1.0)
    l = np.clip(l1_pen, 0.0, 1.0)
    return np.clip(1.0 - (1.0 - n) * (1.0 - l), 0.0, 1.0)

V30_CKPT = REPO_ROOT / "data" / "code_jepa_v30_omni.pt"
V30_REPORT = REPO_ROOT / "docs" / "v30" / "v30_ablation_report.json"
OSS_JSONL = REPO_ROOT / "data" / "v29c_real_oss_dom_corpus.jsonl"
MI_BENCH_JSON = REPO_ROOT / "docs" / "v29" / "real_oss_exec_benchmark.json"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30_external_audit.json"


def _encode_hunks_tensor(enc: FrozenCodeEncoder, diffs: list[str], max_hunks: int = 6) -> tuple[np.ndarray, np.ndarray]:
    flat: list[str] = []
    spans: list[tuple[int, int]] = []
    for d in diffs:
        hs = split_diff_into_multi_hunks(d, max_hunks=max_hunks) or [(d or "empty")[:1200]]
        s = len(flat)
        flat.extend(hs[:max_hunks])
        spans.append((s, len(flat)))
    embs = enc.encode_texts(flat, batch_size=32).astype(np.float32)
    out = np.zeros((len(diffs), max_hunks, 768), dtype=np.float32)
    mask = np.zeros((len(diffs), max_hunks), dtype=bool)
    for i, (s, e) in enumerate(spans):
        k = min(max_hunks, e - s)
        out[i, :k] = embs[s : s + k]
        mask[i, :k] = True
    return out, mask


def _score_v30_code(
    model: OmniWorldJEPAV3,
    hunks: np.ndarray,
    hmask: np.ndarray,
    topo: np.ndarray,
    device: torch.device,
    *,
    event_modality: str = "code",
    dom: np.ndarray | None = None,
) -> np.ndarray:
    risks: list[np.ndarray] = []
    bs = 64
    with torch.no_grad():
        for s in range(0, len(hunks), bs):
            e = s + bs
            ht = torch.tensor(hunks[s:e], device=device)
            hm = torch.tensor(hmask[s:e], device=device)
            tp = torch.tensor(topo[s:e], device=device)
            dt = torch.tensor(dom[s:e], device=device) if dom is not None else None
            out = model.predict(
                code=ht,
                code_hunk_mask=hm,
                dom=dt,
                act_code=ht,
                act_hunk_mask=hm,
                topo=tp,
                event_modality=event_modality,
            )
            risks.append(out["event_risk"].cpu().numpy())
    return np.concatenate(risks)


def _pad_dom_16_to_20(dom16: np.ndarray) -> np.ndarray:
    out = np.zeros((len(dom16), 20), dtype=np.float32)
    out[:, : min(16, dom16.shape[1])] = dom16[:, : min(16, dom16.shape[1])]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="V3.0/V3.0d External Audit & F1-F4 Falsification Gate Check.")
    parser.add_argument("--ckpt", type=Path, default=V30_CKPT)
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, extra = OmniWorldJEPAV3.load_checkpoint(args.ckpt, map_location=device)
    model = model.to(device).eval()
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    # 1. 13 Real OSS OOD Web Apps (104 rows, dom_0 padded 16d->20d)
    oss_ood = [r for r in _load_jsonl(OSS_JSONL) if r["split"] == "ood"]
    oss_diffs = [r["diff"] for r in oss_ood]
    oss_h, oss_hm = _encode_hunks_tensor(enc, oss_diffs, max_hunks=6)
    oss_tp = np.asarray([r["topo_24"] for r in oss_ood], dtype=np.float32)
    oss_d0 = _pad_dom_16_to_20(np.asarray([r["dom_0"] for r in oss_ood], dtype=np.float32))
    oss_y = np.asarray([float(r["exec_fail"]) for r in oss_ood], dtype=np.float32)
    oss_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in oss_diffs], dtype=np.float32)
    r_oss_dom = _score_v30_code(model, oss_h, oss_hm, oss_tp, device, event_modality="dom", dom=oss_d0)
    r_oss_code = _score_v30_code(model, oss_h, oss_hm, oss_tp, device, event_modality="code", dom=None)

    # 2. 11 Sealed External Repos (250 pairs, zero-trunc multihunk_6)
    sealed = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))
    df, dr = [p["forward"] for p in sealed], [p["reverse_bug"] for p in sealed]
    sf_h, sf_hm = _encode_hunks_tensor(enc, df, max_hunks=6)
    sr_h, sr_hm = _encode_hunks_tensor(enc, dr, max_hunks=6)
    sf_t = np.stack([extract_zero_truncation_diff_topology(d) for d in df]).astype(np.float32)
    sr_t = np.stack([extract_zero_truncation_diff_topology(d) for d in dr]).astype(np.float32)
    sf_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in df], dtype=np.float32)
    sr_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dr], dtype=np.float32)
    s_sf = _score_v30_code(model, sf_h, sf_hm, sf_t, device, event_modality="code")
    s_sr = _score_v30_code(model, sr_h, sr_hm, sr_t, device, event_modality="code")
    multi_i = [i for i, p in enumerate(sealed) if p["forward"].count("diff --git ") > 1 or p["forward"].count("--- ") > 1]
    long_i = [i for i, p in enumerate(sealed) if len(p["forward"]) > 1600]

    # 3. M4-C2 Short Subtle (24 pairs)
    dg = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    cg_h, cg_hm = _encode_hunks_tensor(enc, dg, max_hunks=6)
    cb_h, cb_hm = _encode_hunks_tensor(enc, db, max_hunks=6)
    cg_t = np.stack([extract_zero_truncation_diff_topology(d) for d in dg]).astype(np.float32)
    cb_t = np.stack([extract_zero_truncation_diff_topology(d) for d in db]).astype(np.float32)
    cg_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dg], dtype=np.float32)
    cb_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db], dtype=np.float32)
    s_cg = _score_v30_code(model, cg_h, cg_hm, cg_t, device, event_modality="code")
    s_cb = _score_v30_code(model, cb_h, cb_hm, cb_t, device, event_modality="code")

    # 4. M1 CF-120 (120 pairs)
    m1_items = _load_m1_pairs_cached(enc)
    by_pid: dict[str, dict[str, str]] = {}
    for ln in (REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    da = [by_pid[x["pair_id"]]["A"] for x in m1_items]
    db1 = [by_pid[x["pair_id"]]["B"] for x in m1_items]
    ma_h, ma_hm = _encode_hunks_tensor(enc, da, max_hunks=6)
    mb_h, mb_hm = _encode_hunks_tensor(enc, db1, max_hunks=6)
    ma_t = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    mb_t = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    ma_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in da], dtype=np.float32)
    mb_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db1], dtype=np.float32)
    s_ma = _score_v30_code(model, ma_h, ma_hm, ma_t, device, event_modality="code")
    s_mb = _score_v30_code(model, mb_h, mb_hm, mb_t, device, event_modality="code")

    # 5. more-itertools 16 real executable pairs (re-extracted directly via git from sealed repo)
    import subprocess
    mi_repo = REPO_ROOT / "data" / "sealed_external" / "more-itertools__more-itertools"
    mi_meta = json.loads(MI_BENCH_JSON.read_text(encoding="utf-8"))
    mi_g, mi_b = [], []
    for item in mi_meta["per_commit"]:
        sha = item["sha"]
        files_out = subprocess.run(["git", "diff-tree", "--no-commit-id", "--name-only", "-r", sha], cwd=str(mi_repo), capture_output=True, text=True).stdout
        src = [f.strip() for f in files_out.splitlines() if f.strip().startswith("more_itertools/") and f.strip().endswith(".py")]
        mi_g.append(subprocess.run(["git", "diff", f"{sha}^", sha, "--", *src], cwd=str(mi_repo), capture_output=True, text=True, errors="replace").stdout)
        mi_b.append(subprocess.run(["git", "diff", sha, f"{sha}^", "--", *src], cwd=str(mi_repo), capture_output=True, text=True, errors="replace").stdout)
    mig_h, mig_hm = _encode_hunks_tensor(enc, mi_g, max_hunks=6)
    mib_h, mib_hm = _encode_hunks_tensor(enc, mi_b, max_hunks=6)
    mig_t = np.stack([extract_zero_truncation_diff_topology(d) for d in mi_g]).astype(np.float32)
    mib_t = np.stack([extract_zero_truncation_diff_topology(d) for d in mi_b]).astype(np.float32)
    s_mig = _score_v30_code(model, mig_h, mig_hm, mig_t, device, event_modality="code")
    s_mib = _score_v30_code(model, mib_h, mib_hm, mib_t, device, event_modality="code")

    # Directly evaluate Visual V2.6b (363 OOD) & Terminal BGE (5,479 OOD) on the target checkpoint
    v26_npz = REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz"
    bge_npz = REPO_ROOT / "data" / "github_commits_bge_clean_v2.npz"
    v26 = np.load(v26_npz, allow_pickle=False)
    v_patches = torch.tensor(v26["state_patches"], dtype=torch.float32)
    v_hunks = torch.tensor(v26["edge_hunks"], dtype=torch.float32)
    v_hmask = torch.tensor(v26["edge_hunk_mask"], dtype=torch.bool)
    v_topo = torch.tensor(v26["edge_topo"], dtype=torch.float32)
    v_es = v26["edge_s"]
    v_y = v26["edge_broken"].astype(np.float32)
    v_ood = np.where(v26["edge_ood"])[0]
    vis_preds: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(v_ood), 64):
            idx = v_ood[s : s + 64]
            out_v = model.predict(
                vis_patches=v_patches[v_es[idx]].to(device),
                act_code=v_hunks[idx].to(device),
                act_hunk_mask=v_hmask[idx].to(device),
                topo=v_topo[idx].to(device),
                event_modality="visual",
            )
            vis_preds.append(out_v["event_risk"].cpu().numpy())
    vis_v26b_auc = round(float(roc_auc_score(v_y[v_ood], np.concatenate(vis_preds))), 4)

    bge = np.load(bge_npz, allow_pickle=False)
    n_bge = len(bge["y_step"])
    n_bge_tr = int(n_bge * 0.80)
    b_s0 = torch.tensor(bge["s_sem"].astype(np.float32))
    b_sn = torch.tensor(bge["s_num"].astype(np.float32))
    b_an = torch.tensor(bge["a_num"].astype(np.float32))
    b_a_raw = torch.tensor(bge["a_sem"].astype(np.float32))
    b_a_pad = torch.cat([b_a_raw, torch.zeros((n_bge, 768 - b_a_raw.shape[1]), dtype=torch.float32)], dim=-1)
    b_topo_pad = torch.zeros((n_bge, 24), dtype=torch.float32)
    b_y = bge["y_step"].astype(np.float32)
    b_ood = np.arange(n_bge_tr, n_bge)
    use_term_num = bool(getattr(model.cfg, "enable_term_telemetry_adapter", False))
    term_preds: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(b_ood), 256):
            idx = b_ood[s : s + 256]
            out_t = model.predict(
                term=b_s0[idx].to(device),
                term_num=b_sn[idx].to(device) if use_term_num else None,
                term_act_num=b_an[idx].to(device) if use_term_num else None,
                act_code=b_a_pad[idx].to(device),
                topo=b_topo_pad[idx].to(device),
                event_modality="terminal",
            )
            term_preds.append(out_t["event_risk"].cpu().numpy())
    term_bge_auc = round(float(roc_auc_score(b_y[b_ood], np.concatenate(term_preds))), 4)

    # Directly evaluate quad-modal OOD (F2, F3 r_eff, F3 ECE) & live peak VRAM (F4) on target checkpoint
    quad_npz_path = REPO_ROOT / "data" / "v30_quad_modal_cache.npz"
    quad = np.load(quad_npz_path, allow_pickle=False)
    h1_ood = np.where(quad["h1_ood"])[0]
    q_code = torch.tensor(quad["h1_code"][h1_ood].astype(np.float32), device=device)
    q_cmask = torch.tensor(quad["h1_cmask"][h1_ood].astype(bool), device=device)
    q_topo = torch.tensor(quad["h1_topo"][h1_ood].astype(np.float32), device=device)
    q_dom = torch.tensor(quad["h1_dom0"][h1_ood].astype(np.float32), device=device)
    q_t0 = torch.tensor(quad["h1_t0"][h1_ood].astype(np.float32), device=device)
    q_png = torch.tensor(quad["png_patches"][quad["h1_p0"][h1_ood]].astype(np.float32), device=device)
    q_y = quad["h1_y"][h1_ood].astype(np.float32)

    def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = max(1, len(labels))
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
            if np.any(mask):
                ece += (float(np.sum(mask)) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(labels[mask])))
        return round(float(ece), 4)

    with torch.no_grad():
        out_q_code = model.predict(
            code=q_code,
            code_hunk_mask=q_cmask,
            act_code=q_code,
            act_hunk_mask=q_cmask,
            topo=q_topo,
            event_modality="dom",
        )
        out_q_all4 = model.predict(
            code=q_code,
            code_hunk_mask=q_cmask,
            term=q_t0,
            dom=q_dom,
            vis_patches=q_png,
            act_code=q_code,
            act_hunk_mask=q_cmask,
            topo=q_topo,
            event_modality="dom",
        )
        q_code_probs = out_q_code["event_risk"].cpu().numpy()
        q_all4_probs = out_q_all4["event_risk"].cpu().numpy()
        q_all4_raw_probs = torch.sigmoid(out_q_all4["event_logit"].float()).cpu().numpy()
        z_ood_q = out_q_all4["z_shared"].float()
        z_c = z_ood_q - z_ood_q.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(z_c)
        p_sv = (sv ** 2) / (sv ** 2).sum().clamp(min=1e-12)
        r_eff_raw = round(float(torch.exp(-(p_sv * torch.log(p_sv.clamp(min=1e-12))).sum()).item()), 2)

    q_code_auc = round(float(roc_auc_score(q_y, q_code_probs)), 4)
    q_all4_auc = round(float(roc_auc_score(q_y, q_all4_probs)), 4)
    ece_raw = _compute_ece(q_all4_raw_probs, q_y)
    ece_cal = _compute_ece(q_all4_probs, q_y)
    live_peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    gates = {
        "F1_no_neg_transfer_vis_vs_v26b_0.9552": bool(vis_v26b_auc >= 0.9352),
        "F1_no_neg_transfer_term_vs_p2_0.8164": bool(term_bge_auc >= 0.7964),
        "F1_no_neg_transfer_sealed11_vs_v28b_0.9279": bool(_pair_auc(s_sf, s_sr) >= 0.9079),
        "F1_no_neg_transfer_m4c2_vs_v27c_0.7500": bool(_pair_acc(s_cg, s_cb) >= 0.7300),
        "F1_no_neg_transfer_m1_l1_vs_0.9000": bool(_pair_acc(_combine_l1(s_ma, ma_l), _combine_l1(s_mb, mb_l)) >= 0.8800),
        "F2_quad_beats_code_only": bool(q_all4_auc >= q_code_auc),
        "F3_reff_ge_12": bool(r_eff_raw >= 12.0),
        "F3_ece_improved_on_quad": bool(ece_cal <= ece_raw),
        "F4_vram_under_8192mib": bool(live_peak_vram_mib < 8192.0),
    }

    audit = {
        "elapsed_sec": round(time.time() - t0, 1),
        "checkpoint": str(args.ckpt),
        "gates_measured_directly_on_checkpoint": True,
        "peak_vram_mib": live_peak_vram_mib,
        "r_eff_raw": r_eff_raw,
        "quad_modal_ood": {
            "n_rows": int(len(h1_ood)),
            "code_only_auc": q_code_auc,
            "quad_all4_auc": q_all4_auc,
            "ece_raw": ece_raw,
            "ece_calibrated": ece_cal,
        },
        "visual_v26b_363_auc": vis_v26b_auc,
        "terminal_bge_5479_auc": term_bge_auc,
        "terminal_uses_numeric_adapter": use_term_num,
        "real_oss_ood_13apps_dom": {
            "v30_dom_head_auc": round(float(roc_auc_score(oss_y, r_oss_dom)), 4),
            "v30_dom_plus_l1_auc": round(float(roc_auc_score(oss_y, _combine_l1(r_oss_dom, oss_l1))), 4),
            "v30_code_head_no_dom_auc": round(float(roc_auc_score(oss_y, r_oss_code)), 4),
        },
        "sealed_11repos_multihunk": {
            "all_acc": _pair_acc(s_sf, s_sr),
            "all_auc": _pair_auc(s_sf, s_sr),
            "plus_l1_acc": _pair_acc(_combine_l1(s_sf, sf_l), _combine_l1(s_sr, sr_l)),
            "multi_file_auc": _pair_auc(s_sf[multi_i], s_sr[multi_i]),
            "long_gt_1600c_auc": _pair_auc(s_sf[long_i], s_sr[long_i]),
        },
        "m4c2_subtle_24pairs": {
            "neural_acc": _pair_acc(s_cg, s_cb),
            "neural_auc": _pair_auc(s_cg, s_cb),
            "plus_l1_acc": _pair_acc(_combine_l1(s_cg, cg_l), _combine_l1(s_cb, cb_l)),
        },
        "m1_cf120_120pairs": {
            "neural_acc": _pair_acc(s_ma, s_mb),
            "neural_auc": _pair_auc(s_ma, s_mb),
            "plus_l1_acc": _pair_acc(_combine_l1(s_ma, ma_l), _combine_l1(s_mb, mb_l)),
        },
        "more_itertools_16exec_pairs": {
            "neural_acc": _pair_acc(s_mig, s_mib),
            "neural_auc": _pair_auc(s_mig, s_mib),
        },
        "falsification_gates": gates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
