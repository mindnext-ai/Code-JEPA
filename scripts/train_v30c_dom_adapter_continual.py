"""V3.0c Surgical DOM-Adapter Continual Training (`OmniWorldJEPAV3`).

Starts from `data/code_jepa_v30_omni.pt` (leaving `v30` and `v30b` untouched; saves to
`data/code_jepa_v30c_omni.pt`). Freezes EVERY non-DOM parameter and updates ONLY:
  - `model.online_enc.dom_branch`
  - `model.online_enc.to_shared["dom"]`
  - `model.next_branch_heads["dom"]`
  - `model.event_heads["dom"]`
(`event_log_temps["dom"]` is kept frozen during AdamW and calibrated post-hoc via LBFGS
strictly on train logits.)

Because no DOM submodule executes when `dom is None` and `event_modality in {"code", "visual",
"terminal"}`, all non-DOM benchmarks (`S1`, `S2`, `S3`, `S7` 43-pair executable OSS, `Visual V2.6b`,
`4-Repo Code`, `Terminal BGE`, `kNN OOD`) are mathematically guaranteed to incur `0.0000` forgetting.

Saves raw report to `docs/v30/v30c_dom_adapter_report.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import SUBTLE_PAIRS  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from jepa_world_model.v27_world_model import evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v27_m3c import _load_or_build_omni_struct_features  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import V28_SEALED_JSONL, _group_sealed_pairs, _load_jsonl  # noqa: E402
from train_v30b_oss_dom_continual import (  # noqa: E402
    BASE_V30_CKPT,
    BGE_NPZ,
    CAND_MUTS,
    M1_JSONL,
    OMNI_EMB_NPZ,
    OSS_JSONL,
    QUAD_JSONL,
    QUAD_NPZ,
    V26_NPZ,
    _atomic_write_json,
    _calibrate_temperatures_on_train,
    _count_diff_files,
    _encode_hunks,
    _evaluate_model,
    _pad_dom_to_20,
    _validate_quad_cache,
)

OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v30c_omni.pt"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30c_dom_adapter_report.json"


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seed = 42
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # 1. Load real OSS DOM split (strictly 0% app overlap)
    oss_rows = _load_jsonl(OSS_JSONL)
    oss_tr_rows = [r for r in oss_rows if r["split"] == "train"]
    oss_ood_rows = [r for r in oss_rows if r["split"] == "ood"]
    tr_apps = {r["app"] for r in oss_tr_rows}
    ood_apps_s4 = {r["app"] for r in oss_ood_rows}
    assert not (tr_apps & ood_apps_s4), f"OSS DOM overlap: {tr_apps & ood_apps_s4}"

    oss_tr_diffs = [_canonicalize_diff(r["diff"]) for r in oss_tr_rows]
    oss_ood_diffs = [_canonicalize_diff(r["diff"]) for r in oss_ood_rows]
    oss_tr_d0 = _pad_dom_to_20(np.asarray([r["dom_0"] for r in oss_tr_rows], dtype=np.float32))
    oss_tr_d1 = _pad_dom_to_20(np.asarray([r["dom_1"] for r in oss_tr_rows], dtype=np.float32))
    oss_tr_tp = np.asarray([r["topo_24"] for r in oss_tr_rows], dtype=np.float32)
    oss_tr_y = np.asarray([float(r["exec_fail"]) for r in oss_tr_rows], dtype=np.float32)
    oss_tr_rew = (1.0 - oss_tr_y).astype(np.float32)

    oss_ood_d0 = _pad_dom_to_20(np.asarray([r["dom_0"] for r in oss_ood_rows], dtype=np.float32))
    oss_ood_tp = np.asarray([r["topo_24"] for r in oss_ood_rows], dtype=np.float32)
    oss_ood_y = np.asarray([float(r["exec_fail"]) for r in oss_ood_rows], dtype=np.float32)
    oss_ood_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in oss_ood_diffs], dtype=np.float32)

    # 2. Pre-encode diffs once with frozen UniXcoder
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    oss_tr_c, oss_tr_cm = _encode_hunks(enc, oss_tr_diffs)
    oss_ood_c, oss_ood_cm = _encode_hunks(enc, oss_ood_diffs)

    sealed = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))
    s1_f = [_canonicalize_diff(p["forward"]) for p in sealed]
    s1_r = [_canonicalize_diff(p["reverse_bug"]) for p in sealed]
    s1_fh, s1_fhm = _encode_hunks(enc, s1_f)
    s1_rh, s1_rhm = _encode_hunks(enc, s1_r)
    s1_ft = np.stack([extract_zero_truncation_diff_topology(d) for d in s1_f]).astype(np.float32)
    s1_rt = np.stack([extract_zero_truncation_diff_topology(d) for d in s1_r]).astype(np.float32)
    s1_fl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s1_f], dtype=np.float32)
    s1_rl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s1_r], dtype=np.float32)
    s1_multi = [i for i, p in enumerate(sealed) if _count_diff_files(p["forward"]) > 1]
    s1_long = [i for i, p in enumerate(sealed) if len(p["forward"]) > 1600]

    s2_g = [_canonicalize_diff(compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html")) for p in SUBTLE_PAIRS]
    s2_b = [_canonicalize_diff(compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html")) for p in SUBTLE_PAIRS]
    s2_gh, s2_ghm = _encode_hunks(enc, s2_g)
    s2_bh, s2_bhm = _encode_hunks(enc, s2_b)
    s2_gt = np.stack([extract_zero_truncation_diff_topology(d) for d in s2_g]).astype(np.float32)
    s2_bt = np.stack([extract_zero_truncation_diff_topology(d) for d in s2_b]).astype(np.float32)
    s2_gl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s2_g], dtype=np.float32)
    s2_bl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s2_b], dtype=np.float32)

    m1_items = _load_m1_pairs_cached(enc)
    m1_by_pid: dict[str, dict[str, str]] = {}
    for ln in M1_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            m1_by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    s3_a = [_canonicalize_diff(m1_by_pid[x["pair_id"]]["A"]) for x in m1_items]
    s3_b = [_canonicalize_diff(m1_by_pid[x["pair_id"]]["B"]) for x in m1_items]
    s3_ah, s3_ahm = _encode_hunks(enc, s3_a)
    s3_bh, s3_bhm = _encode_hunks(enc, s3_b)
    s3_at = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    s3_bt = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    s3_al1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_a], dtype=np.float32)
    s3_bl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_b], dtype=np.float32)

    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Load cached original streams
    quad = dict(np.load(QUAD_NPZ, allow_pickle=False))
    q_png = torch.tensor(quad["png_patches"], dtype=torch.float32)
    h1_tr = np.where(~quad["h1_ood"])[0]
    h1_ood = np.where(quad["h1_ood"])[0]
    h2_tr = np.where(~quad["h2_ood"])[0]
    h2_ood = np.where(quad["h2_ood"])[0]

    q_rows = [json.loads(ln) for ln in QUAD_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h1_rows = [r for r in q_rows if r["horizon"] == 1]
    _validate_quad_cache(quad, h1_rows)
    h1_ood_rows = [h1_rows[i] for i in h1_ood]
    h1_idx_map = {(r["app"], r["mutation"]): i for i, r in enumerate(h1_rows)}
    ood_apps_q = sorted({r["app"] for r in h1_ood_rows})
    s5_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(_canonicalize_diff(r["diff"]))["l1_penalty"] for r in h1_ood_rows], dtype=np.float32)
    s6_apps = []
    for app in ood_apps_q:
        c_idxs = [h1_idx_map[(app, m)] for m in CAND_MUTS]
        c_rows = [h1_rows[i] for i in c_idxs]
        cands = [
            {
                "name": CAND_MUTS[k],
                "diff": _canonicalize_diff(c_rows[k]["diff"]),
                "act_code": torch.tensor(quad["h1_code"][c_idxs[k]].astype(np.float32)),
                "act_hunk_mask": torch.tensor(quad["h1_cmask"][c_idxs[k]].astype(bool)),
                "topo": torch.tensor(np.asarray(c_rows[k]["topo_24"], dtype=np.float32)),
            }
            for k in range(4)
        ]
        s6_apps.append({
            "app": app,
            "cands": cands,
            "dom0": torch.tensor(np.asarray(c_rows[0]["dom_0"], dtype=np.float32)),
            "t0": torch.tensor(quad["h1_t0"][c_idxs[0]].astype(np.float32)),
            "v0": torch.tensor(quad["png_patches"][quad["h1_p0"][c_idxs[0]]].astype(np.float32)),
        })

    eval_data = {
        "s1": {"fh": s1_fh, "fhm": s1_fhm, "ft": s1_ft, "fl1": s1_fl1, "rh": s1_rh, "rhm": s1_rhm, "rt": s1_rt, "rl1": s1_rl1, "multi": s1_multi, "long": s1_long},
        "s2": {"gh": s2_gh, "ghm": s2_ghm, "gt": s2_gt, "gl1": s2_gl1, "bh": s2_bh, "bhm": s2_bhm, "bt": s2_bt, "bl1": s2_bl1},
        "s3": {"ah": s3_ah, "ahm": s3_ahm, "at": s3_at, "al1": s3_al1, "bh": s3_bh, "bhm": s3_bhm, "bt": s3_bt, "bl1": s3_bl1},
        "s4": {"h": oss_ood_c, "hm": oss_ood_cm, "tp": oss_ood_tp, "dom20": oss_ood_d0, "y": oss_ood_y, "l1": oss_ood_l1},
        "s5": {
            "code": quad["h1_code"][h1_ood].astype(np.float32),
            "cmask": quad["h1_cmask"][h1_ood].astype(bool),
            "tp": quad["h1_topo"][h1_ood].astype(np.float32),
            "dom20": quad["h1_dom0"][h1_ood].astype(np.float32),
            "t0": quad["h1_t0"][h1_ood].astype(np.float32),
            "v0": quad["png_patches"][quad["h1_p0"][h1_ood]].astype(np.float32),
            "y": quad["h1_y"][h1_ood].astype(np.float32),
            "l1": s5_l1,
        },
        "s6": {"apps": s6_apps},
    }

    v26 = np.load(V26_NPZ, allow_pickle=False)
    v_patches = torch.tensor(v26["state_patches"], dtype=torch.float32)
    v_hunks = torch.tensor(v26["edge_hunks"], dtype=torch.float32)
    v_hmask = torch.tensor(v26["edge_hunk_mask"], dtype=torch.bool)
    v_topo = torch.tensor(v26["edge_topo"], dtype=torch.float32)
    v_es, v_et = v26["edge_s"], v26["edge_t"]
    v_y_np = v26["edge_broken"].astype(np.float32)
    v_ood = np.where(v26["edge_ood"])[0]

    omni_emb = np.load(OMNI_EMB_NPZ, allow_pickle=False)["embs"].astype(np.float32)
    omni_st = _load_or_build_omni_struct_features()
    c_emb = torch.tensor(omni_emb, dtype=torch.float32)
    c_topo = torch.tensor(omni_st["topo"].astype(np.float32))
    c_ood_mask = omni_st["is_ood"].astype(bool)
    c_tr = np.where(~c_ood_mask)[0]
    c_ood = np.where(c_ood_mask)[0]

    bge = np.load(BGE_NPZ, allow_pickle=False)
    n_bge = len(bge["y_step"])
    n_bge_tr = int(n_bge * 0.80)
    b_s0 = torch.tensor(bge["s_sem"].astype(np.float32))
    b_a_raw = torch.tensor(bge["a_sem"].astype(np.float32))
    b_a_pad = torch.cat([b_a_raw, torch.zeros((n_bge, 768 - b_a_raw.shape[1]), dtype=torch.float32)], dim=-1)
    b_topo_pad = torch.zeros((n_bge, 24), dtype=torch.float32)
    b_y_np = bge["y_step"].astype(np.float32)
    b_ood = np.arange(n_bge_tr, n_bge)

    # 4. Load baseline V3.0 & evaluate before updating weights
    model, _ = OmniWorldJEPAV3.load_checkpoint(BASE_V30_CKPT, map_location=device)
    model = model.to(device)
    eval_kwargs = dict(
        device=device, eval_data=eval_data, quad=quad, q_png=q_png, h1_tr=h1_tr, h1_ood=h1_ood, h2_ood=h2_ood,
        v_patches=v_patches, v_hunks=v_hunks, v_hmask=v_hmask, v_topo=v_topo, v_es=v_es, v_et=v_et, v_ood=v_ood, v_y_np=v_y_np,
        c_emb=c_emb, c_topo=c_topo, c_tr=c_tr, c_ood=c_ood, c_ood_mask=c_ood_mask, omni_st=omni_st,
        b_s0=b_s0, b_a_pad=b_a_pad, b_topo_pad=b_topo_pad, b_ood=b_ood, b_y_np=b_y_np,
    )
    # Snapshot original non-DOM target weights for bit-exact preservation check
    orig_tgt_non_dom: dict[str, torch.Tensor] = {}
    for name, param in model.target_enc.named_parameters():
        if not name.startswith(("dom_branch.", "to_shared.dom.")):
            orig_tgt_non_dom[f"target_enc.{name}"] = param.detach().cpu().clone()
    for name, param in model.target_value_head.named_parameters():
        orig_tgt_non_dom[f"target_value_head.{name}"] = param.detach().cpu().clone()

    print("[V3.0c] Evaluating baseline V3.0 ...", flush=True)
    v30_before, raw_before = _evaluate_model(model, return_raw_non_dom=True, **eval_kwargs)

    # 5. Freeze EVERYTHING except DOM-specific submodules (event_log_temps["dom"] calibrated post-hoc!)
    total_params = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    dom_modules = [
        model.online_enc.dom_branch,
        model.online_enc.to_shared["dom"],
        model.next_branch_heads["dom"],
        model.event_heads["dom"],
    ]
    for mod in dom_modules:
        for p in mod.parameters():
            p.requires_grad_(True)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[V3.0c] DOM-adapter trainable params: {trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.2f}%)", flush=True)

    # 6. Surgical DOM-adapter training (frozen modules kept in .eval()!)
    epochs = 16
    steps_per_epoch = 35
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3.0e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=2e-5)

    for ep in range(epochs):
        model.eval()
        for mod in dom_modules:
            mod.train()
        ep_l: dict[str, list[float]] = {k: [] for k in ("oss", "quad", "h2")}
        for st_i in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            iso_oss = (st_i % 10 < 7)  # 70% state-isolated code_0=None
            iso_q = (st_i % 2 == 0)
            iso_h2 = (st_i % 2 == 0)

            oi = rng.choice(len(oss_tr_rows), size=24, replace=True)
            o_c = torch.tensor(oss_tr_c[oi], dtype=torch.float32, device=device)
            o_cm = torch.tensor(oss_tr_cm[oi], dtype=torch.bool, device=device)
            o_d0 = torch.tensor(oss_tr_d0[oi], dtype=torch.float32, device=device)
            o_d1 = torch.tensor(oss_tr_d1[oi], dtype=torch.float32, device=device)
            o_tp = torch.tensor(oss_tr_tp[oi], dtype=torch.float32, device=device)
            o_y = torch.tensor(oss_tr_y[oi], dtype=torch.float32, device=device)
            o_rew = torch.tensor(oss_tr_rew[oi], dtype=torch.float32, device=device)
            st_oss = model.compute_loss(
                code_0=None if iso_oss else o_c,
                code_hunk_mask_0=None if iso_oss else o_cm,
                dom_0=o_d0,
                code_1=None if iso_oss else o_c,
                code_hunk_mask_1=None if iso_oss else o_cm,
                dom_1=o_d1,
                act_code=o_c,
                act_hunk_mask=o_cm,
                topo=o_tp,
                event_label=o_y,
                reward=o_rew,
                done=torch.ones_like(o_rew),
                event_modality="dom",
                apply_modality_dropout=not iso_oss,
            )

            qi = rng.choice(h1_tr, size=20, replace=True)
            q_c = torch.tensor(quad["h1_code"][qi], dtype=torch.float32, device=device)
            q_cm = torch.tensor(quad["h1_cmask"][qi], dtype=torch.bool, device=device)
            q_tp = torch.tensor(quad["h1_topo"][qi], dtype=torch.float32, device=device)
            q_d0 = torch.tensor(quad["h1_dom0"][qi], dtype=torch.float32, device=device)
            q_d1 = torch.tensor(quad["h1_dom1"][qi], dtype=torch.float32, device=device)
            q_v0 = q_png[quad["h1_p0"][qi]].to(device)
            q_v1 = q_png[quad["h1_p1"][qi]].to(device)
            q_t0 = torch.tensor(quad["h1_t0"][qi], dtype=torch.float32, device=device)
            q_t1 = torch.tensor(quad["h1_t1"][qi], dtype=torch.float32, device=device)
            q_y = torch.tensor(quad["h1_y"][qi], dtype=torch.float32, device=device)
            q_rew = torch.tensor(quad["h1_rew"][qi], dtype=torch.float32, device=device)
            st_q = model.compute_loss(
                code_0=None if iso_q else q_c,
                code_hunk_mask_0=None if iso_q else q_cm,
                term_0=q_t0, dom_0=q_d0, vis_patches_0=q_v0,
                code_1=None if iso_q else q_c,
                code_hunk_mask_1=None if iso_q else q_cm,
                term_1=q_t1, dom_1=q_d1, vis_patches_1=q_v1,
                act_code=q_c, act_hunk_mask=q_cm, topo=q_tp,
                event_label=q_y, reward=q_rew, done=torch.ones_like(q_rew),
                event_modality="dom", apply_modality_dropout=not iso_q,
            )

            h2i = rng.choice(h2_tr, size=10, replace=True)
            r_out = model.rollout(
                code_0=None if iso_h2 else torch.tensor(quad["h2_code0"][h2i], dtype=torch.float32, device=device),
                code_hunk_mask_0=None if iso_h2 else torch.tensor(quad["h2_cmask0"][h2i], dtype=torch.bool, device=device),
                term_0=torch.tensor(quad["h2_t0"][h2i], dtype=torch.float32, device=device),
                dom_0=torch.tensor(quad["h2_dom0"][h2i], dtype=torch.float32, device=device),
                vis_patches_0=q_png[quad["h2_p0"][h2i]].to(device),
                act_codes=[
                    torch.tensor(quad["h2_code0"][h2i], dtype=torch.float32, device=device),
                    torch.tensor(quad["h2_code1"][h2i], dtype=torch.float32, device=device),
                ],
                act_hunk_masks=[
                    torch.tensor(quad["h2_cmask0"][h2i], dtype=torch.bool, device=device),
                    torch.tensor(quad["h2_cmask1"][h2i], dtype=torch.bool, device=device),
                ],
                topos=[
                    torch.tensor(quad["h2_topo0"][h2i], dtype=torch.float32, device=device),
                    torch.tensor(quad["h2_topo1"][h2i], dtype=torch.float32, device=device),
                ],
                event_modality="dom",
            )
            with torch.no_grad():
                z2_tgt = model.target_enc(
                    code=torch.tensor(quad["h2_code1"][h2i], dtype=torch.float32, device=device),
                    code_hunk_mask=torch.tensor(quad["h2_cmask1"][h2i], dtype=torch.bool, device=device),
                    term=torch.tensor(quad["h2_t1"][h2i], dtype=torch.float32, device=device),
                    dom=torch.tensor(quad["h2_dom1"][h2i], dtype=torch.float32, device=device),
                    vis_patches=q_png[quad["h2_p1"][h2i]].to(device),
                    apply_modality_dropout=False,
                )["z_shared"]
            zh2_n = F.normalize(r_out["z_final"].float(), dim=-1)
            zt2_n = F.normalize(z2_tgt.float(), dim=-1)
            h2_state = F.smooth_l1_loss(zh2_n, zt2_n) + 0.5 * (1.0 - (zh2_n * zt2_n).sum(dim=-1).mean())
            h2_y = torch.tensor(quad["h2_y"][h2i], dtype=torch.float32, device=device)
            h2_ev = F.binary_cross_entropy_with_logits(r_out["steps"][-1]["calibrated_logit"].float(), h2_y)
            loss_h2 = 0.3 * h2_state + h2_ev

            total = 1.0 * st_oss["loss"] + 1.0 * st_q["loss"] + 0.4 * loss_h2
            if not torch.isfinite(total):
                raise RuntimeError(f"Non-finite loss at ep={ep+1} step={st_i+1}: {total.item()}")
            total.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.5)
            opt.step()
            sched.step()

            ep_l["oss"].append(float(st_oss["loss"].item()))
            ep_l["quad"].append(float(st_q["loss"].item()))
            ep_l["h2"].append(float(loss_h2.item()))

        tau = model.update_ema(0.5 + 0.5 * (ep + 1) / epochs, dom_only=True)
        if (ep + 1) in (1, 4, 8, 12, epochs):
            print(
                f"  ep {ep+1:02d}/{epochs} | oss={np.mean(ep_l['oss']):.3f} quad={np.mean(ep_l['quad']):.3f} "
                f"h2={np.mean(ep_l['h2']):.3f} tau={tau:.4f}",
                flush=True,
            )

    # 7. Calibrate ONLY "dom" temperature strictly on train logits
    model.eval()
    with torch.no_grad():
        q_tr_c = torch.tensor(quad["h1_code"][h1_tr], dtype=torch.float32, device=device)
        q_tr_cm = torch.tensor(quad["h1_cmask"][h1_tr], dtype=torch.bool, device=device)
        q_tr_d0 = torch.tensor(quad["h1_dom0"][h1_tr], dtype=torch.float32, device=device)
        q_tr_t0 = torch.tensor(quad["h1_t0"][h1_tr], dtype=torch.float32, device=device)
        q_tr_v0 = q_png[quad["h1_p0"][h1_tr]].to(device)
        q_tr_tp = torch.tensor(quad["h1_topo"][h1_tr], dtype=torch.float32, device=device)
        q_tr_y = torch.tensor(quad["h1_y"][h1_tr], dtype=torch.float32, device=device)

        q_tr_full = model.predict(
            code=q_tr_c, code_hunk_mask=q_tr_cm, term=q_tr_t0, dom=q_tr_d0, vis_patches=q_tr_v0,
            act_code=q_tr_c, act_hunk_mask=q_tr_cm, topo=q_tr_tp, event_modality="dom",
        )
        q_tr_iso = model.predict(
            code=None, term=q_tr_t0, dom=q_tr_d0, vis_patches=q_tr_v0,
            act_code=q_tr_c, act_hunk_mask=q_tr_cm, topo=q_tr_tp, event_modality="dom",
        )
        o_tr_iso = model.predict(
            code=None, dom=torch.tensor(oss_tr_d0, dtype=torch.float32, device=device),
            act_code=torch.tensor(oss_tr_c, dtype=torch.float32, device=device),
            act_hunk_mask=torch.tensor(oss_tr_cm, dtype=torch.bool, device=device),
            topo=torch.tensor(oss_tr_tp, dtype=torch.float32, device=device),
            event_modality="dom",
        )
        dom_cal_logits = torch.cat([q_tr_full["event_logit"], q_tr_iso["event_logit"], o_tr_iso["event_logit"]], dim=0).detach()
        dom_cal_labels = torch.cat([q_tr_y, q_tr_y, torch.tensor(oss_tr_y, dtype=torch.float32, device=device)], dim=0)

    cal_temps = _calibrate_temperatures_on_train(model, {"dom": (dom_cal_logits, dom_cal_labels)})
    all_temps = {
        k: round(float(model.get_temperature(k).item()), 4)
        for k in ("dom", "visual", "code", "terminal")
    }

    # 8. Post-training audit & bit-exact unrounded zero-forgetting verification
    print("[V3.0c] Evaluating V3.0c after DOM-adapter continual training ...", flush=True)
    v30c_after, raw_after = _evaluate_model(model, return_raw_non_dom=True, **eval_kwargs)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if device.type == "cuda" else 0.0

    max_abs_non_dom_pred_drift = max(
        float(np.max(np.abs(raw_after[k] - raw_before[k]))) for k in raw_before
    )
    target_non_dom_preserved = True
    for name, param in model.target_enc.named_parameters():
        key = f"target_enc.{name}"
        if key in orig_tgt_non_dom and not torch.equal(param.detach().cpu(), orig_tgt_non_dom[key]):
            target_non_dom_preserved = False
            break
    if target_non_dom_preserved:
        for name, param in model.target_value_head.named_parameters():
            key = f"target_value_head.{name}"
            if key in orig_tgt_non_dom and not torch.equal(param.detach().cpu(), orig_tgt_non_dom[key]):
                target_non_dom_preserved = False
                break

    zero_forget = bool(max_abs_non_dom_pred_drift <= 1e-6 and target_non_dom_preserved)

    gates = {
        "gate_s4_oss_dom": bool(v30c_after["s4_oss_dom_13"]["roc_auc"] >= 0.93),
        "gate_s1_no_forget": bool(v30c_after["s1_sealed_11"]["acc"] >= 0.89),
        "gate_zero_code_forgetting": bool(zero_forget),
        "gate_s5_quad": bool(v30c_after["s5_quad_h1"]["quad_all4_auc"] >= 0.98),
        "gate_s6_h2_plan": bool(
            v30c_after["s6_forward_h2"]["dom_safe_h2"] == "6/6"
            and v30c_after["s6_forward_h2"]["quad_all4_safe_h2"] == "6/6"
        ),
        "gate_vis_no_forget": bool(v30c_after["retention"]["visual_v26b_363_auc"] >= 0.99),
        "gate_reff_healthy": bool(v30c_after["retention"]["r_eff_raw"] >= 12.0),
        "gate_macro6_improved": bool(v30c_after["macro_6_plus_l1"] > v30_before["macro_6_plus_l1"]),
        "gate_beats_tri_expert_macro6": bool(v30c_after["macro_6_plus_l1"] > 0.9009),
    }

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(device),
        "seed": seed,
        "peak_vram_mib": peak_vram_mib,
        "browser_renders_used": 0,
        "paid_api_calls": 0,
        "base_checkpoint": str(BASE_V30_CKPT.relative_to(REPO_ROOT)),
        "out_checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_submodules_note": "Only dom_branch, to_shared['dom'], next_branch_heads['dom'], event_heads['dom'] trained; event_log_temps['dom'] calibrated post-hoc on train logits.",
        "training": {
            "epochs": epochs,
            "steps_per_epoch": steps_per_epoch,
            "lr": 3.0e-4,
            "oss_dom_train_rows": len(oss_tr_rows),
            "oss_dom_train_apps": len(tr_apps),
            "oss_dom_ood_rows": len(oss_ood_rows),
            "oss_dom_ood_apps": len(ood_apps_s4),
            "app_overlap": 0,
        },
        "calibrated_temperatures": all_temps,
        "dom_temp_fitted": cal_temps["dom"],
        "v30_before": v30_before,
        "v30c_after": v30c_after,
        "tri_expert_l1_reference": {"macro_4_plus_l1": 0.8662, "macro_6_plus_l1": 0.9009, "s4_oss_dom_auc": 0.9686},
        "gates": gates,
        "gates_passed": f"{sum(gates.values())}/{len(gates)}",
        "max_abs_non_dom_pred_drift": max_abs_non_dom_pred_drift,
        "target_non_dom_preserved": target_non_dom_preserved,
    }

    all_passed = all(gates.values())
    save_target = OUT_CKPT if all_passed else (REPO_ROOT / "data" / "code_jepa_v30c_failed_candidate.pt")
    report["promoted"] = bool(all_passed)
    report["saved_checkpoint"] = str(save_target.relative_to(REPO_ROOT))
    model.save_checkpoint(save_target, extra={"report": report, "parent": "code_jepa_v30_omni.pt"})
    _atomic_write_json(OUT_JSON, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
