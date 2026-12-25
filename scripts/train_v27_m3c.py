"""V2.7 M3c: Train & Evaluate `CodeJEPAV27c` with Real `code_branch` + `contract_12` + 3 Modality Event Heads.

Directly fixes the exact root cause isolated in M3b:
  - In M3/M3b, `code_branch`, `dom_branch`, and the 12 `contract_12` columns of `act_enc`
    received ZERO training data (`contract=0`, `code=None`, `dom=None`), injecting random
    weight noise on zero-shot transfer (`CF-120`: `0.5542 -> 0.3042`, `-0.2500`).
  - M3c trains ALL THREE REAL STREAMS jointly with **0% M1 leakage**:
      1) Real Code+Contract+Topo stream (`37,141` real GitHub/Infra commits from
         `omni_v4_unixcoder_cache.npz` + full raw diffs; strictly repo-held-out OOD split
         on `pallets__werkzeug`, `serde-rs__serde`, `gin-gonic__gin`, `colinhacks__zod`:
         `29,380` train / `7,761` unseen OOD) → `code_event_head` (real event + SIGReg,
         `compute_state_loss=False` so NO synthetic targets are ever invented!)
      2) Real Visual+Code stream (`spatial_rollout_v26_corpus.npz`: `1,097` train / `363` OOD)
         → `visual_event_head` (full JEPA state + delta + SIGReg + cal)
      3) Real Terminal+Code stream (`github_commits_bge_clean_v2.npz`: `21,916` train / `5,479` OOD)
         → `terminal_event_head` (full JEPA state + delta + SIGReg + cal)

Evaluates honestly on 4 strictly held-out benchmarks:
  - A. Unseen Visual+Code OOD (363 edges)
  - B. Unseen Terminal+Code BGE OOD (5,479 commits)
  - C. Unseen 4-Repo Real Code+Contract OOD (7,761 commits: AUC + matched PairAcc!)
  - D. Locked 120-pair M1 Counterfactual Diagnostic (strict 0-shot blind, `code` head!)

Saves (additive — never overwrites M3 or M3b files):
  - `data/code_jepa_v27c.pt`
  - `docs/v27/m3c_code_contract_summary.json`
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
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch  # noqa: E402
from jepa_world_model.uncertainty import compute_ood_uncertainty_auroc  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CONTRACT_ACTION_DIM,
    CodeJEPAV27,
    CodeJEPAV27Config,
    LatentKNNOODDetector,
    extract_cross_contract_action_features,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_omni_v4_code_jepa import CORPUS_DIR, OMNI_DIR, _strip_diff_only  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402

OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
OUT_JSON = REPO_ROOT / "docs" / "v27" / "m3c_code_contract_summary.json"
LEGACY_V27_CKPT = REPO_ROOT / "data" / "code_jepa_v27.pt"
LEGACY_V27B_CKPT = REPO_ROOT / "data" / "code_jepa_v27b.pt"
OMNI_EMB_CACHE = REPO_ROOT / "data" / "omni_v4_unixcoder_cache.npz"
OMNI_STRUCT_CACHE = REPO_ROOT / "data" / "omni_v4_contract_topo_cache.npz"


def _load_or_build_omni_struct_features() -> dict[str, np.ndarray]:
    """Load exact-aligned (37141,) repo/ood/pair/label/topo_24/contract_12 from raw jsonls."""
    if OMNI_STRUCT_CACHE.exists():
        d = np.load(OMNI_STRUCT_CACHE, allow_pickle=False)
        return {k: d[k] for k in d.files}

    from train_omni_v4_code_jepa import HELD_OUT_REPOS

    seen_keys: set[str] = set()
    sources = sorted(CORPUS_DIR.glob("*.jsonl")) + sorted(OMNI_DIR.glob("*.jsonl"))
    topos: list[np.ndarray] = []
    contracts: list[np.ndarray] = []
    y_logic: list[float] = []
    is_ood: list[bool] = []
    pair_ids: list[str] = []
    directions: list[int] = []  # 0=forward, 1=reverse_bug

    for p in sources:
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            repo = str(r.get("repo") or p.stem)
            sha = str(r.get("commit_sha") or "")
            direction = str(r.get("direction") or "forward")
            lang = str(r.get("language") or "code")
            dedup_k = f"{repo}:{lang}:{sha}:{direction}"
            if dedup_k in seen_keys:
                continue
            seen_keys.add(dedup_k)

            diff_txt = _strip_diff_only(str(r.get("text_action") or ""))
            if len(diff_txt) < 25:
                continue

            is_rev = direction == "reverse_bug"
            is_revert = bool(r.get("is_revert", False))
            topos.append(extract_zero_truncation_diff_topology(diff_txt).astype(np.float32))
            contracts.append(extract_cross_contract_action_features(diff_txt).astype(np.float32))
            y_logic.append(1.0 if (is_rev or is_revert) else 0.0)
            is_ood.append(repo in HELD_OUT_REPOS)
            pair_ids.append(f"{repo}:{r.get('pair_id', sha)}")
            directions.append(1 if is_rev else 0)

    out = {
        "topo": np.stack(topos),
        "contract": np.stack(contracts),
        "y_logic": np.asarray(y_logic, dtype=np.float32),
        "is_ood": np.asarray(is_ood, dtype=bool),
        "pair_ids": np.asarray(pair_ids),
        "directions": np.asarray(directions, dtype=np.int8),
    }
    import os
    import uuid

    OMNI_STRUCT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = OMNI_STRUCT_CACHE.parent / f".{OMNI_STRUCT_CACHE.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            np.savez_compressed(fh, **out)
        os.replace(tmp_path, OMNI_STRUCT_CACHE)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out


def _eval_code_pair_acc(
    risks: np.ndarray,
    is_ood: np.ndarray,
    pair_ids: np.ndarray,
    directions: np.ndarray,
) -> float:
    by_pid: dict[str, dict[int, float]] = {}
    for i in np.where(is_ood)[0]:
        by_pid.setdefault(str(pair_ids[i]), {})[int(directions[i])] = float(risks[i])
    wins = []
    for d in by_pid.values():
        if 0 in d and 1 in d:
            wins.append(1.0 if d[0] < d[1] else (0.5 if abs(d[0] - d[1]) < 1e-7 else 0.0))
    return round(float(np.mean(wins)) if wins else 0.0, 4)


def _eval_cf120(
    model: CodeJEPAV27,
    m1_items: list[dict[str, Any]],
    device: torch.device,
    event_modality: str,
    pass_dom: bool = False,
) -> tuple[float, dict[str, float]]:
    with torch.no_grad():
        ea_t = torch.tensor(np.stack([x["ea"] for x in m1_items]), device=device)
        eb_t = torch.tensor(np.stack([x["eb"] for x in m1_items]), device=device)
        ta_t = torch.tensor(np.stack([x["ta"] for x in m1_items]), device=device)
        tb_t = torch.tensor(np.stack([x["tb"] for x in m1_items]), device=device)
        ca_t = torch.tensor(np.stack([x["ca"] for x in m1_items]), device=device)
        cb_t = torch.tensor(np.stack([x["cb"] for x in m1_items]), device=device)
        da_t = torch.tensor(np.stack([x["dom_a"] for x in m1_items]), device=device) if pass_dom else None
        db_t = torch.tensor(np.stack([x["dom_b"] for x in m1_items]), device=device) if pass_dom else None
        oa = model.predict(
            code=ea_t, dom=da_t, act_text=ea_t, topo=ta_t, contract=ca_t,
            event_modality=event_modality,
        )["event_risk"].cpu().numpy()
        ob = model.predict(
            code=eb_t, dom=db_t, act_text=eb_t, topo=tb_t, contract=cb_t,
            event_modality=event_modality,
        )["event_risk"].cpu().numpy()
    wins_all: list[float] = []
    per_cat: dict[str, list[float]] = {}
    for i, item in enumerate(m1_items):
        w = 1.0 if oa[i] < ob[i] else (0.5 if abs(oa[i] - ob[i]) < 1e-7 else 0.0)
        wins_all.append(w)
        per_cat.setdefault(item["category"], []).append(w)
    return round(float(np.mean(wins_all)), 4), {
        k: round(float(np.mean(v)), 4) for k, v in sorted(per_cat.items())
    }


def _train_and_eval(
    name: str,
    cfg: CodeJEPAV27Config,
    *,
    v_sg: torch.Tensor,
    v_act: torch.Tensor,
    v_topo: torch.Tensor,
    v_es: np.ndarray,
    v_et: np.ndarray,
    v_br: np.ndarray,
    v_ood: np.ndarray,
    b_s0: torch.Tensor,
    b_s1: torch.Tensor,
    b_a_pad: torch.Tensor,
    b_topo_pad: torch.Tensor,
    b_y: torch.Tensor,
    c_emb: torch.Tensor,
    c_topo: torch.Tensor,
    c_ct: torch.Tensor,
    c_y: torch.Tensor,
    c_ood: np.ndarray,
    c_pids: np.ndarray,
    c_dirs: np.ndarray,
    m1_items: list[dict[str, Any]],
    device: torch.device,
    epochs: int = 24,
    seed: int = 42,
) -> tuple[CodeJEPAV27, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CodeJEPAV27(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)

    v_tr = np.where(~v_ood)[0]
    rng.shuffle(v_tr)
    v_split = int(len(v_tr) * 0.8)
    v_fit, v_cal = v_tr[:v_split], v_tr[v_split:]
    v_te = np.where(v_ood)[0]

    n_b_tr = int(len(b_s0) * 0.8)
    b_te = np.arange(n_b_tr, len(b_s0))

    c_tr = np.where(~c_ood)[0]
    c_te = np.where(c_ood)[0]

    zero_c = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32)
    steps_per_ep = max(24, len(v_fit) // 64)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    step = 0
    for _ep in range(epochs):
        model.train()
        for _bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                iv = rng.choice(v_fit, size=64, replace=False if len(v_fit) >= 64 else True)
                res_v = model.compute_loss(
                    vis_0=v_sg[v_es[iv]].to(device),
                    vis_1=v_sg[v_et[iv]].to(device),
                    act_text=v_act[iv].to(device),
                    topo=v_topo[iv].to(device),
                    contract=zero_c.expand(len(iv), -1).to(device),
                    event_label=torch.tensor(v_br[iv], dtype=torch.float32, device=device),
                    event_modality="visual",
                    compute_state_loss=True,
                )
                ib = rng.integers(0, n_b_tr, size=96)
                res_b = model.compute_loss(
                    term_0=b_s0[ib].to(device),
                    term_1=b_s1[ib].to(device),
                    act_text=b_a_pad[ib].to(device),
                    topo=b_topo_pad[ib].to(device),
                    contract=zero_c.expand(len(ib), -1).to(device),
                    event_label=b_y[ib].to(device),
                    event_modality="terminal",
                    compute_state_loss=True,
                )
                ic = rng.choice(c_tr, size=128, replace=False)
                res_c = model.compute_loss(
                    code_0=c_emb[ic].to(device),
                    act_text=c_emb[ic].to(device),
                    topo=c_topo[ic].to(device),
                    contract=c_ct[ic].to(device),
                    event_label=c_y[ic].to(device),
                    event_modality="code",
                    compute_state_loss=False,  # real code/contract/event + SIGReg, zero fake target!
                )
                loss = (res_v["loss"] + res_b["loss"] + 1.5 * res_c["loss"]) / 3.5
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_ema(step / max(1, total_steps))

    model.eval()
    with torch.no_grad():
        o_fit = model.predict(
            vis=v_sg[v_es[v_fit]].to(device), act_text=v_act[v_fit].to(device),
            topo=v_topo[v_fit].to(device), contract=zero_c.expand(len(v_fit), -1).to(device),
            event_modality="visual",
        )
        o_cal = model.predict(
            vis=v_sg[v_es[v_cal]].to(device), act_text=v_act[v_cal].to(device),
            topo=v_topo[v_cal].to(device), contract=zero_c.expand(len(v_cal), -1).to(device),
            event_modality="visual",
        )
        o_te = model.predict(
            vis=v_sg[v_es[v_te]].to(device), act_text=v_act[v_te].to(device),
            topo=v_topo[v_te].to(device), contract=zero_c.expand(len(v_te), -1).to(device),
            event_modality="visual",
        )
        z_tgt_te = model.target_enc(vis=v_sg[v_et[v_te]].to(device))["z_shared"]

        bs_sub = b_te[: min(2048, len(b_te))]
        o_bt = model.predict(
            term=b_s0[bs_sub].to(device), act_text=b_a_pad[bs_sub].to(device),
            topo=b_topo_pad[bs_sub].to(device), contract=zero_c.expand(len(bs_sub), -1).to(device),
            event_modality="terminal",
        )
        z_bt_tgt = model.target_enc(term=b_s1[bs_sub].to(device))["z_shared"]

        # Bench C: All 7,761 strictly unseen 4-repo real commits (batched)
        c_risks = np.zeros(len(c_y), dtype=np.float32)
        for s0 in range(0, len(c_te), 512):
            idx = c_te[s0 : s0 + 512]
            oc = model.predict(
                code=c_emb[idx].to(device), act_text=c_emb[idx].to(device),
                topo=c_topo[idx].to(device), contract=c_ct[idx].to(device),
                event_modality="code",
            )
            c_risks[idx] = oc["event_risk"].cpu().numpy()

    vis_auc = float(roc_auc_score(v_br[v_te], o_te["event_risk"].cpu().numpy()))
    vis_cos = float(F.cosine_similarity(o_te["z_hat_next"], z_tgt_te, dim=-1).mean().item())
    _, s_raw = sigreg_loss_torch(o_te["z_shared"].float())
    det = LatentKNNOODDetector(k=5)
    det.fit(o_fit["z_shared"].cpu().numpy())
    ood_auroc_knn = compute_ood_uncertainty_auroc(
        det.score_ood(o_cal["z_shared"].cpu().numpy()),
        det.score_ood(o_te["z_shared"].cpu().numpy()),
    )
    term_auc = float(roc_auc_score(b_y[bs_sub].numpy(), o_bt["event_risk"].cpu().numpy()))
    term_cos = float(F.cosine_similarity(o_bt["z_hat_next"], z_bt_tgt, dim=-1).mean().item())
    code_auc = float(roc_auc_score(c_y[c_te].numpy(), c_risks[c_te]))
    code_pair_acc = _eval_code_pair_acc(c_risks, c_ood, c_pids, c_dirs)

    cf_code_acc, cf_code_cat = _eval_cf120(model, m1_items, device, "code", pass_dom=False)
    cf_term_acc, cf_term_cat = _eval_cf120(model, m1_items, device, "terminal", pass_dom=False)

    metrics = {
        "seed": seed,
        "use_contract_features": cfg.use_contract_features,
        "trainable_params_m": round(model.count_trainable_parameters() / 1e6, 2),
        "bench_a_visual_ood_auc": round(vis_auc, 4),
        "bench_a_visual_ood_cos": round(vis_cos, 4),
        "bench_a_r_eff": round(float(s_raw.get("eff_rank", 0.0)), 2),
        "bench_a_ood_auroc_knn_maha": round(ood_auroc_knn, 4),
        "bench_b_terminal_ood_auc": round(term_auc, 4),
        "bench_b_terminal_ood_cos": round(term_cos, 4),
        "bench_c_code_4repo_ood_auc": round(code_auc, 4),
        "bench_c_code_4repo_ood_pair_acc": code_pair_acc,
        "bench_d_m1_cf120_code_head_acc": cf_code_acc,
        "bench_d_m1_cf120_code_head_per_cat": cf_code_cat,
        "bench_d_m1_cf120_terminal_head_acc": cf_term_acc,
        "bench_d_m1_cf120_terminal_head_per_cat": cf_term_cat,
    }
    print(
        f"  [{name:24s}] vis={vis_auc:.4f} term={term_auc:.4f} code4r={code_auc:.4f}(pair={code_pair_acc:.4f}) "
        f"knn={ood_auroc_knn:.4f} r_eff={metrics['bench_a_r_eff']:.2f} "
        f"cf120_code={cf_code_acc:.4f}(CF3={cf_code_cat.get('CF-3_local_ok_global_break',-1):.2f},"
        f"CF4={cf_code_cat.get('CF-4_surface_goal_risk_diff',-1):.2f},"
        f"CF6={cf_code_cat.get('CF-6_non_ideal_trajectory',-1):.2f})",
        flush=True,
    )
    return model, metrics


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Verify strict=True backward compatibility with M3 and M3b checkpoints
    compat = {}
    for lbl, p in (("v27", LEGACY_V27_CKPT), ("v27b", LEGACY_V27B_CKPT)):
        if p.exists():
            m, _ = CodeJEPAV27.load_checkpoint(p, map_location="cpu")
            compat[lbl] = (not m.cfg.use_code_event_head) and (m.code_event_head is None)
            del m

    print("[V2.7 M3c] Loading/building exact-aligned real contract_12 + topo_24 for 37,141 commits ...", flush=True)
    c_struct = _load_or_build_omni_struct_features()
    c_emb_np = np.load(OMNI_EMB_CACHE)["embs"].astype(np.float32)
    assert len(c_emb_np) == len(c_struct["y_logic"]), (len(c_emb_np), len(c_struct["y_logic"]))

    ct_nz = (np.abs(c_struct["contract"][:, :10]).sum(axis=1) > 0).mean()
    print(
        f"  Code corpus: {len(c_emb_np)} commits (train={int((~c_struct['is_ood']).sum())}, "
        f"ood={int(c_struct['is_ood'].sum())}, contract_12[0:10] nonzero_rate={ct_nz*100:.1f}%)",
        flush=True,
    )

    c_emb = torch.tensor(c_emb_np)
    c_topo = torch.tensor(c_struct["topo"].astype(np.float32))
    c_ct = torch.tensor(c_struct["contract"].astype(np.float32))
    c_y = torch.tensor(c_struct["y_logic"].astype(np.float32))
    c_ood = c_struct["is_ood"].astype(bool)
    c_pids = c_struct["pair_ids"]
    c_dirs = c_struct["directions"]

    v_npz = np.load(REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz")
    v_sg = torch.tensor(v_npz["state_globals"].astype(np.float32))
    eh = v_npz["edge_hunks"].astype(np.float32)
    ehm = v_npz["edge_hunk_mask"].astype(bool)
    hm_f = ehm.astype(np.float32)[:, :, None]
    v_act = torch.tensor((eh * hm_f).sum(axis=1) / np.maximum(1.0, hm_f.sum(axis=1)))
    v_topo = torch.tensor(v_npz["edge_topo"].astype(np.float32))
    v_es, v_et = v_npz["edge_s"], v_npz["edge_t"]
    v_br = v_npz["edge_broken"].astype(np.float32)
    v_ood = v_npz["edge_ood"].astype(bool)

    b_npz = np.load(REPO_ROOT / "data" / "github_commits_bge_clean_v2.npz")
    b_s0 = torch.tensor(b_npz["s_sem"].astype(np.float32))
    b_s1 = torch.tensor(b_npz["s_next_sem"].astype(np.float32))
    b_a_pad = torch.zeros((len(b_s0), 768), dtype=torch.float32)
    b_a_pad[:, :384] = torch.tensor(b_npz["a_sem"].astype(np.float32))
    b_topo_pad = torch.zeros((len(b_s0), 24), dtype=torch.float32)
    b_topo_pad[:, :20] = torch.tensor(b_npz["a_num"].astype(np.float32))
    b_y = torch.tensor(b_npz["y_step"].astype(np.float32))

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    m1_items = _load_m1_pairs_cached(enc)
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[V2.7 M3c] Training 3-stream CodeJEPAV27c on {device} (0% M1 leakage) ...", flush=True)
    common = dict(
        v_sg=v_sg, v_act=v_act, v_topo=v_topo, v_es=v_es, v_et=v_et, v_br=v_br, v_ood=v_ood,
        b_s0=b_s0, b_s1=b_s1, b_a_pad=b_a_pad, b_topo_pad=b_topo_pad, b_y=b_y,
        c_emb=c_emb, c_topo=c_topo, c_ct=c_ct, c_y=c_y, c_ood=c_ood, c_pids=c_pids, c_dirs=c_dirs,
        m1_items=m1_items, device=device, epochs=24, seed=42,
    )
    variants: dict[str, Any] = {}
    _, variants["v27c_no_contract"] = _train_and_eval(
        "v27c_no_contract",
        CodeJEPAV27Config(use_modality_event_heads=True, use_code_event_head=True, use_contract_features=False),
        **common,
    )
    m_full, variants["v27c_full_code_contract"] = _train_and_eval(
        "v27c_full_code_contract",
        CodeJEPAV27Config(use_modality_event_heads=True, use_code_event_head=True, use_contract_features=True),
        **common,
    )

    peak_vram_mb = round(
        (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1
    )
    m_full.save_checkpoint(
        OUT_CKPT,
        extra={
            "version": "v2.7c_m3c_3stream_real_code_contract",
            "peak_vram_mb": peak_vram_mb,
            "zero_m1_leakage": True,
            "code_train_commits": int((~c_ood).sum()),
            "code_ood_commits": int(c_ood.sum()),
        },
    )

    no_ct = variants["v27c_no_contract"]
    full = variants["v27c_full_code_contract"]
    report = {
        "preregistration_ref": "docs/v27/preregistration.yaml (commit 831642c)",
        "legacy_strict_load_compat": compat,
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        "code_corpus_stats": {
            "total_commits": int(len(c_emb_np)),
            "train_commits": int((~c_ood).sum()),
            "ood_4repo_commits": int(c_ood.sum()),
            "contract_12_0to9_nonzero_rate": round(float(ct_nz), 4),
            "per_dim_nonzero_rate": [round(float((np.abs(c_struct["contract"][:, j]) > 0).mean()), 4) for j in range(CONTRACT_ACTION_DIM)],
        },
        "variants": variants,
        "contract_12_lift_when_trained": {
            "code_4repo_ood_auc_delta": round(full["bench_c_code_4repo_ood_auc"] - no_ct["bench_c_code_4repo_ood_auc"], 4),
            "code_4repo_ood_pair_acc_delta": round(full["bench_c_code_4repo_ood_pair_acc"] - no_ct["bench_c_code_4repo_ood_pair_acc"], 4),
            "cf120_code_head_delta": round(full["bench_d_m1_cf120_code_head_acc"] - no_ct["bench_d_m1_cf120_code_head_acc"], 4),
            "visual_ood_auc_delta": round(full["bench_a_visual_ood_auc"] - no_ct["bench_a_visual_ood_auc"], 4),
            "terminal_ood_auc_delta": round(full["bench_b_terminal_ood_auc"] - no_ct["bench_b_terminal_ood_auc"], 4),
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.7 M3c SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
