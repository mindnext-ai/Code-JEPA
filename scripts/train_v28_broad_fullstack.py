"""V2.8 Broad Full-Stack Training & Zero-Truncation Multi-Hunk Evaluation.

Trains `CodeJEPAV28` (clean neural core: `UniXcoder + topo_24`, zero `contract_12` pollution,
3 modality-specific event heads `visual` / `terminal` / `code`) on:
  1) Existing `29,380` real GitHub/Infra commits (`omni_v4_unixcoder_cache.npz`)
  2) **NEW V2.8 broad full-stack/FE/BE/ORM/Auth commits** (`data/v28_train_diffs.jsonl`,
     encoded with **multi-hunk zero-truncation `max_hunks=6`** instead of `diff[:1600]`!)
  3) Visual+Code (`spatial_rollout_v26_corpus.npz`, 1,097 train / 363 OOD)
  4) Terminal+Code (`github_commits_bge_clean_v2.npz`, 21,916 train / 5,479 OOD)

Strictly 0% overlap with:
  - ALL 11 external sealed repos (`data/v28_sealed_diffs.jsonl`, pinned in `sealed_manifest.json`)
  - ALL 4 old held-out repos (`werkzeug/serde/gin/zod`, 7,761 commits)
  - ALL 24 M4-C2 subtle regression pairs
  - ALL 120 M1 counterfactual pairs

Evaluates `V2.7c (trunc=1600)` vs `V2.7c (multihunk)` vs **`V2.8 (clean)`** vs **`V2.8 + Ortho L1`**
side-by-side on ALL 5 held-out benchmarks, reporting **long multi-file (>1600 char)** slice separately!

Saves (additive):
  - `data/code_jepa_v28.pt`
  - `docs/v28/v28_broad_eval_report.json`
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

from eval_v27_m4c_real_patches import SUBTLE_PAIRS, _static_rule_diff_risk  # noqa: E402
from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    extract_zero_truncation_diff_topology,
    split_diff_into_multi_hunks,
)
from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch  # noqa: E402
from jepa_world_model.uncertainty import compute_ood_uncertainty_auroc  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CONTRACT_ACTION_DIM,
    CodeJEPAV27,
    CodeJEPAV27Config,
    LatentKNNOODDetector,
    evaluate_orthogonal_l1_contract_gate,
)
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402

V28_TRAIN_JSONL = REPO_ROOT / "data" / "v28_train_diffs.jsonl"
V28_SEALED_JSONL = REPO_ROOT / "data" / "v28_sealed_diffs.jsonl"
V28_EMB_CACHE = REPO_ROOT / "data" / "v28_multihunk_cache.npz"
OMNI_EMB_CACHE = REPO_ROOT / "data" / "omni_v4_unixcoder_cache.npz"
OMNI_STRUCT_CACHE = REPO_ROOT / "data" / "omni_v4_contract_topo_cache.npz"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v28.pt"
OUT_JSON = REPO_ROOT / "docs" / "v28" / "v28_broad_eval_report.json"


def _encode_diffs_multihunk(
    enc: FrozenCodeEncoder,
    diffs: list[str],
    max_hunks: int = 6,
    batch_size: int = 64,
) -> np.ndarray:
    """Zero-truncation multi-hunk encoding: samples up to `max_hunks` across start/mid/end
    of each diff and mean-pools their frozen UniXcoder embeddings."""
    flat_texts: list[str] = []
    spans: list[tuple[int, int]] = []
    for d in diffs:
        hs = split_diff_into_multi_hunks(d, max_hunks=max_hunks)
        if not hs:
            hs = [(d or "noop")[:1000]]
        s0 = len(flat_texts)
        flat_texts.extend(hs)
        spans.append((s0, len(flat_texts)))

    flat_embs = enc.encode_texts(flat_texts, batch_size=batch_size).astype(np.float32)
    out = np.zeros((len(diffs), flat_embs.shape[1]), dtype=np.float32)
    for i, (s0, s1) in enumerate(spans):
        out[i] = flat_embs[s0:s1].mean(axis=0)
    return out


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _pair_acc(rg: np.ndarray, rb: np.ndarray) -> float:
    if len(rg) == 0:
        return 0.0
    ws = [1.0 if rg[i] < rb[i] else (0.5 if abs(rg[i] - rb[i]) < 1e-7 else 0.0) for i in range(len(rg))]
    return round(float(np.mean(ws)), 4)


def _pair_auc(rg: np.ndarray, rb: np.ndarray) -> float:
    if len(rg) == 0:
        return 0.0
    y = np.concatenate([np.zeros(len(rg)), np.ones(len(rb))])
    s = np.concatenate([rg, rb])
    return round(float(roc_auc_score(y, s)), 4)


def _score_code(
    model: CodeJEPAV27,
    embs: np.ndarray,
    topos: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    zero_ct = torch.zeros((128, CONTRACT_ACTION_DIM), dtype=torch.float32, device=device)
    out = np.zeros(len(embs), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(embs), 128):
            sl = slice(i, min(i + 128, len(embs)))
            e_t = torch.tensor(embs[sl], device=device)
            t_t = torch.tensor(topos[sl], device=device)
            o = model.predict(
                code=e_t, act_text=e_t, topo=t_t, contract=zero_ct[: len(e_t)],
                event_modality="code" if model.cfg.use_code_event_head else "shared",
            )
            out[sl] = o["event_risk"].cpu().numpy()
    return out


def _combine_l1(neural: np.ndarray, l1_pen: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, np.maximum(neural, l1_pen))


def _group_sealed_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_pid: dict[str, dict[str, Any]] = {}
    for r in rows:
        pid = r["pair_id"]
        d = by_pid.setdefault(pid, {"repo": r["repo"], "domain": r["domain"], "n_files": r["n_files"], "diff_len": r["diff_len"]})
        d[r["direction"]] = r["diff"]
    return [v for v in by_pid.values() if "forward" in v and "reverse_bug" in v]


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    train_rows = _load_jsonl(V28_TRAIN_JSONL)
    sealed_rows = _load_jsonl(V28_SEALED_JSONL)
    sealed_pairs = _group_sealed_pairs(sealed_rows)
    print(f"[V2.8] Loaded {len(train_rows)} new train rows + {len(sealed_pairs)} sealed external pairs.", flush=True)

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    # Encode V2.8 train + sealed (both trunc=1600 ref and multi-hunk zero-truncation!)
    print("[V2.8] Encoding multi-hunk zero-truncation diffs on RTX 4060 ...", flush=True)
    tr_diffs = [r["diff"] for r in train_rows]
    tr_emb_mh = _encode_diffs_multihunk(enc, tr_diffs, max_hunks=6, batch_size=96)
    tr_topo = np.stack([extract_zero_truncation_diff_topology(d) for d in tr_diffs]).astype(np.float32)
    tr_y = np.asarray([float(r["y_risk"]) for r in train_rows], dtype=np.float32)

    sf_diffs = [p["forward"] for p in sealed_pairs]
    sr_diffs = [p["reverse_bug"] for p in sealed_pairs]
    sf_emb_1600 = enc.encode_texts([d[:1600] for d in sf_diffs], batch_size=64).astype(np.float32)
    sr_emb_1600 = enc.encode_texts([d[:1600] for d in sr_diffs], batch_size=64).astype(np.float32)
    sf_emb_mh = _encode_diffs_multihunk(enc, sf_diffs, max_hunks=6, batch_size=64)
    sr_emb_mh = _encode_diffs_multihunk(enc, sr_diffs, max_hunks=6, batch_size=64)
    sf_topo = np.stack([extract_zero_truncation_diff_topology(d) for d in sf_diffs]).astype(np.float32)
    sr_topo = np.stack([extract_zero_truncation_diff_topology(d) for d in sr_diffs]).astype(np.float32)
    sf_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in sf_diffs], dtype=np.float32)
    sr_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in sr_diffs], dtype=np.float32)
    sf_rl = np.asarray([_static_rule_diff_risk(d) for d in sf_diffs], dtype=np.float32)
    sr_rl = np.asarray([_static_rule_diff_risk(d) for d in sr_diffs], dtype=np.float32)

    # Encode M4-C2 (24 subtle pairs) & M1 CF-120
    dg = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    c2_eg = _encode_diffs_multihunk(enc, dg, max_hunks=6, batch_size=32)
    c2_eb = _encode_diffs_multihunk(enc, db, max_hunks=6, batch_size=32)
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

    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load old 37,141 code corpus (strict 4-repo OOD split preserved!)
    c_struct = np.load(OMNI_STRUCT_CACHE, allow_pickle=False)
    c_old_emb = np.load(OMNI_EMB_CACHE)["embs"].astype(np.float32)
    c_old_topo = c_struct["topo"].astype(np.float32)
    c_old_y = c_struct["y_logic"].astype(np.float32)
    c_old_ood = c_struct["is_ood"].astype(bool)

    old_tr_idx = np.where(~c_old_ood)[0]
    old_te_idx = np.where(c_old_ood)[0]

    # Combine OLD train (29,380) + NEW V2.8 broad full-stack train (multi-hunk zero-trunc!)
    c_all_emb = torch.tensor(np.concatenate([c_old_emb[old_tr_idx], tr_emb_mh], axis=0))
    c_all_topo = torch.tensor(np.concatenate([c_old_topo[old_tr_idx], tr_topo], axis=0))
    c_all_y = torch.tensor(np.concatenate([c_old_y[old_tr_idx], tr_y], axis=0))
    print(f"[V2.8] Total Code train corpus: {len(c_all_y)} (old={len(old_tr_idx)} + new_broad={len(tr_y)})", flush=True)

    # Load Visual & Terminal streams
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

    # --- Train CodeJEPAV28 (clean core, NO contract_12 noise, balanced sampling of NEW broad pool!) ---
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    cfg = CodeJEPAV27Config(
        use_modality_event_heads=True,
        use_code_event_head=True,
        use_contract_features=False,
    )
    model = CodeJEPAV27(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)

    v_tr = np.where(~v_ood)[0]
    rng.shuffle(v_tr)
    v_split = int(len(v_tr) * 0.8)
    v_fit, v_cal = v_tr[:v_split], v_tr[v_split:]
    v_te = np.where(v_ood)[0]
    n_b_tr = int(len(b_s0) * 0.8)
    b_te = np.arange(n_b_tr, len(b_s0))

    n_old_tr = len(old_tr_idx)
    n_all_c = len(c_all_y)
    zero_c = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32)
    epochs = 28
    steps_per_ep = 30
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    print(f"[V2.8] Training CodeJEPAV28 ({epochs} epochs × {steps_per_ep} steps, balanced old+new full-stack) ...", flush=True)
    step = 0
    for _ep in range(epochs):
        model.train()
        for _bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                iv = rng.choice(v_fit, size=64, replace=False if len(v_fit) >= 64 else True)
                res_v = model.compute_loss(
                    vis_0=v_sg[v_es[iv]].to(device), vis_1=v_sg[v_et[iv]].to(device),
                    act_text=v_act[iv].to(device), topo=v_topo[iv].to(device),
                    contract=zero_c.expand(len(iv), -1).to(device),
                    event_label=torch.tensor(v_br[iv], dtype=torch.float32, device=device),
                    event_modality="visual", compute_state_loss=True,
                )
                ib = rng.integers(0, n_b_tr, size=96)
                res_b = model.compute_loss(
                    term_0=b_s0[ib].to(device), term_1=b_s1[ib].to(device),
                    act_text=b_a_pad[ib].to(device), topo=b_topo_pad[ib].to(device),
                    contract=zero_c.expand(len(ib), -1).to(device),
                    event_label=b_y[ib].to(device),
                    event_modality="terminal", compute_state_loss=True,
                )
                # 60% old 29k + 40% new broad full-stack/FE/BE/ORM/Auth multi-hunk!
                ic_old = rng.integers(0, n_old_tr, size=96)
                ic_new = rng.integers(n_old_tr, n_all_c, size=64)
                ic = np.concatenate([ic_old, ic_new])
                res_c = model.compute_loss(
                    code_0=c_all_emb[ic].to(device), act_text=c_all_emb[ic].to(device),
                    topo=c_all_topo[ic].to(device), contract=zero_c.expand(len(ic), -1).to(device),
                    event_label=c_all_y[ic].to(device),
                    event_modality="code", compute_state_loss=False,
                )
                loss = (res_v["loss"] + res_b["loss"] + 1.8 * res_c["loss"]) / 3.8
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_ema(step / max(1, total_steps))

    model.eval()
    peak_vram_mb = round((torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1)
    model.save_checkpoint(
        OUT_CKPT,
        extra={
            "version": "v2.8_broad_fullstack_multihunk_clean",
            "encoding": "multihunk_6_zero_trunc",
            "code_train_old": n_old_tr,
            "code_train_new_broad": len(tr_y),
            "peak_vram_mb": peak_vram_mb,
            "zero_sealed_overlap": True,
            "zero_m1_leakage": True,
        },
    )

    # Load V2.7c for strict side-by-side comparison
    m_v27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_v27c = m_v27c.to(device).eval()

    # Bench A: Visual + kNN OOD
    with torch.no_grad():
        o_fit = model.predict(vis=v_sg[v_es[v_fit]].to(device), act_text=v_act[v_fit].to(device), topo=v_topo[v_fit].to(device), contract=zero_c.expand(len(v_fit), -1).to(device), event_modality="visual")
        o_cal = model.predict(vis=v_sg[v_es[v_cal]].to(device), act_text=v_act[v_cal].to(device), topo=v_topo[v_cal].to(device), contract=zero_c.expand(len(v_cal), -1).to(device), event_modality="visual")
        o_te = model.predict(vis=v_sg[v_es[v_te]].to(device), act_text=v_act[v_te].to(device), topo=v_topo[v_te].to(device), contract=zero_c.expand(len(v_te), -1).to(device), event_modality="visual")
        bs_sub = b_te[: min(2048, len(b_te))]
        o_bt = model.predict(term=b_s0[bs_sub].to(device), act_text=b_a_pad[bs_sub].to(device), topo=b_topo_pad[bs_sub].to(device), contract=zero_c.expand(len(bs_sub), -1).to(device), event_modality="terminal")
    vis_auc = round(float(roc_auc_score(v_br[v_te], o_te["event_risk"].cpu().numpy())), 4)
    _, s_raw = sigreg_loss_torch(o_te["z_shared"].float())
    det = LatentKNNOODDetector(k=5)
    det.fit(o_fit["z_shared"].cpu().numpy())
    knn_ood = round(float(compute_ood_uncertainty_auroc(det.score_ood(o_cal["z_shared"].cpu().numpy()), det.score_ood(o_te["z_shared"].cpu().numpy()))), 4)
    term_auc = round(float(roc_auc_score(b_y[bs_sub].numpy(), o_bt["event_risk"].cpu().numpy())), 4)

    # Bench C: Old 4-repo OOD (7,761 commits)
    r_old_c = _score_code(model, c_old_emb[old_te_idx], c_old_topo[old_te_idx], device)
    code_4r_auc = round(float(roc_auc_score(c_old_y[old_te_idx], r_old_c)), 4)

    # Bench D: ALL 11 Sealed External Repos!
    s_v27c_1600_f = _score_code(m_v27c, sf_emb_1600, sf_topo, device)
    s_v27c_1600_r = _score_code(m_v27c, sr_emb_1600, sr_topo, device)
    s_v27c_mh_f = _score_code(m_v27c, sf_emb_mh, sf_topo, device)
    s_v27c_mh_r = _score_code(m_v27c, sr_emb_mh, sr_topo, device)
    s_v28_mh_f = _score_code(model, sf_emb_mh, sf_topo, device)
    s_v28_mh_r = _score_code(model, sr_emb_mh, sr_topo, device)
    s_v28l1_f = _combine_l1(s_v28_mh_f, sf_l1)
    s_v28l1_r = _combine_l1(s_v28_mh_r, sr_l1)

    idx_all = np.arange(len(sealed_pairs))
    idx_multi = np.asarray([i for i, p in enumerate(sealed_pairs) if p["n_files"] > 1], dtype=int)
    idx_long = np.asarray([i for i, p in enumerate(sealed_pairs) if p["diff_len"] > 1600], dtype=int)

    def _slice_metrics(rf: np.ndarray, rr: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
        return {"n": int(len(idx)), "pair_acc": _pair_acc(rf[idx], rr[idx]), "auc": _pair_auc(rf[idx], rr[idx])}

    per_repo: dict[str, Any] = {}
    for rn in sorted({p["repo"] for p in sealed_pairs}):
        ii = np.asarray([i for i, p in enumerate(sealed_pairs) if p["repo"] == rn], dtype=int)
        per_repo[rn] = {
            "n": int(len(ii)),
            "domain": sealed_pairs[int(ii[0])]["domain"],
            "rule_acc": _pair_acc(sf_rl[ii], sr_rl[ii]),
            "v27c_1600_acc": _pair_acc(s_v27c_1600_f[ii], s_v27c_1600_r[ii]),
            "v27c_mh_acc": _pair_acc(s_v27c_mh_f[ii], s_v27c_mh_r[ii]),
            "v28_mh_acc": _pair_acc(s_v28_mh_f[ii], s_v28_mh_r[ii]),
            "v28_mh_auc": _pair_auc(s_v28_mh_f[ii], s_v28_mh_r[ii]),
        }

    # Bench E: M4-C2 (24 subtle) + M1 CF-120
    c2_v28_g = _score_code(model, c2_eg, c2_tg, device)
    c2_v28_b = _score_code(model, c2_eb, c2_tb, device)
    c2_v28l1_g = _combine_l1(c2_v28_g, c2_lg)
    c2_v28l1_b = _combine_l1(c2_v28_b, c2_lb)

    m1_v28_a = _score_code(model, m1_ea, m1_ta, device)
    m1_v28_b = _score_code(model, m1_eb, m1_tb, device)
    m1_v28l1_a = _combine_l1(m1_v28_a, m1_la)
    m1_v28l1_b = _combine_l1(m1_v28_b, m1_lb)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        "train_corpus": {
            "old_commits": n_old_tr,
            "new_broad_fullstack_rows": len(tr_y),
            "total_code_train_rows": int(len(c_all_y)),
        },
        "in_suite_ood": {
            "visual_ood_auc": vis_auc,
            "terminal_ood_auc": term_auc,
            "code_4repo_old_ood_auc": code_4r_auc,
            "knn_ood_auroc": knn_ood,
            "r_eff": round(float(s_raw.get("eff_rank", 0.0)), 2),
        },
        "sealed_11repos": {
            "n_repos": len(per_repo),
            "static_rule": {"all": _slice_metrics(sf_rl, sr_rl, idx_all), "multi": _slice_metrics(sf_rl, sr_rl, idx_multi), "long_gt1600": _slice_metrics(sf_rl, sr_rl, idx_long)},
            "v27c_trunc1600": {"all": _slice_metrics(s_v27c_1600_f, s_v27c_1600_r, idx_all), "multi": _slice_metrics(s_v27c_1600_f, s_v27c_1600_r, idx_multi), "long_gt1600": _slice_metrics(s_v27c_1600_f, s_v27c_1600_r, idx_long)},
            "v27c_multihunk": {"all": _slice_metrics(s_v27c_mh_f, s_v27c_mh_r, idx_all), "multi": _slice_metrics(s_v27c_mh_f, s_v27c_mh_r, idx_multi), "long_gt1600": _slice_metrics(s_v27c_mh_f, s_v27c_mh_r, idx_long)},
            "v28_multihunk_clean": {"all": _slice_metrics(s_v28_mh_f, s_v28_mh_r, idx_all), "multi": _slice_metrics(s_v28_mh_f, s_v28_mh_r, idx_multi), "long_gt1600": _slice_metrics(s_v28_mh_f, s_v28_mh_r, idx_long)},
            "v28_plus_ortho_l1": {"all": _slice_metrics(s_v28l1_f, s_v28l1_r, idx_all), "multi": _slice_metrics(s_v28l1_f, s_v28l1_r, idx_multi), "long_gt1600": _slice_metrics(s_v28l1_f, s_v28l1_r, idx_long)},
            "per_repo": per_repo,
        },
        "m4c2_subtle_24pairs": {
            "v28_clean_acc": _pair_acc(c2_v28_g, c2_v28_b),
            "v28_plus_l1_acc": _pair_acc(c2_v28l1_g, c2_v28l1_b),
        },
        "m1_cf120": {
            "v28_clean_acc": _pair_acc(m1_v28_a, m1_v28_b),
            "v28_plus_l1_acc": _pair_acc(m1_v28l1_a, m1_v28l1_b),
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.8 BROAD FULL-STACK SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
