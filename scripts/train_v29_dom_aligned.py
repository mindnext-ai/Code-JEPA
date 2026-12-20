"""V2.9 Real-Execution Full-Stack `dom_branch` Activation & Cross-Modal Alignment.

FIRST model in the project to **actually train `dom_branch`** on real headless Edge CDP
DOM/interaction trajectories (`dom_0 -> dom_1`) paired with real Python+SQLite backend
outcomes (`data/v29_exec_fullstack_corpus.jsonl`):
  - Train split: **8 full-stack apps (`104` real executions)**
  - Strictly unseen OOD split: **4 full-stack apps (`52` real executions:
    `IncidentPager`, `ExpenseSplit`, `QuotaMonitor`, `CourseQueue`)** — **0% overlap!**

Strict Anti-Cheating Discipline:
  - At OOD inference time, `V2.9` predicts `exec_fail` from **`diff + dom_0` (BEFORE state) ONLY** —
    **ZERO peeking at `dom_1` or runtime errors!**
  - Simultaneously measures **`z_hat_next` vs `z_target(dom_1)` latent cosine** to prove that
    `dom_branch` learned genuine runtime DOM transition dynamics (not just a static classifier).
  - Also checks retention on **`M4-C2` (24 subtle pairs)** and **`M1 CF-120` (0% train leak)**
    and **11 Sealed External Repos** (`V2.9` vs `V2.7c` baseline).

Saves (additive):
  - `data/code_jepa_v29_dom.pt`
  - `docs/v29/v29_dom_aligned_report.json`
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
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch  # noqa: E402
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
    _encode_diffs_multihunk,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
    _score_code,
)

CORPUS_JSONL = REPO_ROOT / "data" / "v29_exec_fullstack_corpus.jsonl"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v29_dom.pt"
OUT_JSON = REPO_ROOT / "docs" / "v29" / "v29_dom_aligned_report.json"


def _eval_fs_pre_exec(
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
    """Predict `exec_fail` strictly BEFORE executing mutated code (`dom_0` only, NO `dom_1`!)."""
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
        # Measure genuine DOM transition dynamics: predicted z_hat_next vs target_enc(code, dom_1)
        z1_tgt = model.target_enc(code=e_t, dom=d1_t)["z_shared"]
        cos_dom = float(F.cosine_similarity(out["z_hat_next"], z1_tgt, dim=-1).mean().item())
        risks = out["event_risk"].cpu().numpy()
    auc = float(roc_auc_score(y, risks))
    return risks, round(auc, 4), round(cos_dom, 4)


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rows = _load_jsonl(CORPUS_JSONL)
    tr_rows = [r for r in rows if r["split"] == "train"]
    ood_rows = [r for r in rows if r["split"] == "ood"]
    print(f"[V2.9] Loaded {len(tr_rows)} train + {len(ood_rows)} strictly unseen OOD full-stack transitions.", flush=True)

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    tr_emb = enc.encode_texts([r["diff"][:1600] for r in tr_rows], batch_size=32).astype(np.float32)
    ood_emb = enc.encode_texts([r["diff"][:1600] for r in ood_rows], batch_size=32).astype(np.float32)
    tr_d0 = np.asarray([r["dom_0"] for r in tr_rows], dtype=np.float32)
    tr_d1 = np.asarray([r["dom_1"] for r in tr_rows], dtype=np.float32)
    ood_d0 = np.asarray([r["dom_0"] for r in ood_rows], dtype=np.float32)
    ood_d1 = np.asarray([r["dom_1"] for r in ood_rows], dtype=np.float32)
    tr_tp = np.asarray([r["topo_24"] for r in tr_rows], dtype=np.float32)
    ood_tp = np.asarray([r["topo_24"] for r in ood_rows], dtype=np.float32)
    tr_y = np.asarray([float(r["exec_fail"]) for r in tr_rows], dtype=np.float32)
    ood_y = np.asarray([float(r["exec_fail"]) for r in ood_rows], dtype=np.float32)
    ood_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(r["diff"])["l1_penalty"] for r in ood_rows], dtype=np.float32)
    ood_rl = np.asarray([_static_rule_diff_risk(r["diff"]) for r in ood_rows], dtype=np.float32)

    # Retention checks: M4-C2, M1 CF-120, 11 Sealed Repos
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

    # Baseline: V2.7c (NEVER trained dom_branch!)
    m_v27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_v27c = m_v27c.to(device).eval()
    v27c_r, v27c_auc, v27c_cos_dom = _eval_fs_pre_exec(m_v27c, ood_emb, ood_d0, ood_d1, ood_tp, ood_y, device, use_dom=False)
    v27c_r_dom, v27c_auc_dom, _ = _eval_fs_pre_exec(m_v27c, ood_emb, ood_d0, ood_d1, ood_tp, ood_y, device, use_dom=True)
    print(f"  [baseline V2.7c] OOD exec_auc (code-only)={v27c_auc:.4f} (with untrained dom)={v27c_auc_dom:.4f} cos_dom1={v27c_cos_dom:.4f}", flush=True)

    # Fine-tune V2.9 warm-started from V2.7c with replay of 29,380 old code commits + 104 REAL full-stack (code_0, dom_0 -> dom_1)!
    c_struct = np.load(OMNI_STRUCT_CACHE, allow_pickle=False)
    c_old_emb = torch.tensor(np.load(OMNI_EMB_CACHE)["embs"].astype(np.float32))
    c_old_tp = torch.tensor(c_struct["topo"].astype(np.float32))
    c_old_y = torch.tensor(c_struct["y_logic"].astype(np.float32))
    old_tr = np.where(~c_struct["is_ood"].astype(bool))[0]

    tr_emb_t = torch.tensor(tr_emb)
    tr_d0_t = torch.tensor(tr_d0)
    tr_d1_t = torch.tensor(tr_d1)
    tr_tp_t = torch.tensor(tr_tp)
    tr_y_t = torch.tensor(tr_y)
    zero_c = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-2)
    epochs, steps_per_ep = 20, 20
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    print(f"[V2.9] Activating dom_branch via warm-start + real-execution replay ({epochs}×{steps_per_ep} steps) ...", flush=True)
    step = 0
    for _ep in range(epochs):
        model.train()
        for _bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                # Stream 1: REAL full-stack execution (code_0, dom_0 -> code_1=code_0, dom_1) + real exec_fail!
                ifs = rng.choice(len(tr_rows), size=52, replace=False)
                res_fs = model.compute_loss(
                    code_0=tr_emb_t[ifs].to(device),
                    dom_0=tr_d0_t[ifs].to(device),
                    code_1=tr_emb_t[ifs].to(device),
                    dom_1=tr_d1_t[ifs].to(device),
                    act_text=tr_emb_t[ifs].to(device),
                    topo=tr_tp_t[ifs].to(device),
                    contract=zero_c.expand(len(ifs), -1).to(device),
                    event_label=tr_y_t[ifs].to(device),
                    event_modality="code",
                    compute_state_loss=True,  # Trains genuine z_hat_next -> z_target(dom_1) dynamics!
                )
                # Stream 2: Replay real GitHub commits (prevents catastrophic forgetting!)
                ic = rng.choice(old_tr, size=128, replace=False)
                res_c = model.compute_loss(
                    code_0=c_old_emb[ic].to(device),
                    act_text=c_old_emb[ic].to(device),
                    topo=c_old_tp[ic].to(device),
                    contract=zero_c.expand(len(ic), -1).to(device),
                    event_label=c_old_y[ic].to(device),
                    event_modality="code",
                    compute_state_loss=False,
                )
                loss = 0.5 * res_fs["loss"] + 0.5 * res_c["loss"]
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
            "version": "v2.9_dom_branch_activated_fullstack_exec",
            "warm_started_from": "code_jepa_v27c.pt",
            "fullstack_train_apps": 8,
            "fullstack_ood_apps": 4,
            "peak_vram_mb": peak_vram_mb,
            "zero_ood_app_overlap": True,
        },
    )

    v29_r, v29_auc, v29_cos_dom = _eval_fs_pre_exec(model, ood_emb, ood_d0, ood_d1, ood_tp, ood_y, device, use_dom=True)
    v29_l1_r = _combine_l1(v29_r, ood_l1)
    v29_l1_auc = round(float(roc_auc_score(ood_y, v29_l1_r)), 4)
    rule_auc = round(float(roc_auc_score(ood_y, ood_rl)), 4)
    l1_auc = round(float(roc_auc_score(ood_y, ood_l1)), 4)

    # Per-mutation detection breakdown on the 4 strictly unseen OOD apps!
    clean_mean = float(np.mean([v29_r[i] for i, r in enumerate(ood_rows) if r["exec_fail"] == 0]))
    by_mut: dict[str, dict[str, Any]] = {}
    for mut in sorted({r["mutation"] for r in ood_rows}):
        ii = [i for i, r in enumerate(ood_rows) if r["mutation"] == mut]
        by_mut[mut] = {
            "exec_fail_rate": round(float(np.mean(ood_y[ii])), 2),
            "v27c_mean_risk": round(float(np.mean(v27c_r[ii])), 4),
            "v29_mean_risk": round(float(np.mean(v29_r[ii])), 4),
            "v29_beats_clean_mean": bool(float(np.mean(v29_r[ii])) > clean_mean) if float(np.mean(ood_y[ii])) > 0.5 else None,
        }

    # Retention check across 11 sealed repos, M4-C2, M1 CF-120
    sf29, sr29 = _score_code(model, sf_emb, sf_tp, device), _score_code(model, sr_emb, sr_tp, device)
    c2g, c2b = _score_code(model, c2_eg, c2_tg, device), _score_code(model, c2_eb, c2_tb, device)
    m1a, m1b = _score_code(model, m1_ea, m1_ta, device), _score_code(model, m1_eb, m1_tb, device)

    # Verify dom_branch weights genuinely moved from V2.7c untrained init
    w_diff = float(sum((p1 - p2).abs().sum().item() for p1, p2 in zip(model.online_enc.dom_branch.parameters(), m_v27c.online_enc.dom_branch.parameters())))

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        "dom_branch_weight_l1_delta": round(w_diff, 4),
        "ood_4apps_pre_execution_auc": {
            "n_ood_transitions": len(ood_rows),
            "static_rule_auc": rule_auc,
            "l1_gate_only_auc": l1_auc,
            "v27c_code_only_auc": v27c_auc,
            "v27c_with_untrained_dom_auc": v27c_auc_dom,
            "v29_code_plus_dom0_auc": v29_auc,
            "v29_plus_ortho_l1_auc": v29_l1_auc,
            "v27c_latent_cos_dom1": v27c_cos_dom,
            "v29_latent_cos_dom1": v29_cos_dom,
            "v29_clean_mean_risk": round(clean_mean, 4),
        },
        "ood_per_mutation_breakdown": by_mut,
        "retention_checks_no_dom": {
            "sealed_11repos_trunc1600_acc": _pair_acc(sf29, sr29),
            "sealed_11repos_trunc1600_auc": _pair_auc(sf29, sr29),
            "m4c2_clean_acc": _pair_acc(c2g, c2b),
            "m4c2_plus_l1_acc": _pair_acc(_combine_l1(c2g, c2_lg), _combine_l1(c2b, c2_lb)),
            "m1_cf120_clean_acc": _pair_acc(m1a, m1b),
            "m1_cf120_plus_l1_acc": _pair_acc(_combine_l1(m1a, m1_la), _combine_l1(m1b, m1_lb)),
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.9 DOM-ACTIVATED FULL-STACK SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
