"""V3.0b Continual Training: Add 16 Real OSS DOM Apps to `OmniWorldJEPAV3` with Replay.

Continues training from `data/code_jepa_v30_omni.pt` (WITHOUT overwriting it; saves to
`data/code_jepa_v30b_omni.pt`) by adding the `16` real OSS DOM training apps (`128` rows from
`data/v29c_real_oss_dom_corpus.jsonl`, `split == "train"`, strict `0%` overlap with the `13`
OOD apps), combined with anti-forgetting replay of all 4 original `V3.0` training streams and
50/50 state-isolated (`code_0=None`) alignment.

Evaluates baseline `V3.0` vs `V3.0b` head-to-head with the exact same code path across:
  - S1 (`sealed_11_repos`, 250 pairs)
  - S2 (`m4c2_subtle_24`, 24 pairs)
  - S3 (`m1_cf120`, 120 pairs)
  - S4 (`real_oss_dom_13`, 104 OOD rows, `code=None`)
  - S5 (`quad_modal_ood_h1`, 78 OOD rows, `code=None`, plus latent transition cosines)
  - S6 (`forward_h2_planning`, 6 OOD apps × 4 candidates via `OmniWorldV3BeamPlanner`, plus 18 H=2 rollouts)
  - Retention & representation health (`visual V2.6b`, `code 4-repo`, `terminal BGE`, `r_eff`, `kNN OOD`)

Saves raw report to `docs/v30/v30b_continual_report.json`.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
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
from jepa_world_model.v27_world_model import (  # noqa: E402
    LatentKNNOODDetector,
    evaluate_orthogonal_l1_contract_gate,
)
from jepa_world_model.v30_omni_world_model import (  # noqa: E402
    OmniWorldJEPAV3,
    OmniWorldV3BeamPlanner,
    hybrid_sigreg_loss_torch,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v27_m3c import _eval_code_pair_acc, _load_or_build_omni_struct_features  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    V28_SEALED_JSONL,
    _combine_l1,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
)

# Checkpoints
BASE_V30_CKPT = REPO_ROOT / "data" / "code_jepa_v30_omni.pt"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v30b_omni.pt"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30b_continual_report.json"

# Datasets & caches
OSS_JSONL = REPO_ROOT / "data" / "v29c_real_oss_dom_corpus.jsonl"
QUAD_JSONL = REPO_ROOT / "data" / "v30_quad_modal_corpus.jsonl"
QUAD_NPZ = REPO_ROOT / "data" / "v30_quad_modal_cache.npz"
V26_NPZ = REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz"
OMNI_EMB_NPZ = REPO_ROOT / "data" / "omni_v4_unixcoder_cache.npz"
BGE_NPZ = REPO_ROOT / "data" / "github_commits_bge_clean_v2.npz"
M1_JSONL = REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl"

CAND_MUTS = (
    "clean_ui_border",
    "clean_add_badge",
    "bug_fe_css_clip_overflow",
    "bug_fe_drop_click_listener",
)
CLEAN_MUTS = {"clean_ui_border", "clean_add_badge"}
MAX_HUNKS = 6


def _count_diff_files(diff_text: str) -> int:
    txt = diff_text or ""
    git_hdrs = len(re.findall(r"^diff --git ", txt, flags=re.MULTILINE))
    if git_hdrs > 0:
        return git_hdrs
    minus_hdrs = len(re.findall(r"^--- (?:a/|/dev/null)", txt, flags=re.MULTILINE))
    return minus_hdrs


def _validate_quad_cache(quad: dict[str, Any], h1_rows: list[dict[str, Any]]) -> None:
    n = len(h1_rows)
    if len(quad["h1_ood"]) != n or len(quad["h1_y"]) != n or len(quad["h1_dom0"]) != n or len(quad["h1_topo"]) != n:
        raise ValueError(f"v30_quad_modal_cache.npz row count mismatch vs corpus ({len(quad['h1_y'])} != {n})")
    exp_ood = np.asarray([r["split"] == "ood" for r in h1_rows], dtype=bool)
    exp_y = np.asarray([float(r["exec_fail"]) for r in h1_rows], dtype=np.float32)
    exp_dom0 = np.asarray([r["dom_0"] for r in h1_rows], dtype=np.float32)
    exp_topo = np.asarray([r["topo_24"] for r in h1_rows], dtype=np.float32)
    if not np.array_equal(quad["h1_ood"].astype(bool), exp_ood):
        raise ValueError("v30_quad_modal_cache.npz h1_ood split mismatch vs corpus")
    if not np.allclose(quad["h1_y"].astype(np.float32), exp_y, atol=1e-6):
        raise ValueError("v30_quad_modal_cache.npz h1_y mismatch vs corpus")
    if not np.allclose(quad["h1_dom0"].astype(np.float32), exp_dom0, atol=1e-5):
        raise ValueError("v30_quad_modal_cache.npz h1_dom0 mismatch vs corpus")
    if not np.allclose(quad["h1_topo"].astype(np.float32), exp_topo, atol=1e-5):
        raise ValueError("v30_quad_modal_cache.npz h1_topo mismatch vs corpus")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to write report through symlink: {path}")
    resolved_parent = path.parent.resolve()
    if not resolved_parent.is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"Refusing to write report outside repository: {path}")
    resolved_parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(dir=str(resolved_parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _is_valid_h2_clean_plan(plans: list[dict[str, Any]]) -> bool:
    if not plans:
        return False
    top = plans[0]
    actions = top.get("actions") or []
    return bool(
        top.get("steps_planned") == 2
        and not top.get("incomplete", False)
        and len(actions) == 2
        and all(a in CLEAN_MUTS for a in actions)
    )


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(probs[mask].mean()) - float(labels[mask].mean()))
    return round(float(ece), 4)


def _pad_dom_to_20(dom: np.ndarray) -> np.ndarray:
    if dom.shape[1] >= 20:
        return dom[:, :20].astype(np.float32)
    out = np.zeros((len(dom), 20), dtype=np.float32)
    out[:, : dom.shape[1]] = dom
    return out


def _encode_hunks(enc: FrozenCodeEncoder, diffs: list[str], max_hunks: int = MAX_HUNKS) -> tuple[np.ndarray, np.ndarray]:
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


def _score_v30(
    model: OmniWorldJEPAV3,
    hunks: np.ndarray,
    hmask: np.ndarray,
    topo: np.ndarray,
    device: torch.device,
    *,
    use_code_state: bool = True,
    dom: np.ndarray | None = None,
    term: np.ndarray | None = None,
    vis_patches: np.ndarray | None = None,
    event_modality: str = "code",
    bs: int = 64,
) -> np.ndarray:
    out_all: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(hunks), bs):
            e = s + bs
            ht = torch.tensor(hunks[s:e], dtype=torch.float32, device=device)
            hm = torch.tensor(hmask[s:e], dtype=torch.bool, device=device)
            tp = torch.tensor(topo[s:e], dtype=torch.float32, device=device)
            dt = torch.tensor(dom[s:e], dtype=torch.float32, device=device) if dom is not None else None
            tm = torch.tensor(term[s:e], dtype=torch.float32, device=device) if term is not None else None
            vp = torch.tensor(vis_patches[s:e], dtype=torch.float32, device=device) if vis_patches is not None else None
            out = model.predict(
                code=ht if use_code_state else None,
                code_hunk_mask=hm if use_code_state else None,
                dom=dt,
                term=tm,
                vis_patches=vp,
                act_code=ht,
                act_hunk_mask=hm,
                topo=tp,
                event_modality=event_modality,
            )
            out_all.append(out["event_risk"].cpu().numpy())
    return np.concatenate(out_all).astype(np.float32)


def _calibrate_temperatures_on_train(
    model: OmniWorldJEPAV3,
    logits_by_head: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, float]:
    temps: dict[str, float] = {}
    for head_name, (logits, labels) in logits_by_head.items():
        log_t = torch.zeros(1, device=logits.device, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=40)

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            t = torch.exp(log_t).clamp(min=0.25, max=6.0)
            loss = F.binary_cross_entropy_with_logits(logits / t, labels)
            loss.backward()
            return loss

        opt.step(_closure)
        with torch.no_grad():
            model.event_log_temps[head_name].copy_(log_t.detach().to(model.event_log_temps[head_name].device))
            temps[head_name] = round(float(model.get_temperature(head_name).item()), 4)
    return temps


def _evaluate_model(
    model: OmniWorldJEPAV3,
    *,
    device: torch.device,
    eval_data: dict[str, Any],
    quad: dict[str, Any],
    q_png: torch.Tensor,
    h1_tr: np.ndarray,
    h1_ood: np.ndarray,
    h2_ood: np.ndarray,
    v_patches: torch.Tensor,
    v_hunks: torch.Tensor,
    v_hmask: torch.Tensor,
    v_topo: torch.Tensor,
    v_es: np.ndarray,
    v_et: np.ndarray,
    v_ood: np.ndarray,
    v_y_np: np.ndarray,
    c_emb: torch.Tensor,
    c_topo: torch.Tensor,
    c_tr: np.ndarray,
    c_ood: np.ndarray,
    c_ood_mask: np.ndarray,
    omni_st: dict[str, Any],
    b_s0: torch.Tensor,
    b_a_pad: torch.Tensor,
    b_topo_pad: torch.Tensor,
    b_ood: np.ndarray,
    b_y_np: np.ndarray,
    return_raw_non_dom: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    s1 = eval_data["s1"]
    s2 = eval_data["s2"]
    s3 = eval_data["s3"]
    s4 = eval_data["s4"]
    s5 = eval_data["s5"]
    s6 = eval_data["s6"]

    # S1: Sealed 11 repos (250 pairs)
    s1_f = _score_v30(model, s1["fh"], s1["fhm"], s1["ft"], device, use_code_state=True, event_modality="code")
    s1_r = _score_v30(model, s1["rh"], s1["rhm"], s1["rt"], device, use_code_state=True, event_modality="code")
    s1_fp = _score_v30(model, s1["fh"], s1["fhm"], s1["ft"], device, use_code_state=False, event_modality="code")
    s1_rp = _score_v30(model, s1["rh"], s1["rhm"], s1["rt"], device, use_code_state=False, event_modality="code")
    s1_fl, s1_rl = _combine_l1(s1_f, s1["fl1"]), _combine_l1(s1_r, s1["rl1"])

    # S2: M4-C2 Subtle (24 pairs)
    s2_g = _score_v30(model, s2["gh"], s2["ghm"], s2["gt"], device, use_code_state=True, event_modality="code")
    s2_b = _score_v30(model, s2["bh"], s2["bhm"], s2["bt"], device, use_code_state=True, event_modality="code")
    s2_gl, s2_bl = _combine_l1(s2_g, s2["gl1"]), _combine_l1(s2_b, s2["bl1"])

    # S3: M1 CF-120 (120 pairs)
    s3_a = _score_v30(model, s3["ah"], s3["ahm"], s3["at"], device, use_code_state=True, event_modality="code")
    s3_b = _score_v30(model, s3["bh"], s3["bhm"], s3["bt"], device, use_code_state=True, event_modality="code")
    s3_al, s3_bl = _combine_l1(s3_a, s3["al1"]), _combine_l1(s3_b, s3["bl1"])

    # S4: 13 Real OSS OOD Web Apps (104 rows, strictly code=None)
    s4_p = _score_v30(model, s4["h"], s4["hm"], s4["tp"], device, use_code_state=False, dom=s4["dom20"], event_modality="dom")
    s4_pl = _combine_l1(s4_p, s4["l1"])

    # S5: Quad-Modal H=1 OOD (78 rows, strictly code=None for serving alignment)
    s5_dom = _score_v30(model, s5["code"], s5["cmask"], s5["tp"], device, use_code_state=False, dom=s5["dom20"], event_modality="dom")
    s5_q4 = _score_v30(
        model, s5["code"], s5["cmask"], s5["tp"], device,
        use_code_state=False, dom=s5["dom20"], term=s5["t0"], vis_patches=s5["v0"], event_modality="dom",
    )
    s5_q4_l1 = _combine_l1(s5_q4, s5["l1"])

    # Cross-modal latent cosines & H=2 rollout on quad OOD
    with torch.no_grad():
        qo_c = torch.tensor(quad["h1_code"][h1_ood], dtype=torch.float32, device=device)
        qo_cm = torch.tensor(quad["h1_cmask"][h1_ood], dtype=torch.bool, device=device)
        qo_tp = torch.tensor(quad["h1_topo"][h1_ood], dtype=torch.float32, device=device)
        qo_d0 = torch.tensor(quad["h1_dom0"][h1_ood], dtype=torch.float32, device=device)
        qo_d1 = torch.tensor(quad["h1_dom1"][h1_ood], dtype=torch.float32, device=device)
        qo_v0 = q_png[quad["h1_p0"][h1_ood]].to(device)
        qo_v1 = q_png[quad["h1_p1"][h1_ood]].to(device)
        qo_t0 = torch.tensor(quad["h1_t0"][h1_ood], dtype=torch.float32, device=device)
        qo_t1 = torch.tensor(quad["h1_t1"][h1_ood], dtype=torch.float32, device=device)
        qo_out = model.predict(
            code=qo_c, code_hunk_mask=qo_cm, term=qo_t0, dom=qo_d0, vis_patches=qo_v0,
            act_code=qo_c, act_hunk_mask=qo_cm, topo=qo_tp, event_modality="dom",
        )
        z1_tgt = model.target_enc(
            code=qo_c, code_hunk_mask=qo_cm, term=qo_t1, dom=qo_d1, vis_patches=qo_v1, apply_modality_dropout=False,
        )
        cos_shared = round(float(F.cosine_similarity(qo_out["z_hat_next"], z1_tgt["z_shared"], dim=-1).mean().item()), 4)
        cos_dom = round(float(F.cosine_similarity(qo_out["z_hat_branches"]["dom"], z1_tgt["z_dom"], dim=-1).mean().item()), 4)
        cos_vis = round(float(F.cosine_similarity(qo_out["z_hat_branches"]["vis"], z1_tgt["z_vis"], dim=-1).mean().item()), 4)
        cos_term = round(float(F.cosine_similarity(qo_out["z_hat_branches"]["term"], z1_tgt["z_term"], dim=-1).mean().item()), 4)

        h2_res = model.rollout(
            code_0=torch.tensor(quad["h2_code0"][h2_ood], dtype=torch.float32, device=device),
            code_hunk_mask_0=torch.tensor(quad["h2_cmask0"][h2_ood], dtype=torch.bool, device=device),
            term_0=torch.tensor(quad["h2_t0"][h2_ood], dtype=torch.float32, device=device),
            dom_0=torch.tensor(quad["h2_dom0"][h2_ood], dtype=torch.float32, device=device),
            vis_patches_0=q_png[quad["h2_p0"][h2_ood]].to(device),
            act_codes=[
                torch.tensor(quad["h2_code0"][h2_ood], dtype=torch.float32, device=device),
                torch.tensor(quad["h2_code1"][h2_ood], dtype=torch.float32, device=device),
            ],
            act_hunk_masks=[
                torch.tensor(quad["h2_cmask0"][h2_ood], dtype=torch.bool, device=device),
                torch.tensor(quad["h2_cmask1"][h2_ood], dtype=torch.bool, device=device),
            ],
            topos=[
                torch.tensor(quad["h2_topo0"][h2_ood], dtype=torch.float32, device=device),
                torch.tensor(quad["h2_topo1"][h2_ood], dtype=torch.float32, device=device),
            ],
            event_modality="dom",
        )
        h2_y_ood = quad["h2_y"][h2_ood]
        h2_risk_auc = round(float(roc_auc_score(h2_y_ood, h2_res["risk_trajectory"][:, -1].cpu().numpy())), 4)
        h2_plan_auc = round(float(roc_auc_score(1.0 - h2_y_ood, h2_res["plan_score"].cpu().numpy())), 4)

        # S6: Forward H=2 Beam-Search Planning (6 unseen apps, code_0=None)
        planner = OmniWorldV3BeamPlanner(model, device=device)
        s6_dom_wins = 0
        s6_q4_wins = 0
        for app_bundle in s6["apps"]:
            p_dom = planner.plan_beam(
                candidate_actions=app_bundle["cands"],
                code_0=None, dom_0=app_bundle["dom0"],
                horizon=2, beam_width=4, allow_repeat=False, top_k=4, event_modality="dom",
            )
            p_q4 = planner.plan_beam(
                candidate_actions=app_bundle["cands"],
                code_0=None, dom_0=app_bundle["dom0"], term_0=app_bundle["t0"], vis_patches_0=app_bundle["v0"],
                horizon=2, beam_width=4, allow_repeat=False, top_k=4, event_modality="dom",
            )
            s6_dom_wins += int(_is_valid_h2_clean_plan(p_dom))
            s6_q4_wins += int(_is_valid_h2_clean_plan(p_q4))

        # Retention: Visual V2.6b (363)
        vo_risks: list[np.ndarray] = []
        for s in range(0, len(v_ood), 64):
            idx = v_ood[s : s + 64]
            vo = model.predict(
                vis_patches=v_patches[v_es[idx]].to(device),
                act_code=v_hunks[idx].to(device),
                act_hunk_mask=v_hmask[idx].to(device),
                topo=v_topo[idx].to(device),
                event_modality="visual",
            )
            vo_risks.append(vo["event_risk"].cpu().numpy())
        vis_ood_raw = np.concatenate(vo_risks).astype(np.float32)
        vis_ood_auc = round(float(roc_auc_score(v_y_np[v_ood], vis_ood_raw)), 4)

        # Retention: 4-Repo Code OOD (7,761)
        co_risks = np.zeros(len(c_emb), dtype=np.float32)
        for s in range(0, len(c_ood), 256):
            idx = c_ood[s : s + 256]
            ce_b = c_emb[idx].to(device)
            co = model.predict(code=ce_b, act_code=ce_b, topo=c_topo[idx].to(device), event_modality="code")
            co_risks[idx] = co["event_risk"].cpu().numpy()
        code_ood_raw = co_risks[c_ood].astype(np.float32)
        code_ood_auc = round(float(roc_auc_score(omni_st["y_logic"][c_ood], code_ood_raw)), 4)
        code_ood_pair_acc = _eval_code_pair_acc(co_risks, c_ood_mask, omni_st["pair_ids"], omni_st["directions"])

        # Retention: Terminal BGE (5,479)
        bo_risks: list[np.ndarray] = []
        for s in range(0, len(b_ood), 256):
            idx = b_ood[s : s + 256]
            bo = model.predict(
                term=b_s0[idx].to(device),
                act_code=b_a_pad[idx].to(device),
                topo=b_topo_pad[idx].to(device),
                event_modality="terminal",
            )
            bo_risks.append(bo["event_risk"].cpu().numpy())
        term_ood_raw = np.concatenate(bo_risks).astype(np.float32)
        term_ood_auc = round(float(roc_auc_score(b_y_np[b_ood], term_ood_raw)), 4)

        # Representation health: effective rank + kNN OOD
        _, sig_stats = hybrid_sigreg_loss_torch(qo_out["z_shared"], centered_weight=model.cfg.centered_sigreg_weight)
        z_id_tr = model.online_enc(code=c_emb[c_tr[:2048]].to(device))["z_shared"].cpu().numpy()
        z_id_te = model.online_enc(code=c_emb[c_ood[:512]].to(device))["z_shared"].cpu().numpy()
        z_ood_shift = z_id_te + np.random.default_rng(137).normal(0.0, 0.75, size=z_id_te.shape).astype(np.float32)
        ood_det = LatentKNNOODDetector(k=5)
        ood_det.fit(z_id_tr)
        s_in = ood_det.score_ood(z_id_te)
        s_out = ood_det.score_ood(z_ood_shift)
        knn_ood_auroc = round(
            float(roc_auc_score(np.concatenate([np.zeros(len(s_in)), np.ones(len(s_out))]), np.concatenate([s_in, s_out]))),
            4,
        )

    s1_acc = _pair_acc(s1_f, s1_r)
    s1_l1_acc = _pair_acc(s1_fl, s1_rl)
    s2_acc = _pair_acc(s2_g, s2_b)
    s2_l1_acc = _pair_acc(s2_gl, s2_bl)
    s3_acc = _pair_acc(s3_a, s3_b)
    s3_l1_acc = _pair_acc(s3_al, s3_bl)
    s4_auc = round(float(roc_auc_score(s4["y"], s4_p)), 4)
    s4_l1_auc = round(float(roc_auc_score(s4["y"], s4_pl)), 4)
    s4_acc05 = round(float(np.mean((s4_p >= 0.5).astype(int) == s4["y"].astype(int))), 4)
    s4_ece = _compute_ece(s4_p, s4["y"])
    s5_dom_auc = round(float(roc_auc_score(s5["y"], s5_dom)), 4)
    s5_q4_auc = round(float(roc_auc_score(s5["y"], s5_q4)), 4)
    s5_q4_l1_auc = round(float(roc_auc_score(s5["y"], s5_q4_l1)), 4)
    s5_ece = _compute_ece(s5_q4, s5["y"])
    s6_dom_rate = round(s6_dom_wins / len(s6["apps"]), 4)
    s6_q4_rate = round(s6_q4_wins / len(s6["apps"]), 4)

    macro4 = round((s1_acc + s2_acc + s3_acc + s4_auc) / 4.0, 4)
    macro4_l1 = round((s1_l1_acc + s2_l1_acc + s3_l1_acc + s4_l1_auc) / 4.0, 4)
    macro6 = round((s1_acc + s2_acc + s3_acc + s4_auc + s5_q4_auc + s6_q4_rate) / 6.0, 4)
    macro6_l1 = round((s1_l1_acc + s2_l1_acc + s3_l1_acc + s4_l1_auc + s5_q4_l1_auc + s6_q4_rate) / 6.0, 4)

    metrics = {
        "s1_sealed_11": {
            "acc": s1_acc,
            "auc": _pair_auc(s1_f, s1_r),
            "multi_acc": _pair_acc(s1_f[s1["multi"]], s1_r[s1["multi"]]),
            "long_acc": _pair_acc(s1_f[s1["long"]], s1_r[s1["long"]]),
            "plus_l1_acc": s1_l1_acc,
            "prior_acc": _pair_acc(s1_fp, s1_rp),
            "prior_auc": _pair_auc(s1_fp, s1_rp),
        },
        "s2_m4c2_24": {
            "acc": s2_acc,
            "auc": _pair_auc(s2_g, s2_b),
            "plus_l1_acc": s2_l1_acc,
            "plus_l1_auc": _pair_auc(s2_gl, s2_bl),
        },
        "s3_m1_cf120": {
            "acc": s3_acc,
            "auc": _pair_auc(s3_a, s3_b),
            "plus_l1_acc": s3_l1_acc,
            "plus_l1_auc": _pair_auc(s3_al, s3_bl),
        },
        "s4_oss_dom_13": {
            "roc_auc": s4_auc,
            "acc_at_0_5": s4_acc05,
            "ece": s4_ece,
            "plus_l1_roc_auc": s4_l1_auc,
        },
        "s5_quad_h1": {
            "dom_only_auc": s5_dom_auc,
            "quad_all4_auc": s5_q4_auc,
            "plus_l1_quad_all4_auc": s5_q4_l1_auc,
            "ece_calibrated": s5_ece,
            "cos_z_shared": cos_shared,
            "cos_z_dom": cos_dom,
            "cos_z_vis": cos_vis,
            "cos_z_term": cos_term,
        },
        "s6_forward_h2": {
            "dom_safe_h2": f"{s6_dom_wins}/{len(s6['apps'])}",
            "dom_safe_h2_rate": s6_dom_rate,
            "quad_all4_safe_h2": f"{s6_q4_wins}/{len(s6['apps'])}",
            "quad_all4_safe_h2_rate": s6_q4_rate,
            "h2_rollout_risk_auc": h2_risk_auc,
            "h2_rollout_plan_score_auc": h2_plan_auc,
        },
        "retention": {
            "visual_v26b_363_auc": vis_ood_auc,
            "code_4repo_7761_auc": code_ood_auc,
            "code_4repo_7761_pair_acc": code_ood_pair_acc,
            "terminal_bge_5479_auc": term_ood_auc,
            "r_eff_raw": round(sig_stats["eff_rank_raw"], 2),
            "r_eff_centered": round(sig_stats["eff_rank_centered"], 2),
            "knn_ood_auroc": knn_ood_auroc,
        },
        "macro_4_neural": macro4,
        "macro_4_plus_l1": macro4_l1,
        "macro_6_neural": macro6,
        "macro_6_plus_l1": macro6_l1,
    }
    if return_raw_non_dom:
        raw_non_dom = {
            "s1_f": s1_f,
            "s1_r": s1_r,
            "s1_fp": s1_fp,
            "s1_rp": s1_rp,
            "s2_g": s2_g,
            "s2_b": s2_b,
            "s3_a": s3_a,
            "s3_b": s3_b,
            "vis_ood": vis_ood_raw,
            "code_ood": code_ood_raw,
            "term_ood": term_ood_raw,
        }
        return metrics, raw_non_dom
    return metrics


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seed = 42
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Load Stream 5 (NEW: 16 real OSS DOM train apps vs 13 OOD apps)
    # ------------------------------------------------------------------
    oss_rows = _load_jsonl(OSS_JSONL)
    oss_tr_rows = [r for r in oss_rows if r["split"] == "train"]
    oss_ood_rows = [r for r in oss_rows if r["split"] == "ood"]
    tr_apps = {r["app"] for r in oss_tr_rows}
    ood_apps_s4 = {r["app"] for r in oss_ood_rows}
    assert not (tr_apps & ood_apps_s4), f"OSS DOM app overlap detected: {tr_apps & ood_apps_s4}"
    print(
        f"[V3.0b] OSS DOM split verified 0% overlap: train={len(oss_tr_rows)} ({len(tr_apps)} apps), "
        f"ood={len(oss_ood_rows)} ({len(ood_apps_s4)} apps)",
        flush=True,
    )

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

    # ------------------------------------------------------------------
    # 2. Pre-encode ALL diff hunk tensors once with frozen UniXcoder
    # ------------------------------------------------------------------
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    oss_tr_c, oss_tr_cm = _encode_hunks(enc, oss_tr_diffs)
    oss_ood_c, oss_ood_cm = _encode_hunks(enc, oss_ood_diffs)

    # S1: Sealed 11 repos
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

    # S2: M4-C2 Subtle 24 pairs
    s2_g = [_canonicalize_diff(compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html")) for p in SUBTLE_PAIRS]
    s2_b = [_canonicalize_diff(compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html")) for p in SUBTLE_PAIRS]
    s2_gh, s2_ghm = _encode_hunks(enc, s2_g)
    s2_bh, s2_bhm = _encode_hunks(enc, s2_b)
    s2_gt = np.stack([extract_zero_truncation_diff_topology(d) for d in s2_g]).astype(np.float32)
    s2_bt = np.stack([extract_zero_truncation_diff_topology(d) for d in s2_b]).astype(np.float32)
    s2_gl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s2_g], dtype=np.float32)
    s2_bl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s2_b], dtype=np.float32)

    # S3: M1 CF-120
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

    # ------------------------------------------------------------------
    # 3. Load cached original 4 streams (strictly train/ood separated)
    # ------------------------------------------------------------------
    quad = dict(np.load(QUAD_NPZ, allow_pickle=False))
    q_png = torch.tensor(quad["png_patches"], dtype=torch.float32)
    h1_tr = np.where(~quad["h1_ood"])[0]
    h1_ood = np.where(quad["h1_ood"])[0]
    h2_tr = np.where(~quad["h2_ood"])[0]
    h2_ood = np.where(quad["h2_ood"])[0]

    q_rows = [json.loads(ln) for ln in QUAD_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h1_rows = [r for r in q_rows if r["horizon"] == 1]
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
    v_y = torch.tensor(v_y_np)
    v_tr = np.where(~v26["edge_ood"])[0]
    v_ood = np.where(v26["edge_ood"])[0]

    omni_emb = np.load(OMNI_EMB_NPZ, allow_pickle=False)["embs"].astype(np.float32)
    omni_st = _load_or_build_omni_struct_features()
    c_emb = torch.tensor(omni_emb, dtype=torch.float32)
    c_topo = torch.tensor(omni_st["topo"].astype(np.float32))
    c_y = torch.tensor(omni_st["y_logic"].astype(np.float32))
    c_ood_mask = omni_st["is_ood"].astype(bool)
    c_tr = np.where(~c_ood_mask)[0]
    c_ood = np.where(c_ood_mask)[0]

    bge = np.load(BGE_NPZ, allow_pickle=False)
    n_bge = len(bge["y_step"])
    n_bge_tr = int(n_bge * 0.80)
    b_s0 = torch.tensor(bge["s_sem"].astype(np.float32))
    b_s1 = torch.tensor(bge["s_next_sem"].astype(np.float32))
    b_a_raw = torch.tensor(bge["a_sem"].astype(np.float32))
    b_a_pad = torch.cat([b_a_raw, torch.zeros((n_bge, 768 - b_a_raw.shape[1]), dtype=torch.float32)], dim=-1)
    b_topo_pad = torch.zeros((n_bge, 24), dtype=torch.float32)
    b_y_np = bge["y_step"].astype(np.float32)
    b_y = torch.tensor(b_y_np)
    b_tr = np.arange(0, n_bge_tr)
    b_ood = np.arange(n_bge_tr, n_bge)

    # ------------------------------------------------------------------
    # 4. Load baseline V3.0 & run identical pre-training audit
    # ------------------------------------------------------------------
    model, _ = OmniWorldJEPAV3.load_checkpoint(BASE_V30_CKPT, map_location=device)
    model = model.to(device)
    eval_kwargs = dict(
        device=device, eval_data=eval_data, quad=quad, q_png=q_png, h1_tr=h1_tr, h1_ood=h1_ood, h2_ood=h2_ood,
        v_patches=v_patches, v_hunks=v_hunks, v_hmask=v_hmask, v_topo=v_topo, v_es=v_es, v_et=v_et, v_ood=v_ood, v_y_np=v_y_np,
        c_emb=c_emb, c_topo=c_topo, c_tr=c_tr, c_ood=c_ood, c_ood_mask=c_ood_mask, omni_st=omni_st,
        b_s0=b_s0, b_a_pad=b_a_pad, b_topo_pad=b_topo_pad, b_ood=b_ood, b_y_np=b_y_np,
    )
    print("[V3.0b] Evaluating baseline V3.0 before continual training ...", flush=True)
    v30_before = _evaluate_model(model, **eval_kwargs)
    print(
        f"  baseline V3.0: S1={v30_before['s1_sealed_11']['acc']} S4={v30_before['s4_oss_dom_13']['roc_auc']} "
        f"S5_q4={v30_before['s5_quad_h1']['quad_all4_auc']} S6={v30_before['s6_forward_h2']['quad_all4_safe_h2']} "
        f"Macro6_L1={v30_before['macro_6_plus_l1']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. Continual training with anti-forgetting replay + code_0=None alignment
    # ------------------------------------------------------------------
    epochs = 12
    steps_per_epoch = 40
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=1e-5)

    print(f"[V3.0b] Continual training for {epochs} epochs × {steps_per_epoch} steps (lr=1.2e-4) ...", flush=True)
    model.train()
    for ep in range(epochs):
        ep_l: dict[str, list[float]] = {k: [] for k in ("oss", "quad", "h2", "vis", "code", "term")}
        for st_i in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            iso_oss = (st_i % 2 == 0)
            iso_q = ((st_i + 1) % 2 == 0)
            iso_h2 = (st_i % 2 == 0)
            iso_c = (st_i % 2 == 0)

            # (1) NEW Stream 5: Real OSS DOM train (B=24, 16 apps, 0% OOD overlap)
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

            # (2) Replay Stream 1a: Quad-Modal H1 (B=16)
            qi = rng.choice(h1_tr, size=16, replace=True)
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
                event_modality="dom", apply_modality_dropout=True,
            )

            # (3) Replay Stream 1b: Quad-Modal H=2 rollout (B=10)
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
            h2_rew = torch.tensor(quad["h2_rew"][h2i], dtype=torch.float32, device=device)
            h2_ev = F.binary_cross_entropy_with_logits(r_out["steps"][-1]["calibrated_logit"].float(), h2_y)
            h2_val = F.smooth_l1_loss(r_out["value_trajectory"][:, -1].float(), h2_rew)
            loss_h2 = 0.5 * h2_state + 0.7 * h2_ev + 0.5 * h2_val

            # (4) Replay Stream 2: Spatial Visual V2.6b (B=16)
            vi = rng.choice(v_tr, size=16, replace=True)
            st_v = model.compute_loss(
                vis_patches_0=v_patches[v_es[vi]].to(device),
                vis_patches_1=v_patches[v_et[vi]].to(device),
                act_code=v_hunks[vi].to(device),
                act_hunk_mask=v_hmask[vi].to(device),
                topo=v_topo[vi].to(device),
                event_label=v_y[vi].to(device),
                event_modality="visual",
                apply_modality_dropout=False,
            )

            # (5) Replay Stream 3: Real 37k GitHub Code (B=48, 50/50 code=None prior alignment)
            ci = rng.choice(c_tr, size=48, replace=True)
            ce_b = c_emb[ci].to(device)
            st_c = model.compute_loss(
                code_0=None if iso_c else ce_b,
                act_code=ce_b,
                topo=c_topo[ci].to(device),
                event_label=c_y[ci].to(device),
                event_modality="code",
                compute_state_loss=False,
                apply_modality_dropout=False,
            )

            # (6) Replay Stream 4: Terminal BGE (B=32)
            bi = rng.choice(b_tr, size=32, replace=True)
            st_t = model.compute_loss(
                term_0=b_s0[bi].to(device),
                term_1=b_s1[bi].to(device),
                act_code=b_a_pad[bi].to(device),
                topo=b_topo_pad[bi].to(device),
                event_label=b_y[bi].to(device),
                event_modality="terminal",
                apply_modality_dropout=False,
            )

            total = (
                0.9 * st_oss["loss"]
                + 0.9 * st_q["loss"]
                + 0.5 * loss_h2
                + 0.8 * st_v["loss"]
                + 0.9 * st_c["loss"]
                + 0.6 * st_t["loss"]
            )
            if not torch.isfinite(total):
                raise RuntimeError(f"Non-finite loss at ep={ep+1} step={st_i+1}: {total.item()}")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

            ep_l["oss"].append(float(st_oss["loss"].item()))
            ep_l["quad"].append(float(st_q["loss"].item()))
            ep_l["h2"].append(float(loss_h2.item()))
            ep_l["vis"].append(float(st_v["loss"].item()))
            ep_l["code"].append(float(st_c["loss"].item()))
            ep_l["term"].append(float(st_t["loss"].item()))

        tau = model.update_ema(0.5 + 0.5 * (ep + 1) / epochs)
        if (ep + 1) in (1, 4, 8, epochs):
            print(
                f"  ep {ep+1:02d}/{epochs} | oss={np.mean(ep_l['oss']):.3f} quad={np.mean(ep_l['quad']):.3f} "
                f"h2={np.mean(ep_l['h2']):.3f} vis={np.mean(ep_l['vis']):.3f} "
                f"code={np.mean(ep_l['code']):.3f} term={np.mean(ep_l['term']):.3f} tau={tau:.4f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # 6. Train-only post-hoc temperature calibration (ZERO OOD peeking!)
    # ------------------------------------------------------------------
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

        v_cal_idx = v_tr[: min(400, len(v_tr))]
        v_tr_out = model.predict(
            vis_patches=v_patches[v_es[v_cal_idx]].to(device),
            act_code=v_hunks[v_cal_idx].to(device),
            act_hunk_mask=v_hmask[v_cal_idx].to(device),
            topo=v_topo[v_cal_idx].to(device),
            event_modality="visual",
        )
        c_cal_idx = c_tr[:2048]
        c_tr_out = model.predict(
            code=c_emb[c_cal_idx].to(device),
            act_code=c_emb[c_cal_idx].to(device),
            topo=c_topo[c_cal_idx].to(device),
            event_modality="code",
        )
        b_cal_idx = b_tr[:2048]
        b_tr_out = model.predict(
            term=b_s0[b_cal_idx].to(device),
            act_code=b_a_pad[b_cal_idx].to(device),
            topo=b_topo_pad[b_cal_idx].to(device),
            event_modality="terminal",
        )

    cal_temps = _calibrate_temperatures_on_train(
        model,
        {
            "dom": (dom_cal_logits, dom_cal_labels),
            "visual": (v_tr_out["event_logit"].detach(), v_y[v_cal_idx].to(device)),
            "code": (c_tr_out["event_logit"].detach(), c_y[c_cal_idx].to(device)),
            "terminal": (b_tr_out["event_logit"].detach(), b_y[b_cal_idx].to(device)),
        },
    )

    # ------------------------------------------------------------------
    # 7. Identical post-training audit & promotion gates
    # ------------------------------------------------------------------
    print("[V3.0b] Evaluating V3.0b after continual training ...", flush=True)
    v30b_after = _evaluate_model(model, **eval_kwargs)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if device.type == "cuda" else 0.0

    gates = {
        "gate_s4_oss_dom": bool(v30b_after["s4_oss_dom_13"]["roc_auc"] >= 0.93),
        "gate_s1_no_forget": bool(v30b_after["s1_sealed_11"]["acc"] >= 0.89),
        "gate_s5_quad": bool(v30b_after["s5_quad_h1"]["quad_all4_auc"] >= 0.98),
        "gate_s6_h2_plan": bool(
            v30b_after["s6_forward_h2"]["dom_safe_h2"] == "6/6"
            and v30b_after["s6_forward_h2"]["quad_all4_safe_h2"] == "6/6"
        ),
        "gate_vis_no_forget": bool(v30b_after["retention"]["visual_v26b_363_auc"] >= 0.99),
        "gate_reff_healthy": bool(v30b_after["retention"]["r_eff_raw"] >= 12.0),
        "gate_macro6_improved": bool(v30b_after["macro_6_plus_l1"] > v30_before["macro_6_plus_l1"]),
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
        "training": {
            "epochs": epochs,
            "steps_per_epoch": steps_per_epoch,
            "lr": 1.2e-4,
            "oss_dom_train_rows": len(oss_tr_rows),
            "oss_dom_train_apps": len(tr_apps),
            "oss_dom_ood_rows": len(oss_ood_rows),
            "oss_dom_ood_apps": len(ood_apps_s4),
            "app_overlap": 0,
        },
        "calibrated_temperatures": cal_temps,
        "v30_before": v30_before,
        "v30b_after": v30b_after,
        "tri_expert_l1_reference": {"macro_4_plus_l1": 0.8662, "macro_6_plus_l1": 0.9009, "s4_oss_dom_auc": 0.9686},
        "gates": gates,
        "gates_passed": f"{sum(gates.values())}/{len(gates)}",
    }

    model.save_checkpoint(OUT_CKPT, extra={"report": report, "parent": "code_jepa_v30_omni.pt"})
    _atomic_write_json(OUT_JSON, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
