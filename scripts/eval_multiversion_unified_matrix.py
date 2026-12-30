"""Unified Multi-Version Benchmark Matrix across the Code-JEPA / Omni-JEPA Lineage.

Evaluates 12 model arms strictly offline (RTX 4060, 0 browser renders, 0 paid APIs,
0% train/test overlap, canonicalized diff headers) across 6 locally cached OOD suites:
  1. Suite 1 (`sealed_11_repos`): 250 real commit pairs across 11 sealed external repos
  2. Suite 2 (`m4c2_subtle_24`): 24 subtle single-file regression pairs (`SUBTLE_PAIRS`)
  3. Suite 3 (`m1_cf120`): 120 paired counterfactual diffs (`m1_counterfactual_120pairs.jsonl`)
  4. Suite 4 (`real_oss_dom_13`): 104 OOD rows across 13 real OSS web apps with Edge CDP `dom_0`
  5. Suite 5 (`quad_modal_ood_h1`): 78 OOD H=1 rows across 6 unseen full-stack apps (4-modal)
  6. Suite 6 (`forward_h2_planning`): 6 unseen OOD apps × 4 candidates safe H=2 sequence planning

Also embeds the verified 43-pair pure-stdlib Python executable OSS benchmark summary from
`docs/v30/multifile_exec_4repo_benchmark.json` as a reference Suite 7.

Saves raw JSON atomically to `docs/v30/multiversion_unified_matrix.json`.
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
from sklearn.metrics import roc_auc_score

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import SUBTLE_PAIRS, _static_rule_diff_risk  # noqa: E402
from harvest_github_commits import _TEST_PATH_RE  # noqa: E402
from jepa_patch_guard import _parse_diff_meta, _strip_comment_camouflage  # noqa: E402
from jepa_world_model.e2e_hunk_jepa import E2EHunkJEPAConfig, EndToEndHunkJEPA, load_unixcoder_tokenizer  # noqa: E402
from jepa_world_model.omni_code_jepa import (  # noqa: E402
    OMNI_HEAD_NAMES,
    OmniCodeJEPAV4,
    compute_omni_numeric_features,
)
from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    extract_zero_truncation_diff_topology,
    split_diff_into_multi_hunks,
)
from jepa_world_model.terminal_features import TERMINAL_ACTION_DIM, TERMINAL_STATE_DIM  # noqa: E402
from jepa_world_model.torch_terminal_jepa import TerminalProjectStateJEPA  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CONTRACT_ACTION_DIM,
    CodeJEPAV27,
    apply_temperature_scaling,
    classify_diff_route,
    evaluate_orthogonal_l1_contract_gate,
)
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3, OmniWorldV3BeamPlanner  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v27d_e2e_short import V27dShortExpert, _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    V28_SEALED_JSONL,
    _combine_l1,
    _encode_diffs_multihunk,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
    _score_code,
)

# Checkpoints
V1_CKPT = REPO_ROOT / "data" / "code_jepa_unixcoder_21M_best.pt"
V4_CKPT = REPO_ROOT / "data" / "omni_code_jepa_v4_5head.pt"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
V27D_CKPT = REPO_ROOT / "data" / "code_jepa_v27d_e2e_short.pt"
V28B_CKPT = REPO_ROOT / "data" / "code_jepa_v28b.pt"
V29C_CKPT = REPO_ROOT / "data" / "code_jepa_v29c_dom.pt"
V30_CKPT = REPO_ROOT / "data" / "code_jepa_v30_omni.pt"
V30C_CKPT = REPO_ROOT / "data" / "code_jepa_v30c_omni.pt"
V30D_CKPT = REPO_ROOT / "data" / "code_jepa_v30d_omni.pt"
V30E_CKPT = REPO_ROOT / "data" / "code_jepa_v30e_omni.pt"
V31_CKPT = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"
V32_CKPT = REPO_ROOT / "data" / "code_jepa_v32_omni.pt"
V33_CKPT = REPO_ROOT / "data" / "code_jepa_v33_omni.pt"
V34_CKPT = REPO_ROOT / "data" / "code_jepa_v34_omni.pt"
V35_CKPT = REPO_ROOT / "data" / "code_jepa_v35_omni.pt"


def _combine_l1_noisy_or(neural: np.ndarray, l1_pen: np.ndarray) -> np.ndarray:
    """V3.1 probabilistic Noisy-OR orthogonal L1 fusion (matches score_with_orthogonal_l1)."""
    n = np.clip(neural, 0.0, 1.0)
    l = np.clip(l1_pen, 0.0, 1.0)
    return np.clip(1.0 - (1.0 - n) * (1.0 - l), 0.0, 1.0)

# Datasets
M1_JSONL = REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl"
OSS_JSONL = REPO_ROOT / "data" / "v29c_real_oss_dom_corpus.jsonl"
QUAD_JSONL = REPO_ROOT / "data" / "v30_quad_modal_corpus.jsonl"
QUAD_NPZ = REPO_ROOT / "data" / "v30_quad_modal_cache.npz"
EXEC_43_JSON = REPO_ROOT / "docs" / "v30" / "multifile_exec_4repo_benchmark.json"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "multiversion_unified_matrix.json"

CAND_MUTS = (
    "clean_ui_border",
    "clean_add_badge",
    "bug_fe_css_clip_overflow",
    "bug_fe_drop_click_listener",
)
CLEAN_MUTS = {"clean_ui_border", "clean_add_badge"}
V4_RISK_HEADS = ("logic_regression", "security_vuln", "perf_resource", "breaking_api_infra")


def _count_diff_files(diff_text: str) -> int:
    txt = diff_text or ""
    git_hdrs = len(re.findall(r"^diff --git ", txt, flags=re.MULTILINE))
    if git_hdrs > 0:
        return git_hdrs
    return len(re.findall(r"^--- (?:a/|/dev/null)", txt, flags=re.MULTILINE))


def _validate_quad_cache(quad: Any, h1_rows: list[dict[str, Any]]) -> None:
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
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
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


def _encode_hunks_v30(enc: FrozenCodeEncoder, diffs: list[str], max_hunks: int = 6) -> tuple[np.ndarray, np.ndarray]:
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


def _build_v1_v4_inputs(diffs: list[str]) -> dict[str, Any]:
    t_befores: list[str] = []
    t_acts: list[str] = []
    a_nums: list[np.ndarray] = []
    num20s: list[np.ndarray] = []
    for d in diffs:
        eff_diff, _, _, _ = _strip_comment_camouflage(d)
        lang, files, _, _, nf = _parse_diff_meta(eff_diff)
        files_s = ", ".join(files[:5])
        t_befores.append(f"{lang} | {files_s} | before")
        t_acts.append(f"{lang} | {files_s}\n{eff_diff[:1500]}")
        has_test = any(_TEST_PATH_RE.search(f) for f in files)
        an = np.zeros((1, TERMINAL_ACTION_DIM), dtype=np.float32)
        an[0, :16] = np.asarray(nf[:16], dtype=np.float32)
        an[0, 16] = 1.0 if has_test else 0.0
        a_nums.append(an)
        num20s.append(compute_omni_numeric_features(nf, eff_diff, files, has_test).astype(np.float32))
    return {
        "t_before": t_befores,
        "t_act": t_acts,
        "a_num": np.stack(a_nums, axis=0),  # (N, 1, TERMINAL_ACTION_DIM)
        "num20": np.stack(num20s, axis=0),  # (N, 20)
    }


def _score_v1(
    model: TerminalProjectStateJEPA,
    eb: np.ndarray,
    ea: np.ndarray,
    a_num: np.ndarray,
    device: torch.device,
    bs: int = 64,
) -> np.ndarray:
    out_all: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(ea), bs):
            e = s + bs
            n = len(ea[s:e])
            bs_sem = torch.tensor(eb[s:e], dtype=torch.float32, device=device).unsqueeze(1)
            ba_sem = torch.tensor(ea[s:e], dtype=torch.float32, device=device).unsqueeze(1)
            bs_num = torch.zeros((n, 1, TERMINAL_STATE_DIM), dtype=torch.float32, device=device)
            ba_num = torch.tensor(a_num[s:e], dtype=torch.float32, device=device)
            logits = model.forward_sequence(bs_sem, bs_num, ba_sem, ba_num)["step_logits"][:, -1]
            out_all.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out_all).astype(np.float32)


def _score_v4(
    model: OmniCodeJEPAV4,
    ea: np.ndarray,
    num20: np.ndarray,
    device: torch.device,
    bs: int = 64,
) -> np.ndarray:
    risk_idx = [OMNI_HEAD_NAMES.index(h) for h in V4_RISK_HEADS]
    out_all: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(ea), bs):
            e = s + bs
            em = torch.tensor(ea[s:e], dtype=torch.float32, device=device)
            nm = torch.tensor(num20[s:e], dtype=torch.float32, device=device)
            probs = torch.sigmoid(model(em, nm)["logits"]).cpu().numpy()
            out_all.append(probs[:, risk_idx].max(axis=1))
    return np.concatenate(out_all).astype(np.float32)


def _score_v27_dom(
    model: CodeJEPAV27,
    emb: np.ndarray,
    topo: np.ndarray,
    dom16: np.ndarray,
    device: torch.device,
    *,
    temp: float = 1.0,
    bs: int = 64,
) -> np.ndarray:
    out_all: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(emb), bs):
            e = s + bs
            et = torch.tensor(emb[s:e], dtype=torch.float32, device=device)
            tt = torch.tensor(topo[s:e], dtype=torch.float32, device=device)
            dt = torch.tensor(dom16[s:e], dtype=torch.float32, device=device)
            ct = torch.zeros((len(emb[s:e]), CONTRACT_ACTION_DIM), dtype=torch.float32, device=device)
            r = model.predict(code=et, dom=dt, act_text=et, topo=tt, contract=ct, event_modality="code")["event_risk"]
            out_all.append(r.cpu().numpy())
    raw = np.concatenate(out_all).astype(np.float32)
    if temp != 1.0:
        return np.asarray([apply_temperature_scaling(float(x), temp) for x in raw], dtype=np.float32)
    return raw


def _score_v27d(
    model: V27dShortExpert,
    tok: Any,
    diffs: list[str],
    topo: np.ndarray,
    device: torch.device,
    bs: int = 32,
) -> np.ndarray:
    out_all: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(diffs), bs):
            e = s + bs
            enc_b = tok(
                [d[:1600] for d in diffs[s:e]],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            tp = torch.tensor(topo[s:e], dtype=torch.float32, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model.forward_logits(enc_b["input_ids"], enc_b["attention_mask"], tp)["logit"]
            out_all.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out_all).astype(np.float32)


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


def _pad_dom_to_20(dom: np.ndarray) -> np.ndarray:
    if dom.shape[1] >= 20:
        return dom[:, :20].astype(np.float32)
    out = np.zeros((len(dom), 20), dtype=np.float32)
    out[:, : dom.shape[1]] = dom
    return out


def _greedy_h2_safe(risks_by_app: dict[str, np.ndarray], app_names: list[str]) -> dict[str, Any]:
    wins = 0
    for app in app_names:
        r = risks_by_app[app]
        picks = [CAND_MUTS[i] for i in np.argsort(r)[:2]]
        if all(p in CLEAN_MUTS for p in picks):
            wins += 1
    return {"safe_h2": wins, "n_apps": len(app_names), "safe_h2_rate": round(wins / len(app_names), 4)}


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------
    # 1. Load all 6 OOD suites (canonicalized diffs, zero header leaks)
    # ------------------------------------------------------------------
    print("[Matrix] Loading 6 zero-overlap OOD suites ...", flush=True)
    sealed = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))
    s1_raw_f = [p["forward"] for p in sealed]
    s1_raw_r = [p["reverse_bug"] for p in sealed]
    s1_f = [_canonicalize_diff(d) for d in s1_raw_f]
    s1_r = [_canonicalize_diff(d) for d in s1_raw_r]
    s1_multi = [i for i, d in enumerate(s1_raw_f) if _count_diff_files(d) > 1]
    s1_long = [i for i, d in enumerate(s1_raw_f) if len(d) > 1600]

    s2_raw_g = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    s2_raw_b = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    s2_g = [_canonicalize_diff(d) for d in s2_raw_g]
    s2_b = [_canonicalize_diff(d) for d in s2_raw_b]

    oss_ood = [r for r in _load_jsonl(OSS_JSONL) if r["split"] == "ood"]
    s4_diffs = [_canonicalize_diff(r["diff"]) for r in oss_ood]
    s4_dom16 = np.asarray([r["dom_0"] for r in oss_ood], dtype=np.float32)
    s4_dom20 = _pad_dom_to_20(s4_dom16)
    s4_topo = np.asarray([r["topo_24"] for r in oss_ood], dtype=np.float32)
    s4_y = np.asarray([float(r["exec_fail"]) for r in oss_ood], dtype=np.float32)

    q_rows = [json.loads(ln) for ln in QUAD_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h1_rows = [r for r in q_rows if r["horizon"] == 1]
    h1_ood_idx = [i for i, r in enumerate(h1_rows) if r["split"] == "ood"]
    h1_ood_rows = [h1_rows[i] for i in h1_ood_idx]
    h1_idx_map = {(r["app"], r["mutation"]): i for i, r in enumerate(h1_rows)}
    ood_apps = sorted({r["app"] for r in h1_ood_rows})
    s5_diffs = [_canonicalize_diff(r["diff"]) for r in h1_ood_rows]
    s5_dom20 = np.asarray([r["dom_0"] for r in h1_ood_rows], dtype=np.float32)
    s5_dom16 = s5_dom20[:, :16].astype(np.float32)
    s5_topo = np.asarray([r["topo_24"] for r in h1_ood_rows], dtype=np.float32)
    s5_y = np.asarray([float(r["exec_fail"]) for r in h1_ood_rows], dtype=np.float32)
    quad = np.load(QUAD_NPZ, allow_pickle=False)
    _validate_quad_cache(quad, h1_rows)
    s5_code = quad["h1_code"][h1_ood_idx].astype(np.float32)
    s5_cmask = quad["h1_cmask"][h1_ood_idx].astype(bool)
    s5_t0 = quad["h1_t0"][h1_ood_idx].astype(np.float32)
    s5_v0 = quad["png_patches"][quad["h1_p0"][h1_ood_idx]].astype(np.float32)
    s5_pos_by_app = {
        app: [s5_idx for s5_idx, r in enumerate(h1_ood_rows) if r["app"] == app and r["mutation"] == m][0]
        for app in ood_apps
        for m in ()
    }
    s6_app_pos = {
        app: [next(k for k, r in enumerate(h1_ood_rows) if r["app"] == app and r["mutation"] == m) for m in CAND_MUTS]
        for app in ood_apps
    }
    del s5_pos_by_app

    # ------------------------------------------------------------------
    # 2. Batch-encode ALL embeddings with Frozen UniXcoder ONCE, then free
    # ------------------------------------------------------------------
    print("[Matrix] Encoding embeddings with frozen UniXcoder on", device, "...", flush=True)
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320, local_files_only=True)

    # Suite 3 needs enc alive
    m1_items = _load_m1_pairs_cached(enc)
    m1_by_pid: dict[str, dict[str, str]] = {}
    for ln in M1_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            m1_by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    s3_raw_a = [m1_by_pid[x["pair_id"]]["A"] for x in m1_items]
    s3_raw_b = [m1_by_pid[x["pair_id"]]["B"] for x in m1_items]
    s3_a = [_canonicalize_diff(d) for d in s3_raw_a]
    s3_b = [_canonicalize_diff(d) for d in s3_raw_b]
    raw_suite_diffs = {
        "s1_f": s1_raw_f,
        "s1_r": s1_raw_r,
        "s2_g": s2_raw_g,
        "s2_b": s2_raw_b,
        "s3_a": s3_raw_a,
        "s3_b": s3_raw_b,
    }

    # Build topology + L1 + static rules
    def _prep_struct(diffs: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tp = np.stack([extract_zero_truncation_diff_topology(d) for d in diffs]).astype(np.float32)
        l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in diffs], dtype=np.float32)
        sr = np.asarray([_static_rule_diff_risk(d) for d in diffs], dtype=np.float32)
        return tp, l1, sr

    s1_ft, s1_fl, s1_fs = _prep_struct(s1_f)
    s1_rt, s1_rl, s1_rs = _prep_struct(s1_r)
    s2_gt, s2_gl, s2_gs = _prep_struct(s2_g)
    s2_bt, s2_bl, s2_bs = _prep_struct(s2_b)
    s3_at = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    s3_bt = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    s3_al = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_a], dtype=np.float32)
    s3_bl = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_b], dtype=np.float32)
    s3_as = np.asarray([_static_rule_diff_risk(d) for d in s3_a], dtype=np.float32)
    s3_bs = np.asarray([_static_rule_diff_risk(d) for d in s3_b], dtype=np.float32)
    s4_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s4_diffs], dtype=np.float32)
    s4_sr = np.asarray([_static_rule_diff_risk(d) for d in s4_diffs], dtype=np.float32)
    s5_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s5_diffs], dtype=np.float32)
    s5_sr = np.asarray([_static_rule_diff_risk(d) for d in s5_diffs], dtype=np.float32)

    # Encode diffs: short[:1600], multihunk_6 mean, v30 hunk tensor, and V1/V4 meta texts
    suite_diffs = {
        "s1_f": s1_f,
        "s1_r": s1_r,
        "s2_g": s2_g,
        "s2_b": s2_b,
        "s3_a": s3_a,
        "s3_b": s3_b,
        "s4": s4_diffs,
        "s5": s5_diffs,
    }
    e16: dict[str, np.ndarray] = {}
    emh: dict[str, np.ndarray] = {}
    hv30: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    v14_raw: dict[str, dict[str, Any]] = {}
    v14_emb: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, dl in suite_diffs.items():
        e16[k] = enc.encode_texts([d[:1600] for d in dl], batch_size=64).astype(np.float32)
        emh[k] = _encode_diffs_multihunk(enc, dl, max_hunks=6).astype(np.float32)
        if k == "s5":
            hv30[k] = (s5_code, s5_cmask)
        else:
            hv30[k] = _encode_hunks_v30(enc, dl, max_hunks=6)
        meta = _build_v1_v4_inputs(dl)
        v14_raw[k] = meta
        eb = enc.encode_texts(meta["t_before"], batch_size=64).astype(np.float32)
        ea = enc.encode_texts(meta["t_act"], batch_size=64).astype(np.float32)
        v14_emb[k] = (eb, ea)

    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Raw risk dictionary: scores[arm][split_key] -> np.ndarray
    scores: dict[str, dict[str, np.ndarray]] = {
        "static_rule": {
            "s1_f": s1_fs, "s1_r": s1_rs,
            "s2_g": s2_gs, "s2_b": s2_bs,
            "s3_a": s3_as, "s3_b": s3_bs,
            "s4": s4_sr, "s5": s5_sr,
        }
    }

    # ------------------------------------------------------------------
    # 3. Score each model family one-by-one (keeps VRAM < 3 GB)
    # ------------------------------------------------------------------
    print("[Matrix] Scoring V1 (21M) ...", flush=True)
    m_v1, _ = TerminalProjectStateJEPA.load_checkpoint(V1_CKPT, map_location=device)
    m_v1 = m_v1.to(device).eval()
    scores["v1_21m"] = {
        k: _score_v1(m_v1, v14_emb[k][0], v14_emb[k][1], v14_raw[k]["a_num"], device)
        for k in suite_diffs
    }
    del m_v1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[Matrix] Scoring V4 (5-Head) ...", flush=True)
    m_v4, _ = OmniCodeJEPAV4.load_checkpoint(V4_CKPT, map_location=device)
    m_v4 = m_v4.to(device).eval()
    scores["v4_5head"] = {
        k: _score_v4(m_v4, v14_emb[k][1], v14_raw[k]["num20"], device)
        for k in suite_diffs
    }
    del m_v4
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[Matrix] Scoring V2.7c, V2.8b, V2.9c, and Tri-Expert+L1 ...", flush=True)
    m_v27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_v28b, _ = CodeJEPAV27.load_checkpoint(V28B_CKPT, map_location=device)
    m_v29c, extra_29c = CodeJEPAV27.load_checkpoint(V29C_CKPT, map_location=device)
    m_v27c, m_v28b, m_v29c = m_v27c.to(device).eval(), m_v28b.to(device).eval(), m_v29c.to(device).eval()
    temp_29c = float((extra_29c.get("dom_calibration") or {}).get("temperature", 2.5475))

    tp_map = {
        "s1_f": s1_ft, "s1_r": s1_rt,
        "s2_g": s2_gt, "s2_b": s2_bt,
        "s3_a": s3_at, "s3_b": s3_bt,
        "s4": s4_topo, "s5": s5_topo,
    }
    scores["v27c"] = {k: _score_code(m_v27c, e16[k], tp_map[k], device) for k in suite_diffs}
    scores["v28b_multihunk"] = {k: _score_code(m_v28b, emh[k], tp_map[k], device) for k in suite_diffs}
    scores["v29c_dom"] = {
        "s1_f": _score_code(m_v29c, e16["s1_f"], s1_ft, device),
        "s1_r": _score_code(m_v29c, e16["s1_r"], s1_rt, device),
        "s2_g": _score_code(m_v29c, e16["s2_g"], s2_gt, device),
        "s2_b": _score_code(m_v29c, e16["s2_b"], s2_bt, device),
        "s3_a": _score_code(m_v29c, e16["s3_a"], s3_at, device),
        "s3_b": _score_code(m_v29c, e16["s3_b"], s3_bt, device),
        "s4": _score_v27_dom(m_v29c, e16["s4"], s4_topo, s4_dom16, device, temp=temp_29c),
        "s5": _score_v27_dom(m_v29c, e16["s5"], s5_topo, s5_dom16, device, temp=temp_29c),
    }
    # Live Tri-Expert Router + L1
    l1_map = {
        "s1_f": s1_fl, "s1_r": s1_rl,
        "s2_g": s2_gl, "s2_b": s2_bl,
        "s3_a": s3_al, "s3_b": s3_bl,
        "s4": s4_l1, "s5": s5_l1,
    }
    tri: dict[str, np.ndarray] = {}
    for k in ("s1_f", "s1_r", "s2_g", "s2_b", "s3_a", "s3_b"):
        is_28 = np.asarray([classify_diff_route(d, has_dom=False)["route"] == "v28b_multihunk_6" for d in raw_suite_diffs[k]], dtype=bool)
        raw = np.where(is_28, scores["v28b_multihunk"][k], scores["v27c"][k])
        tri[k] = _combine_l1(raw, l1_map[k])
    tri["s4"] = _combine_l1(scores["v29c_dom"]["s4"], s4_l1)
    tri["s5"] = _combine_l1(scores["v29c_dom"]["s5"], s5_l1)
    scores["tri_expert_l1"] = tri
    del m_v27c, m_v28b, m_v29c
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[Matrix] Scoring V2.7d (E2E Unfrozen UniXcoder-top3 Short Expert) ...", flush=True)
    ckd = torch.load(V27D_CKPT, map_location="cpu", weights_only=True)
    if not isinstance(ckd, dict) or not isinstance(ckd.get("base_config"), dict) or not isinstance(ckd.get("state_dict"), dict):
        raise ValueError("Invalid V2.7d checkpoint schema")
    cfg_d = dict(ckd["base_config"])
    cfg_d["local_files_only"] = True
    base_d = EndToEndHunkJEPA(E2EHunkJEPAConfig(**cfg_d))
    m_v27d = V27dShortExpert(base_d, topo_dim=24)
    m_v27d.load_state_dict(ckd["state_dict"], strict=False)
    m_v27d = m_v27d.to(device).eval()
    tok = load_unixcoder_tokenizer("microsoft/unixcoder-base", local_files_only=True)
    scores["v27d_e2e_short"] = {
        k: _score_v27d(m_v27d, tok, suite_diffs[k], tp_map[k], device)
        for k in suite_diffs
    }
    del m_v27d, base_d, ckd
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _eval_v30_family(ckpt_path: Path, arm_key: str, arm_l1_key: str) -> tuple[dict[str, float], dict[str, Any]]:
        mdl, _ = OmniWorldJEPAV3.load_checkpoint(ckpt_path, map_location=device)
        mdl = mdl.to(device).eval()
        std_scores: dict[str, np.ndarray] = {}
        prior_scores: dict[str, np.ndarray] = {}
        for k in ("s1_f", "s1_r", "s2_g", "s2_b", "s3_a", "s3_b"):
            h, hm = hv30[k]
            std_scores[k] = _score_v30(mdl, h, hm, tp_map[k], device, use_code_state=True, event_modality="code")
            prior_scores[k] = _score_v30(mdl, h, hm, tp_map[k], device, use_code_state=False, event_modality="code")
        # Suite 4: 13 real OSS DOM (strictly code=None)
        std_scores["s4"] = _score_v30(mdl, hv30["s4"][0], hv30["s4"][1], s4_topo, device, use_code_state=False, dom=s4_dom20, event_modality="dom")
        # Suite 5: Primary = true 4-modal (dom_0 + vis_0 + term_0, code=None); record dom-only separately
        s5_dom_only = _score_v30(mdl, s5_code, s5_cmask, s5_topo, device, use_code_state=False, dom=s5_dom20, event_modality="dom")
        s5_quad_all4 = _score_v30(
            mdl, s5_code, s5_cmask, s5_topo, device,
            use_code_state=False, dom=s5_dom20, term=s5_t0, vis_patches=s5_v0, event_modality="dom",
        )
        std_scores["s5"] = s5_quad_all4
        scores[arm_key] = std_scores
        comb_fn = _combine_l1_noisy_or if arm_key in ("v31_omni", "v32_omni", "v33_omni", "v34_omni", "v35_omni") else _combine_l1
        scores[arm_l1_key] = {k: comb_fn(std_scores[k], l1_map[k]) for k in suite_diffs}

        # Suite 6: Separate ungated (use_l1_gate=False) vs gated (use_l1_gate=True) beam planning
        planner = OmniWorldV3BeamPlanner(mdl, device=device)
        wins = {"dom_nol1": 0, "q4_nol1": 0, "dom_l1": 0, "q4_l1": 0}
        for app in ood_apps:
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
            dom0_t = torch.tensor(np.asarray(c_rows[0]["dom_0"], dtype=np.float32))
            t0_t = torch.tensor(quad["h1_t0"][c_idxs[0]].astype(np.float32))
            v0_t = torch.tensor(quad["png_patches"][quad["h1_p0"][c_idxs[0]]].astype(np.float32))

            p_dom_n = planner.plan_beam(candidate_actions=cands, code_0=None, dom_0=dom0_t, horizon=2, beam_width=4, allow_repeat=False, top_k=4, event_modality="dom", use_l1_gate=False)
            p_q4_n = planner.plan_beam(candidate_actions=cands, code_0=None, dom_0=dom0_t, term_0=t0_t, vis_patches_0=v0_t, horizon=2, beam_width=4, allow_repeat=False, top_k=4, event_modality="dom", use_l1_gate=False)
            p_dom_l = planner.plan_beam(candidate_actions=cands, code_0=None, dom_0=dom0_t, horizon=2, beam_width=4, allow_repeat=False, top_k=4, event_modality="dom", use_l1_gate=True)
            p_q4_l = planner.plan_beam(candidate_actions=cands, code_0=None, dom_0=dom0_t, term_0=t0_t, vis_patches_0=v0_t, horizon=2, beam_width=4, allow_repeat=False, top_k=4, event_modality="dom", use_l1_gate=True)
            wins["dom_nol1"] += int(_is_valid_h2_clean_plan(p_dom_n))
            wins["q4_nol1"] += int(_is_valid_h2_clean_plan(p_q4_n))
            wins["dom_l1"] += int(_is_valid_h2_clean_plan(p_dom_l))
            wins["q4_l1"] += int(_is_valid_h2_clean_plan(p_q4_l))

        prior_stats = {
            "s1_sealed_11_acc": _pair_acc(prior_scores["s1_f"], prior_scores["s1_r"]),
            "s1_sealed_11_auc": _pair_auc(prior_scores["s1_f"], prior_scores["s1_r"]),
            "s2_m4c2_acc": _pair_acc(prior_scores["s2_g"], prior_scores["s2_b"]),
            "s2_m4c2_auc": _pair_auc(prior_scores["s2_g"], prior_scores["s2_b"]),
            "s3_m1_cf120_acc": _pair_acc(prior_scores["s3_a"], prior_scores["s3_b"]),
            "s3_m1_cf120_auc": _pair_auc(prior_scores["s3_a"], prior_scores["s3_b"]),
        }
        del mdl
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return prior_stats, {
            "s5_dom_only_auc": round(float(roc_auc_score(s5_y, s5_dom_only)), 4),
            "s5_dom_only_l1_auc": round(float(roc_auc_score(s5_y, _combine_l1(s5_dom_only, s5_l1))), 4),
            "wins": wins,
        }

    print("[Matrix] Scoring V3.0 (OmniWorldJEPAV3 base + Beam Planner) ...", flush=True)
    v30_prior_stats, v30_meta = _eval_v30_family(V30_CKPT, "v30_omni", "v30_omni_l1")

    print("[Matrix] Scoring V3.0c (Surgical DOM-Adapter + Beam Planner) ...", flush=True)
    v30c_prior_stats, v30c_meta = _eval_v30_family(V30C_CKPT, "v30c_omni", "v30c_omni_l1")

    has_v30d = V30D_CKPT.exists()
    v30d_prior_stats: dict[str, float] | None = None
    v30d_meta: dict[str, Any] | None = None
    if has_v30d:
        print("[Matrix] Scoring V3.0d (Surgical Terminal + Code Adapters + Beam Planner) ...", flush=True)
        v30d_prior_stats, v30d_meta = _eval_v30_family(V30D_CKPT, "v30d_omni", "v30d_omni_l1")

    has_v30e = V30E_CKPT.exists()
    v30e_prior_stats: dict[str, float] | None = None
    v30e_meta: dict[str, Any] | None = None
    if has_v30e:
        print("[Matrix] Scoring V3.0e (Surgical DOM FP-Fix Adapter + Beam Planner) ...", flush=True)
        v30e_prior_stats, v30e_meta = _eval_v30_family(V30E_CKPT, "v30e_omni", "v30e_omni_l1")

    has_v31 = V31_CKPT.exists()
    v31_prior_stats: dict[str, float] | None = None
    v31_meta: dict[str, Any] | None = None
    if has_v31:
        print("[Matrix] Scoring V3.1 (Surgical Code-Adapter + Noisy-OR L1 + Beam Planner) ...", flush=True)
        v31_prior_stats, v31_meta = _eval_v30_family(V31_CKPT, "v31_omni", "v31_omni_l1")

    has_v32 = V32_CKPT.exists()
    v32_prior_stats: dict[str, float] | None = None
    v32_meta: dict[str, Any] | None = None
    if has_v32:
        print("[Matrix] Scoring V3.2 (Context-Aware Code-Adapter + OOF Cal + Noisy-OR L1 + Beam Planner) ...", flush=True)
        v32_prior_stats, v32_meta = _eval_v30_family(V32_CKPT, "v32_omni", "v32_omni_l1")

    has_v33 = V33_CKPT.exists()
    v33_prior_stats: dict[str, float] | None = None
    v33_meta: dict[str, Any] | None = None
    if has_v33:
        print("[Matrix] Scoring V3.3 (Decoupled Python AST-24 + Context Adapter + Noisy-OR L1 + Beam Planner) ...", flush=True)
        v33_prior_stats, v33_meta = _eval_v30_family(V33_CKPT, "v33_omni", "v33_omni_l1")

    has_v34 = V34_CKPT.exists()
    v34_prior_stats: dict[str, float] | None = None
    v34_meta: dict[str, Any] | None = None
    if has_v34:
        print("[Matrix] Scoring V3.4 (Multi-File Delta-AST-48 + Context Adapter + Noisy-OR L1 + Beam Planner) ...", flush=True)
        v34_prior_stats, v34_meta = _eval_v30_family(V34_CKPT, "v34_omni", "v34_omni_l1")

    has_v35 = V35_CKPT.exists()
    v35_prior_stats: dict[str, float] | None = None
    v35_meta: dict[str, Any] | None = None
    if has_v35:
        print("[Matrix] Scoring V3.5 (Spec-Contract-24 + Multi-File Delta-AST-48 + Noisy-OR L1 + Beam Planner) ...", flush=True)
        v35_prior_stats, v35_meta = _eval_v30_family(V35_CKPT, "v35_omni", "v35_omni_l1")

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0

    # ------------------------------------------------------------------
    # 4. Aggregate unified matrix
    # ------------------------------------------------------------------
    arm_order = [
        "static_rule",
        "v1_21m",
        "v4_5head",
        "v27c",
        "v27d_e2e_short",
        "v28b_multihunk",
        "v29c_dom",
        "tri_expert_l1",
        "v30_omni",
        "v30_omni_l1",
        "v30c_omni",
        "v30c_omni_l1",
        *(["v30d_omni", "v30d_omni_l1"] if has_v30d else []),
        *(["v30e_omni", "v30e_omni_l1"] if has_v30e else []),
        *(["v31_omni", "v31_omni_l1"] if has_v31 else []),
        *(["v32_omni", "v32_omni_l1"] if has_v32 else []),
        *(["v33_omni", "v33_omni_l1"] if has_v33 else []),
        *(["v34_omni", "v34_omni_l1"] if has_v34 else []),
        *(["v35_omni", "v35_omni_l1"] if has_v35 else []),
    ]
    v3_meta_map = {
        "v30_omni": (v30_meta, False),
        "v30_omni_l1": (v30_meta, True),
        "v30c_omni": (v30c_meta, False),
        "v30c_omni_l1": (v30c_meta, True),
        **({"v30d_omni": (v30d_meta, False), "v30d_omni_l1": (v30d_meta, True)} if has_v30d and v30d_meta is not None else {}),
        **({"v30e_omni": (v30e_meta, False), "v30e_omni_l1": (v30e_meta, True)} if has_v30e and v30e_meta is not None else {}),
        **({"v31_omni": (v31_meta, False), "v31_omni_l1": (v31_meta, True)} if has_v31 and v31_meta is not None else {}),
        **({"v32_omni": (v32_meta, False), "v32_omni_l1": (v32_meta, True)} if has_v32 and v32_meta is not None else {}),
        **({"v33_omni": (v33_meta, False), "v33_omni_l1": (v33_meta, True)} if has_v33 and v33_meta is not None else {}),
        **({"v34_omni": (v34_meta, False), "v34_omni_l1": (v34_meta, True)} if has_v34 and v34_meta is not None else {}),
        **({"v35_omni": (v35_meta, False), "v35_omni_l1": (v35_meta, True)} if has_v35 and v35_meta is not None else {}),
    }
    matrix: list[dict[str, Any]] = []
    for arm in arm_order:
        sc = scores[arm]
        s1_acc = _pair_acc(sc["s1_f"], sc["s1_r"])
        s1_auc = _pair_auc(sc["s1_f"], sc["s1_r"])
        s1_m = _pair_acc(sc["s1_f"][s1_multi], sc["s1_r"][s1_multi])
        s1_l = _pair_acc(sc["s1_f"][s1_long], sc["s1_r"][s1_long])
        s2_acc = _pair_acc(sc["s2_g"], sc["s2_b"])
        s2_auc = _pair_auc(sc["s2_g"], sc["s2_b"])
        s3_acc = _pair_acc(sc["s3_a"], sc["s3_b"])
        s3_auc = _pair_auc(sc["s3_a"], sc["s3_b"])
        s4_auc = round(float(roc_auc_score(s4_y, sc["s4"])), 4)
        s4_acc = round(float(np.mean((sc["s4"] >= 0.5).astype(int) == s4_y.astype(int))), 4)
        s5_auc = round(float(roc_auc_score(s5_y, sc["s5"])), 4)

        if arm in v3_meta_map:
            meta, use_l1 = v3_meta_map[arm]
            w = meta["wins"]
            q_wins = w["q4_l1"] if use_l1 else w["q4_nol1"]
            d_wins = w["dom_l1"] if use_l1 else w["dom_nol1"]
            s6 = {
                "safe_h2": q_wins,
                "n_apps": len(ood_apps),
                "safe_h2_rate": round(q_wins / len(ood_apps), 4),
                "planner": "beam_mpc_h2_plus_l1" if use_l1 else "beam_mpc_h2_no_l1",
            }
            s5_extra = {
                "s5_dom_only_auc": meta["s5_dom_only_l1_auc"] if use_l1 else meta["s5_dom_only_auc"],
            }
            s6_extra = {
                "s6_dom_only_safe": f"{d_wins}/{len(ood_apps)}",
                "s6_dom_only_rate": round(d_wins / len(ood_apps), 4),
            }
        else:
            r_app = {app: sc["s5"][s6_app_pos[app]] for app in ood_apps}
            s6 = {**_greedy_h2_safe(r_app, ood_apps), "planner": "1step_greedy"}
            s5_extra = {}
            s6_extra = {}

        macro4 = round((s1_acc + s2_acc + s3_acc + s4_auc) / 4.0, 4)
        macro6 = round((s1_acc + s2_acc + s3_acc + s4_auc + s5_auc + s6["safe_h2_rate"]) / 6.0, 4)
        row: dict[str, Any] = {
            "arm": arm,
            "s1_sealed_11_acc": s1_acc,
            "s1_sealed_11_auc": s1_auc,
            "s1_multi_acc": s1_m,
            "s1_long_acc": s1_l,
            "s2_m4c2_acc": s2_acc,
            "s2_m4c2_auc": s2_auc,
            "s3_m1_cf120_acc": s3_acc,
            "s3_m1_cf120_auc": s3_auc,
            "s4_oss_dom13_auc": s4_auc,
            "s4_oss_dom13_acc05": s4_acc,
            "s5_quad_h1_auc": s5_auc,
            **s5_extra,
            "s6_h2_safe": f"{s6['safe_h2']}/{s6['n_apps']}",
            "s6_h2_safe_rate": s6["safe_h2_rate"],
            "s6_planner": s6["planner"],
            **s6_extra,
            "macro_4_code_plus_dom": macro4,
            "macro_6_overall": macro6,
        }
        matrix.append(row)

    # Reference Suite 7 (43-pair verified real executable Python stdlib benchmark)
    ref_s7: dict[str, Any] | None = None
    if EXEC_43_JSON.exists():
        raw_s7 = json.loads(EXEC_43_JSON.read_text(encoding="utf-8"))
        ref_s7 = {
            "n_total_verified_pairs": raw_s7.get("n_total_verified_pairs"),
            "n_repos": raw_s7.get("n_repos"),
            "n_multi_file_pairs": raw_s7.get("n_multi_file_pairs"),
            "n_long_gt_1600c_pairs": raw_s7.get("n_long_gt_1600c_pairs"),
            "arms": raw_s7.get("arms"),
            "slices": raw_s7.get("slices"),
        }

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(device),
        "peak_vram_mb": peak_vram_mb,
        "browser_renders_used": 0,
        "paid_api_calls": 0,
        "v29c_dom_temperature": temp_29c,
        "suite_sizes": {
            "s1_sealed_11_pairs": len(sealed),
            "s1_multi_file_pairs": len(s1_multi),
            "s1_long_gt1600_pairs": len(s1_long),
            "s2_m4c2_pairs": len(SUBTLE_PAIRS),
            "s3_m1_cf120_pairs": len(m1_items),
            "s4_oss_dom13_rows": len(oss_ood),
            "s5_quad_h1_rows": len(h1_ood_rows),
            "s6_h2_apps": len(ood_apps),
        },
        "matrix": matrix,
        "v30_code_only_state_isolated_prior": v30_prior_stats,
        "v30c_code_only_state_isolated_prior": v30c_prior_stats,
        **({"v30d_code_only_state_isolated_prior": v30d_prior_stats} if v30d_prior_stats is not None else {}),
        **({"v30e_code_only_state_isolated_prior": v30e_prior_stats} if v30e_prior_stats is not None else {}),
        **({"v31_code_only_state_isolated_prior": v31_prior_stats} if v31_prior_stats is not None else {}),
        **({"v32_code_only_state_isolated_prior": v32_prior_stats} if v32_prior_stats is not None else {}),
        **({"v33_code_only_state_isolated_prior": v33_prior_stats} if v33_prior_stats is not None else {}),
        **({"v34_code_only_state_isolated_prior": v34_prior_stats} if v34_prior_stats is not None else {}),
        **({"v35_code_only_state_isolated_prior": v35_prior_stats} if v35_prior_stats is not None else {}),
        "reference_suite7_exec_43pairs": ref_s7,
    }
    _atomic_write_json(OUT_JSON, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
