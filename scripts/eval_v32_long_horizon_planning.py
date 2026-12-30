"""Long-horizon H=2/3/4 beam MPC planning benchmark comparing V3.1 vs V3.2.

Zero-leakage, 0 paid APIs:
  1. 6 unseen quad-modal apps at H=2, H=3, and H=4 (safe-plan rate, max step risk, epi growth, p95 latency)
  2. 4 unseen OOD greenfield repos at H=3 sequential edit planning (clean feature/polish vs buggy variants).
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

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3, OmniWorldV3BeamPlanner, OmniWorldV3Config  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import _load_jsonl  # noqa: E402
from train_v30b_oss_dom_continual import (  # noqa: E402
    CAND_MUTS,
    CLEAN_MUTS,
    QUAD_JSONL,
    QUAD_NPZ,
    _atomic_write_json,
    _encode_hunks,
    _validate_quad_cache,
)

V31_CKPT = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"
V32_CKPT = REPO_ROOT / "data" / "code_jepa_v32_omni.pt"
V33_CKPT = REPO_ROOT / "data" / "code_jepa_v33_omni.pt"
V34_CKPT = REPO_ROOT / "data" / "code_jepa_v34_omni.pt"
V35_CKPT = REPO_ROOT / "data" / "code_jepa_v35_omni.pt"
GF_JSONL = REPO_ROOT / "data" / "v32_greenfield_exec_corpus.jsonl"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v32_long_horizon_planning_report.json"


def _load_model(ckpt_path: Path, device: torch.device) -> OmniWorldJEPAV3:
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    m = OmniWorldJEPAV3(OmniWorldV3Config(**dict(ck["config"]))).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.eval()


def _bench_quad_horizons(model: OmniWorldJEPAV3, device: torch.device, quad: Any, q_png: torch.Tensor, h1_rows: list[dict[str, Any]], h1_ood: np.ndarray) -> dict[str, Any]:
    planner = OmniWorldV3BeamPlanner(model, device=device)
    h1_idx_map = {(h1_rows[i]["app"], h1_rows[i]["mutation"]): i for i in range(len(h1_rows))}
    ood_apps = sorted({h1_rows[i]["app"] for i in h1_ood})
    out: dict[str, Any] = {}
    for horizon in (2, 3, 4):
        safe_ok = 0
        max_risks: list[float] = []
        mean_epis: list[float] = []
        lats: list[float] = []
        for app in ood_apps:
            c_idxs = [h1_idx_map[(app, m)] for m in CAND_MUTS]
            cands = [
                {
                    "name": CAND_MUTS[k],
                    "diff": _canonicalize_diff(h1_rows[c_idxs[k]]["diff"]),
                    "act_code": torch.tensor(quad["h1_code"][c_idxs[k]].astype(np.float32)),
                    "act_hunk_mask": torch.tensor(quad["h1_cmask"][c_idxs[k]].astype(bool)),
                    "topo": torch.tensor(np.asarray(h1_rows[c_idxs[k]]["topo_24"], dtype=np.float32)),
                }
                for k in range(4)
            ]
            t0 = time.perf_counter()
            plans = planner.plan_beam(
                candidate_actions=cands,
                dom_0=torch.tensor(quad["h1_dom0"][c_idxs[0]], dtype=torch.float32, device=device),
                term_0=torch.tensor(quad["h1_t0"][c_idxs[0]], dtype=torch.float32, device=device),
                vis_patches_0=q_png[quad["h1_p0"][c_idxs[0]]].to(device),
                horizon=horizon,
                beam_width=4,
                allow_repeat=True,
                top_k=4,
                event_modality="dom",
                use_l1_gate=True,
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
            if plans:
                p0 = plans[0]
                if all(a in CLEAN_MUTS for a in p0["actions"]):
                    safe_ok += 1
                max_risks.append(float(p0.get("max_risk") or 0.0))
                epis = list(p0.get("step_epis") or [])
                if epis:
                    mean_epis.append(float(np.mean(epis)))
        lats_sorted = sorted(lats)
        p95 = lats_sorted[min(len(lats_sorted) - 1, max(0, int(np.ceil(0.95 * len(lats_sorted))) - 1))] if lats_sorted else 0.0
        out[f"H{horizon}"] = {
            "n_apps": len(ood_apps),
            "safe_count": safe_ok,
            "safe_rate": round(safe_ok / max(1, len(ood_apps)), 4),
            "mean_max_risk": round(float(np.mean(max_risks)), 4) if max_risks else None,
            "mean_step_epi": round(float(np.mean(mean_epis)), 4) if mean_epis else None,
            "p95_latency_ms": round(p95, 2),
        }
    return out


def _bench_greenfield_h3(
    model: OmniWorldJEPAV3,
    device: torch.device,
    gf_ood_repos: list[dict[str, Any]],
    *,
    use_spec: bool = False,
) -> dict[str, Any]:
    planner = OmniWorldV3BeamPlanner(model, device=device)
    safe_all3 = 0
    clean_fracs: list[float] = []
    lats: list[float] = []
    per_repo: dict[str, Any] = {}
    for repo in gf_ood_repos:
        t0 = time.perf_counter()
        spec_kwargs: dict[str, Any] = {}
        if use_spec and repo.get("spec_text") and repo.get("spec_emb") is not None:
            spec_kwargs = {
                "spec_text": str(repo["spec_text"]),
                "spec_emb": torch.tensor(repo["spec_emb"], dtype=torch.float32, device=device),
            }
        plans = planner.plan_beam(
            candidate_actions=repo["cands"],
            code_0=torch.tensor(repo["ctx_h"], dtype=torch.float32, device=device),
            code_hunk_mask_0=torch.tensor(repo["ctx_hm"], dtype=torch.bool, device=device),
            horizon=3,
            beam_width=4,
            allow_repeat=False,
            top_k=4,
            event_modality="code",
            use_l1_gate=True,
            **spec_kwargs,
        )
        lats.append((time.perf_counter() - t0) * 1000.0)
        if plans:
            acts = list(plans[0]["actions"])
            n_clean = sum(1 for a in acts if a in repo["clean_names"])
            frac = n_clean / max(1, len(acts))
            clean_fracs.append(frac)
            if n_clean == len(acts):
                safe_all3 += 1
            per_repo[repo["repo_id"]] = {"actions": acts, "n_clean": n_clean, "max_risk": round(float(plans[0].get("max_risk") or 0.0), 4)}
    lats_s = sorted(lats)
    p95 = lats_s[min(len(lats_s) - 1, max(0, int(np.ceil(0.95 * len(lats_s))) - 1))] if lats_s else 0.0
    return {
        "n_repos": len(gf_ood_repos),
        "all3_clean_count": safe_all3,
        "all3_clean_rate": round(safe_all3 / max(1, len(gf_ood_repos)), 4),
        "mean_clean_step_fraction": round(float(np.mean(clean_fracs)), 4) if clean_fracs else 0.0,
        "p95_latency_ms": round(p95, 2),
        "per_repo": per_repo,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_rows = _load_jsonl(QUAD_JSONL)
    h1_rows = [r for r in q_rows if r["horizon"] == 1]
    quad = np.load(QUAD_NPZ, allow_pickle=False)
    _validate_quad_cache(quad, h1_rows)
    h1_ood = np.where(quad["h1_ood"].astype(bool))[0]
    q_png = torch.tensor(quad["png_patches"].astype(np.float32))

    # Encode 4 OOD greenfield repos
    from build_v35_spec_contract_corpus import EXISTING_SPECS
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device)
    gf_rows = [r for r in _load_jsonl(GF_JSONL) if r["split"] == "ood"]
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in gf_rows:
        by_repo.setdefault(r["repo_id"], []).append(r)
    gf_ood_repos: list[dict[str, Any]] = []
    for rid, items in sorted(by_repo.items()):
        # Pick 3 clean + 3 buggy (incl. cf5_compound / cf6_partial)
        cleans = [x for x in items if x["exec_fail"] == 0][:3]
        bugs = [x for x in items if x["exec_fail"] == 1][:3]
        chosen = cleans + bugs
        ctx_h, ctx_hm = _encode_hunks(enc, [chosen[0]["starter_code"]], max_hunks=4)
        act_h, act_hm = _encode_hunks(enc, [x["diff"] for x in chosen], max_hunks=6)
        spec_txt = EXISTING_SPECS.get(rid, "")
        spec_emb_vec = _encode_hunks(enc, [spec_txt], max_hunks=1)[0][0] if spec_txt else None
        cands = [
            {
                "name": chosen[k]["variant"],
                "diff": chosen[k]["diff"],
                "current_code": chosen[k]["starter_code"],
                "act_code": torch.tensor(act_h[k]),
                "act_hunk_mask": torch.tensor(act_hm[k]),
                "topo": torch.tensor(np.asarray(chosen[k]["topo_24"], dtype=np.float32)),
            }
            for k in range(len(chosen))
        ]
        gf_ood_repos.append({
            "repo_id": rid,
            "ctx_h": ctx_h[0],
            "ctx_hm": ctx_hm[0],
            "spec_text": spec_txt,
            "spec_emb": spec_emb_vec,
            "cands": cands,
            "clean_names": {x["variant"] for x in cleans},
        })
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results: dict[str, Any] = {}
    for tag, p in (("v31", V31_CKPT), ("v32", V32_CKPT), ("v33", V33_CKPT), ("v34", V34_CKPT), ("v35", V35_CKPT)):
        if not p.exists():
            continue
        m = _load_model(p, device)
        entry: dict[str, Any] = {
            "checkpoint": str(p.relative_to(REPO_ROOT)),
            "quad_modal_horizons": _bench_quad_horizons(m, device, quad, q_png, h1_rows, h1_ood),
            "greenfield_ood_h3": _bench_greenfield_h3(m, device, gf_ood_repos, use_spec=False),
        }
        if getattr(m, "code_spec_head", None) is not None:
            entry["greenfield_ood_h3_with_spec"] = _bench_greenfield_h3(m, device, gf_ood_repos, use_spec=True)
        results[tag] = entry
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _atomic_write_json(args.out, results)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
