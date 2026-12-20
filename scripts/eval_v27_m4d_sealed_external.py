"""V2.7 M4-D: Strictly Sealed External Multi-File Repo Benchmark & Guard Integration Audit.

Evaluates the newly wired production stack (`CodeJEPAV27c` clean core `UniXcoder + topo_24`
+ orthogonal L1 hard-contract gate `evaluate_orthogonal_l1_contract_gate`) across:
  1) **Real External Sealed GitHub Repos (`data/sealed_external/*`)**:
     Brand-new unseen repos with **0% overlap** with all 30 excluded repos in
     `docs/v27/sealed_manifest.json` (`simonw__sqlite-utils`, `tiangolo__typer`,
     `more-itertools__more-itertools`, `alpinejs__alpine`).
     Uses real git history (`forward` vs exact inverted `reverse_bug` pairs, zero commit
     message leakage, zero subject/SHA tags in model input!).
  2) **M4-C2 (24 unseen syntactically-valid subtle regressions)**: Verifies orthogonal L1
     hard gate closes `V2.7c`'s `destructive_op=0.00` blind spot without polluting the
     neural encoder!
  3) **M1 CF-120 (120 locked counterfactual pairs, 0% training leakage)**: Honest full audit
     of `v27c_clean_core` vs `orthogonal_l1` vs `v27c_plus_l1_gate`.

Saves (additive):
  - `docs/v27/m4d_sealed_external_report.json`
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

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

SEALED_DIR = REPO_ROOT / "data" / "sealed_external"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
V27B_CKPT = REPO_ROOT / "data" / "code_jepa_v27b.pt"
OUT_JSON = REPO_ROOT / "docs" / "v27" / "m4d_sealed_external_report.json"

_CODE_EXTS = (".py", ".js", ".ts", ".mjs", ".css", ".html")


def _invert_unified_diff(diff: str) -> str:
    """Exact line-level inverse of a unified diff (swaps `+` and `-` hunks, zero label leak)."""
    out: list[str] = []
    for ln in diff.splitlines():
        if ln.startswith(("--- ", "+++ ", "@@ ", "diff --git ", "index ")):
            out.append(ln)
        elif ln.startswith("+"):
            out.append("-" + ln[1:])
        elif ln.startswith("-"):
            out.append("+" + ln[1:])
        else:
            out.append(ln)
    return "\n".join(out)


def _harvest_sealed_pairs(max_per_repo: int = 25) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_info: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    if not SEALED_DIR.exists():
        return manifest_info, pairs

    for repo_dir in sorted(SEALED_DIR.iterdir()):
        if not (repo_dir / ".git").exists():
            continue
        head_sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
        ).strip()
        try:
            raw_log = subprocess.check_output(
                ["git", "-C", str(repo_dir), "log", "--no-merges", "-n", "40",
                 "--format=@@@COMMIT@@@%H", "-p", "--unified=2", "--",
                 "*.py", "*.js", "*.ts", "*.mjs", "*.html", "*.css"],
                text=True, encoding="utf-8", errors="replace", timeout=90,
            )
        except Exception:
            raw_log = ""

        repo_pairs = 0
        for chunk in raw_log.split("@@@COMMIT@@@"):
            if repo_pairs >= max_per_repo or not chunk.strip():
                continue
            parts = chunk.splitlines()
            sha = parts[0].strip()
            diff = "\n".join(parts[1:]).strip()
            if not diff or len(diff) < 80 or len(diff) > 12000:
                continue
            # Keep only code-bearing diffs with real added/removed lines (ignore trivial doc tweaks)
            n_add = sum(1 for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
            n_rem = sum(1 for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))
            if n_add == 0 or n_rem == 0 or (n_add + n_rem) < 4:
                continue
            inv = _invert_unified_diff(diff)
            pairs.append({
                "repo": repo_dir.name,
                "sha": sha[:12],
                "n_files": diff.count("diff --git "),
                "fwd": diff,
                "rev": inv,
            })
            repo_pairs += 1

        manifest_info.append({
            "repo": repo_dir.name,
            "head_sha": head_sha,
            "harvested_pairs": repo_pairs,
        })
    return manifest_info, pairs


def _score_clean(
    model: CodeJEPAV27,
    embs: np.ndarray,
    topos: np.ndarray,
    device: torch.device,
    *,
    use_code_head: bool,
) -> np.ndarray:
    zero_ct = torch.zeros((len(embs), CONTRACT_ACTION_DIM), dtype=torch.float32, device=device)
    ev_mod = "code" if (use_code_head and model.cfg.use_code_event_head) else "terminal"
    out_arr = np.zeros(len(embs), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(embs), 128):
            sl = slice(i, min(i + 128, len(embs)))
            e_t = torch.tensor(embs[sl], device=device)
            t_t = torch.tensor(topos[sl], device=device)
            z_ct = zero_ct[: len(e_t)]
            o = model.predict(
                code=e_t if use_code_head else None,
                term=None if use_code_head else torch.zeros((len(e_t), model.cfg.term_dim), dtype=torch.float32, device=device),
                act_text=e_t,
                topo=t_t,
                contract=z_ct,
                event_modality=ev_mod,
            )
            out_arr[sl] = o["event_risk"].cpu().numpy()
    return out_arr


def _pair_acc(rg: np.ndarray, rb: np.ndarray) -> float:
    ws = [1.0 if rg[i] < rb[i] else (0.5 if abs(rg[i] - rb[i]) < 1e-7 else 0.0) for i in range(len(rg))]
    return round(float(np.mean(ws)), 4)


def _pair_auc(rg: np.ndarray, rb: np.ndarray) -> float:
    y = np.concatenate([np.zeros(len(rg)), np.ones(len(rb))])
    s = np.concatenate([rg, rb])
    return round(float(roc_auc_score(y, s)), 4)


def _combine_v27c_l1(neural: np.ndarray, l1_pen: np.ndarray) -> np.ndarray:
    """Exact production formula from `RTX4060GuardBundle.score_patch_v27c()`."""
    return np.minimum(1.0, np.maximum(neural, l1_pen))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_v27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_v27c = m_v27c.to(device).eval()
    m_v27b, _ = CodeJEPAV27.load_checkpoint(V27B_CKPT, map_location=device)
    m_v27b = m_v27b.to(device).eval()
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    # 1. Real External Sealed GitHub Repos (0% overlap with 30 excluded repos!)
    print("[M4-D1] Harvesting real commits from newly cloned external sealed repos ...", flush=True)
    repo_info, sealed_pairs = _harvest_sealed_pairs(max_per_repo=25)
    print(f"  Harvested {len(sealed_pairs)} real pairs across {len(repo_info)} sealed repos: {repo_info}", flush=True)

    f_diffs = [p["fwd"] for p in sealed_pairs]
    r_diffs = [p["rev"] for p in sealed_pairs]
    e_f = enc.encode_texts([d[:1600] for d in f_diffs], batch_size=32).astype(np.float32)
    e_r = enc.encode_texts([d[:1600] for d in r_diffs], batch_size=32).astype(np.float32)
    t_f = np.stack([extract_zero_truncation_diff_topology(d) for d in f_diffs]).astype(np.float32)
    t_r = np.stack([extract_zero_truncation_diff_topology(d) for d in r_diffs]).astype(np.float32)
    l1_f = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in f_diffs], dtype=np.float32)
    l1_r = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in r_diffs], dtype=np.float32)
    rl_f = np.asarray([_static_rule_diff_risk(d) for d in f_diffs], dtype=np.float32)
    rl_r = np.asarray([_static_rule_diff_risk(d) for d in r_diffs], dtype=np.float32)

    vb_f = _score_clean(m_v27b, e_f, t_f, device, use_code_head=False)
    vb_r = _score_clean(m_v27b, e_r, t_r, device, use_code_head=False)
    vc_f = _score_clean(m_v27c, e_f, t_f, device, use_code_head=True)
    vc_r = _score_clean(m_v27c, e_r, t_r, device, use_code_head=True)
    cb_f = _combine_v27c_l1(vc_f, l1_f)
    cb_r = _combine_v27c_l1(vc_r, l1_r)

    per_repo: dict[str, Any] = {}
    for info in repo_info:
        rn = info["repo"]
        idx = [i for i, p in enumerate(sealed_pairs) if p["repo"] == rn]
        if idx:
            per_repo[rn] = {
                "n_pairs": len(idx),
                "multi_file_pairs": sum(1 for i in idx if sealed_pairs[i]["n_files"] > 1),
                "static_rule_pair_acc": _pair_acc(rl_f[idx], rl_r[idx]),
                "v27b_pair_acc": _pair_acc(vb_f[idx], vb_r[idx]),
                "v27c_clean_pair_acc": _pair_acc(vc_f[idx], vc_r[idx]),
                "v27c_plus_l1_pair_acc": _pair_acc(cb_f[idx], cb_r[idx]),
                "v27c_clean_auc": _pair_auc(vc_f[idx], vc_r[idx]),
            }

    # 2. M4-C2: 24 unseen subtle regressions with orthogonal L1 gate!
    dg = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    eg = enc.encode_texts([d[:1600] for d in dg], batch_size=32).astype(np.float32)
    eb = enc.encode_texts([d[:1600] for d in db], batch_size=32).astype(np.float32)
    tg = np.stack([extract_zero_truncation_diff_topology(d) for d in dg]).astype(np.float32)
    tb = np.stack([extract_zero_truncation_diff_topology(d) for d in db]).astype(np.float32)
    lg = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dg], dtype=np.float32)
    lb = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db], dtype=np.float32)
    nc_g = _score_clean(m_v27c, eg, tg, device, use_code_head=True)
    nc_b = _score_clean(m_v27c, eb, tb, device, use_code_head=True)
    cc_g = _combine_v27c_l1(nc_g, lg)
    cc_b = _combine_v27c_l1(nc_b, lb)
    ws_c2 = [1.0 if cc_g[i] < cc_b[i] else (0.5 if abs(cc_g[i] - cc_b[i]) < 1e-7 else 0.0) for i in range(len(SUBTLE_PAIRS))]
    c2_by_cat: dict[str, list[float]] = {}
    for i, p in enumerate(SUBTLE_PAIRS):
        c2_by_cat.setdefault(p["cat"], []).append(ws_c2[i])

    # 3. M1 CF-120: 120 locked counterfactual pairs (0% leak) with orthogonal L1 gate!
    m1_items = _load_m1_pairs_cached(enc)
    m1_ea = np.stack([x["ea"] for x in m1_items]).astype(np.float32)
    m1_eb = np.stack([x["eb"] for x in m1_items]).astype(np.float32)
    m1_ta = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    m1_tb = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    m1_na = _score_clean(m_v27c, m1_ea, m1_ta, device, use_code_head=True)
    m1_nb = _score_clean(m_v27c, m1_eb, m1_tb, device, use_code_head=True)
    # Recompute exact L1 penalties directly from M1 jsonl diffs
    m1_path = REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl"
    by_pid: dict[str, dict[str, str]] = {}
    for ln in m1_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    m1_la = np.asarray([evaluate_orthogonal_l1_contract_gate(by_pid[x["pair_id"]]["A"])["l1_penalty"] for x in m1_items], dtype=np.float32)
    m1_lb = np.asarray([evaluate_orthogonal_l1_contract_gate(by_pid[x["pair_id"]]["B"])["l1_penalty"] for x in m1_items], dtype=np.float32)
    m1_ca = _combine_v27c_l1(m1_na, m1_la)
    m1_cb = _combine_v27c_l1(m1_nb, m1_lb)
    m1_by_cat: dict[str, list[float]] = {}
    m1_ws = []
    for i, x in enumerate(m1_items):
        w = 1.0 if m1_ca[i] < m1_cb[i] else (0.5 if abs(m1_ca[i] - m1_cb[i]) < 1e-7 else 0.0)
        m1_ws.append(w)
        m1_by_cat.setdefault(x["category"], []).append(w)

    del enc
    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "sealed_external_repos": repo_info,
        "m4d1_sealed_external_commits": {
            "n_pairs": len(sealed_pairs),
            "multi_file_pairs": sum(1 for p in sealed_pairs if p["n_files"] > 1),
            "persistence_pair_acc": 0.5,
            "static_rule_pair_acc": _pair_acc(rl_f, rl_r),
            "static_rule_auc": _pair_auc(rl_f, rl_r),
            "l1_gate_only_pair_acc": _pair_acc(l1_f, l1_r),
            "v27b_clean_pair_acc": _pair_acc(vb_f, vb_r),
            "v27b_clean_auc": _pair_auc(vb_f, vb_r),
            "v27c_clean_pair_acc": _pair_acc(vc_f, vc_r),
            "v27c_clean_auc": _pair_auc(vc_f, vc_r),
            "v27c_plus_l1_pair_acc": _pair_acc(cb_f, cb_r),
            "v27c_plus_l1_auc": _pair_auc(cb_f, cb_r),
            "per_repo": per_repo,
        },
        "m4c2_subtle_24pairs_with_orthogonal_l1": {
            "v27c_clean_acc": _pair_acc(nc_g, nc_b),
            "l1_gate_only_acc": _pair_acc(lg, lb),
            "v27c_plus_l1_acc": round(float(np.mean(ws_c2)), 4),
            "v27c_plus_l1_per_cat": {k: round(float(np.mean(v)), 4) for k, v in sorted(c2_by_cat.items())},
        },
        "m1_cf120_with_orthogonal_l1": {
            "v27c_clean_acc": _pair_acc(m1_na, m1_nb),
            "l1_gate_only_acc": _pair_acc(m1_la, m1_lb),
            "v27c_plus_l1_acc": round(float(np.mean(m1_ws)), 4),
            "v27c_plus_l1_per_cat": {k: round(float(np.mean(v)), 4) for k, v in sorted(m1_by_cat.items())},
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.7 M4-D SEALED EXTERNAL + ORTHOGONAL L1 SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
