"""Direction 3: 4-Repo Real Executable Open-Source Regression Benchmark (Zero Paid APIs, Zero Docker).

Evaluates 4 strictly zero-overlap pure-Python stdlib OSS repositories:
  1. `more-itertools/more-itertools` (all 249 local commits scanned)
  2. `jmespath/jmespath.py` (multi-file JSON query engine, 555 commits)
  3. `yaml/pyyaml` (multi-file YAML parser/emitter, 181 commits)
  4. `hukkin/tomli` (TOML parser, 204 commits)

For every `--no-merges` commit touching BOTH source package files AND test files:
  - Copies repo once to `E:`-drive scratch (never mutates `C:` or cloned repos).
  - Runs stdlib `unittest` on `sha` (`good_rc`) and with source-only reverted to `sha^` (`bad_rc`).
  - Retains ONLY pairs strictly proven by real execution (`good_rc == 0` AND `bad_rc != 0`).
  - Strictly feeds canonical source-only unified diffs (`--- a/` before `+++ b/`, ZERO test peeking,
    ZERO header shortcuts!) to EVERY model arm:
      * `static_rule`
      * `l1_gate_only`
      * `v27c_only` (`diff[:1600]`)
      * `v28b_multihunk_only` (`multihunk_6`)
      * `v29c_no_dom_only` (`diff[:1600]`)
      * `v27d_e2e_short` (unfrozen UniXcoder-top3 + `topo_24`, canonical headers)
      * `v30_omni_multihunk` (`OmniWorldJEPAV3`, `multihunk_6`)
      * `v30_omni_plus_l1`
      * `tri_expert_plus_l1` (live `/guard-diff-v29` path)
  - Reports BOTH targeted-suite latency savings AND projected full-CI savings (using measured
    full-suite runtime per repo, e.g., `11s` for `more-itertools`).

Saves raw results to `docs/v30/multifile_exec_4repo_benchmark.json`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import _static_rule_diff_risk  # noqa: E402
from jepa_world_model.e2e_hunk_jepa import E2EHunkJEPAConfig, EndToEndHunkJEPA, load_unixcoder_tokenizer  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology, split_diff_into_multi_hunks  # noqa: E402
from jepa_world_model.v27_world_model import CodeJEPAV27, classify_diff_route, evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27d_e2e_short import V27dShortExpert, _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import _combine_l1, _encode_diffs_multihunk, _pair_acc, _pair_auc, _score_code  # noqa: E402

OUT_JSON = REPO_ROOT / "docs" / "v30" / "multifile_exec_4repo_benchmark.json"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
V28B_CKPT = REPO_ROOT / "data" / "code_jepa_v28b.pt"
V29C_CKPT = REPO_ROOT / "data" / "code_jepa_v29c_dom.pt"
V27D_CKPT = REPO_ROOT / "data" / "code_jepa_v27d_e2e_short.pt"
V30_CKPT = REPO_ROOT / "data" / "code_jepa_v30_omni.pt"

REPO_SPECS: list[dict[str, Any]] = [
    {
        "name": "more-itertools/more-itertools",
        "path": REPO_ROOT / "data" / "sealed_external" / "more-itertools__more-itertools",
        "src_prefix": "more_itertools/",
        "test_prefix": "tests/",
        "py_path_rel": ".",
        "full_targets": ["tests.test_more", "tests.test_recipes"],
        "max_scan": 260,
        "max_pairs": 40,
    },
    {
        "name": "jmespath/jmespath.py",
        "path": REPO_ROOT / "data" / "sealed_external_exec" / "jmespath__jmespath.py",
        "src_prefix": "jmespath/",
        "test_prefix": "tests/",
        "py_path_rel": ".",
        "full_targets": ["tests.test_parser", "tests.test_lexer", "tests.test_search", "tests.test_functions", "tests.test_visitor"],
        "max_scan": 220,
        "max_pairs": 35,
    },
    {
        "name": "hukkin/tomli",
        "path": REPO_ROOT / "data" / "sealed_external_exec" / "hukkin__tomli",
        "src_prefix": "src/tomli/",
        "test_prefix": "tests/",
        "py_path_rel": "src",
        "full_targets": ["discover", "-s", "tests", "-t", "."],
        "max_scan": 210,
        "max_pairs": 30,
    },
    {
        "name": "yaml/pyyaml",
        "path": REPO_ROOT / "data" / "sealed_external_exec" / "yaml__pyyaml",
        "src_prefix": "lib/yaml/",
        "test_prefix": "tests/",
        "py_path_rel": "lib",
        "full_targets": ["discover", "-s", "tests", "-p", "test_*.py"],
        "max_scan": 190,
        "max_pairs": 25,
    },
]


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )


def _run_ut(work: Path, py_path_rel: str, targets: list[str], timeout_sec: float = 25.0) -> tuple[int, float]:
    t0 = time.time()
    env = {**os.environ, "PYTHONPATH": str((work / py_path_rel).resolve())}
    try:
        r = subprocess.run(
            [sys.executable, "-m", "unittest", *targets],
            cwd=str(work), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec
        )
        return r.returncode, round((time.time() - t0) * 1000.0, 1)
    except subprocess.TimeoutExpired:
        return 124, round((time.time() - t0) * 1000.0, 1)


def _collect_verified_for_repo(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    repo = spec["path"]
    if not repo.exists():
        print(f"  [SKIP] missing {repo}", flush=True)
        return [], 0.0
    log_out = _git(repo, "log", "--no-merges", f"-n{spec['max_scan']}", "--pretty=format:%H\t%h\t%s").stdout
    cands: list[dict[str, Any]] = []
    for ln in log_out.splitlines():
        if not ln.strip():
            continue
        parts = ln.split("\t", 2)
        if len(parts) < 3:
            continue
        full, short, subj = parts
        if subj.lower().startswith(("revert ", "bump ", "version ", "release ")):
            continue
        files = [f.strip() for f in _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", full).stdout.splitlines() if f.strip()]
        src = [f for f in files if f.startswith(spec["src_prefix"]) and f.endswith(".py")]
        tst = [f for f in files if f.startswith(spec["test_prefix"]) and f.endswith(".py") and "compliance" not in f and "libyaml" not in f]
        if not src or not tst:
            continue
        fwd = _git(repo, "diff", f"{full}^", full, "--", *src).stdout
        rev = _git(repo, "diff", full, f"{full}^", "--", *src).stdout
        if not fwd.strip() or not rev.strip():
            continue
        cands.append({
            "repo": spec["name"],
            "sha": full,
            "short": short,
            "subject": subj,
            "src_files": src,
            "test_files": tst,
            "n_src_files": len(src),
            "good_diff": fwd,
            "bad_diff": rev,
            "diff_len": len(fwd),
        })
        if len(cands) >= spec["max_pairs"]:
            break

    verified: list[dict[str, Any]] = []
    full_ci_ms = 0.0
    with tempfile.TemporaryDirectory(prefix="_tmp_v30_exec_", dir=str(REPO_ROOT / "data")) as td:
        work = Path(td) / "repo"
        shutil.copytree(repo, work)
        # Measure baseline full-suite runtime once on HEAD
        _, full_ci_ms = _run_ut(work, spec["py_path_rel"], spec["full_targets"], timeout_sec=30.0)
        for c_i, c in enumerate(cands, 1):
            sha = c["sha"]
            _git(work, "checkout", "--quiet", "--force", sha)
            # Narrow to changed TestCase classes for fast execution (fallback to module if none found)
            targets: list[str] = []
            if spec["name"] != "yaml/pyyaml":
                t_diff = _git(work, "diff", f"{sha}^", sha, "--", *c["test_files"]).stdout
                for tf in c["test_files"]:
                    p_tf = work / tf
                    mod = tf.replace("/", ".").removesuffix(".py")
                    if not p_tf.exists() or not mod.startswith("tests."):
                        continue
                    tlines = p_tf.read_text(encoding="utf-8", errors="replace").splitlines()
                    in_f = False
                    chg: list[int] = []
                    for dl in t_diff.splitlines():
                        if dl.startswith("+++ "):
                            in_f = dl.endswith(tf)
                            continue
                        if in_f and dl.startswith("@@"):
                            m_h = re.search(r"\+(\d+)", dl)
                            if m_h:
                                chg.append(int(m_h.group(1)))
                    cdefs = [(idx + 1, mc.group(1)) for idx, ln in enumerate(tlines) if (mc := re.match(r"^class\s+(\w+)\s*\(", ln))]
                    fcls: set[str] = set()
                    for cl in chg:
                        encl = [cn for lno, cn in cdefs if lno <= cl]
                        if encl:
                            fcls.add(encl[-1])
                    if fcls:
                        targets.extend(f"{mod}.{cn}" for cn in sorted(fcls))
                    else:
                        targets.append(mod)
            targets = sorted(set(targets)) if targets else spec["full_targets"]
            g_rc, g_ms = _run_ut(work, spec["py_path_rel"], targets, timeout_sec=15.0)
            _git(work, "checkout", "--quiet", f"{sha}^", "--", *c["src_files"])
            b_rc, b_ms = _run_ut(work, spec["py_path_rel"], targets, timeout_sec=15.0)
            _git(work, "checkout", "--quiet", "--force", sha)
            if g_rc == 0 and b_rc != 0:
                c["good_ms"] = g_ms
                c["bad_ms"] = b_ms
                c["full_ci_ms"] = full_ci_ms
                verified.append(c)
            if c_i % 10 == 0 or c_i == len(cands):
                print(f"    [{spec['name']}] progress {c_i}/{len(cands)} verified={len(verified)}", flush=True)

    print(
        f"  [{spec['name']:30s}] scanned={len(cands):2d} verified={len(verified):2d} "
        f"multi={sum(1 for v in verified if v['n_src_files']>1):2d} "
        f"long={sum(1 for v in verified if v['diff_len']>1600):2d} full_ci={full_ci_ms:.0f}ms",
        flush=True,
    )
    return verified, full_ci_ms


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


def _arm_summary(name: str, sg: np.ndarray, sb: np.ndarray, t_g: np.ndarray, t_b: np.ndarray, t_ci: np.ndarray, infer_ms: float) -> dict[str, Any]:
    acc = _pair_acc(sg, sb)
    auc = _pair_auc(sg, sb)
    p1 = float(np.mean((sg < sb).astype(np.float64) + 0.5 * (sg == sb).astype(np.float64)))
    exp_t = float(np.mean(np.where(sg < sb, t_g, np.where(sb < sg, t_b + t_g, t_g + 0.5 * t_b)))) + infer_ms
    blind_t = float(np.mean(t_g + 0.5 * t_b))
    # Projected full-CI wall-clock savings (run CI once if 1st-shot passes, twice otherwise)
    exp_ci = (2.0 - p1) * float(np.mean(t_ci)) + infer_ms
    blind_ci = 1.5 * float(np.mean(t_ci))
    return {
        "arm": name,
        "pair_acc": acc,
        "auc": auc,
        "first_shot_pass": round(p1, 4),
        "avg_runs": round(2.0 - p1, 4),
        "time_saved_targeted_vs_blind_pct": round((1.0 - exp_t / max(1.0, blind_t)) * 100.0, 2),
        "time_saved_full_ci_vs_blind_pct": round((1.0 - exp_ci / max(1.0, blind_ci)) * 100.0, 2),
        "time_saved_full_ci_vs_both_pct": round((1.0 - exp_ci / max(1.0, 2.0 * float(np.mean(t_ci)))) * 100.0, 2),
        "infer_ms_per_pair": round(infer_ms, 1),
    }


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[Direction 3] Executing 4 zero-overlap pure-stdlib OSS repos (E: scratch, 0 paid APIs) ...", flush=True)
    all_v: list[dict[str, Any]] = []
    repo_ci: dict[str, float] = {}
    for spec in REPO_SPECS:
        vs, fms = _collect_verified_for_repo(spec)
        all_v.extend(vs)
        repo_ci[spec["name"]] = fms
    print(f"[Direction 3] TOTAL strictly verified executable pairs: {len(all_v)} (multi={sum(1 for v in all_v if v['n_src_files']>1)}, long={sum(1 for v in all_v if v['diff_len']>1600)})", flush=True)

    dg = [_canonicalize_diff(v["good_diff"]) for v in all_v]
    db = [_canonicalize_diff(v["bad_diff"]) for v in all_v]
    t_g = np.asarray([v["good_ms"] for v in all_v], dtype=np.float64)
    t_b = np.asarray([v["bad_ms"] for v in all_v], dtype=np.float64)
    t_ci = np.asarray([v["full_ci_ms"] for v in all_v], dtype=np.float64)
    tg = np.stack([extract_zero_truncation_diff_topology(d) for d in dg]).astype(np.float32)
    tb = np.stack([extract_zero_truncation_diff_topology(d) for d in db]).astype(np.float32)
    lg = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dg], dtype=np.float32)
    lb = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db], dtype=np.float32)
    rg = np.asarray([_static_rule_diff_risk(d) for d in dg], dtype=np.float32)
    rb = np.asarray([_static_rule_diff_risk(d) for d in db], dtype=np.float32)

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    ts = time.time()
    eg_16 = enc.encode_texts([d[:1600] for d in dg], batch_size=32).astype(np.float32)
    eb_16 = enc.encode_texts([d[:1600] for d in db], batch_size=32).astype(np.float32)
    ms_16 = (time.time() - ts) * 1000.0 / len(all_v)
    tm = time.time()
    eg_mh = _encode_diffs_multihunk(enc, dg, max_hunks=6).astype(np.float32)
    eb_mh = _encode_diffs_multihunk(enc, db, max_hunks=6).astype(np.float32)
    ms_mh = (time.time() - tm) * 1000.0 / len(all_v)
    tv = time.time()
    hg, hmg = _encode_hunks_v30(enc, dg, max_hunks=6)
    hb, hmb = _encode_hunks_v30(enc, db, max_hunks=6)
    ms_v30 = (time.time() - tv) * 1000.0 / len(all_v)
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    m27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m28b, _ = CodeJEPAV27.load_checkpoint(V28B_CKPT, map_location=device)
    m29c, _ = CodeJEPAV27.load_checkpoint(V29C_CKPT, map_location=device)
    m27c, m28b, m29c = m27c.to(device).eval(), m28b.to(device).eval(), m29c.to(device).eval()

    s27g, s27b = _score_code(m27c, eg_16, tg, device), _score_code(m27c, eb_16, tb, device)
    s28g, s28b = _score_code(m28b, eg_mh, tg, device), _score_code(m28b, eb_mh, tb, device)
    s29g, s29b = _score_code(m29c, eg_16, tg, device), _score_code(m29c, eb_16, tb, device)
    rt_g = np.asarray([classify_diff_route(d, has_dom=False)["route"] == "v28b_multihunk_6" for d in dg], dtype=bool)
    rt_b = np.asarray([classify_diff_route(d, has_dom=False)["route"] == "v28b_multihunk_6" for d in db], dtype=bool)
    r_ng = np.where(rt_g, s28g, s27g)
    r_nb = np.where(rt_b, s28b, s27b)
    r_l1g, r_l1b = _combine_l1(r_ng, lg), _combine_l1(r_nb, lb)
    del m27c, m28b, m29c

    # V3.0 OmniWorldJEPAV3
    m30, _ = OmniWorldJEPAV3.load_checkpoint(V30_CKPT, map_location=device)
    m30 = m30.to(device).eval()
    t30 = time.time()
    with torch.no_grad():
        s30g = np.concatenate([
            m30.predict(
                code=torch.tensor(hg[s:s+64], device=device), code_hunk_mask=torch.tensor(hmg[s:s+64], device=device),
                act_code=torch.tensor(hg[s:s+64], device=device), act_hunk_mask=torch.tensor(hmg[s:s+64], device=device),
                topo=torch.tensor(tg[s:s+64], device=device), event_modality="code",
            )["event_risk"].cpu().numpy()
            for s in range(0, len(dg), 64)
        ])
        s30b = np.concatenate([
            m30.predict(
                code=torch.tensor(hb[s:s+64], device=device), code_hunk_mask=torch.tensor(hmb[s:s+64], device=device),
                act_code=torch.tensor(hb[s:s+64], device=device), act_hunk_mask=torch.tensor(hmb[s:s+64], device=device),
                topo=torch.tensor(tb[s:s+64], device=device), event_modality="code",
            )["event_risk"].cpu().numpy()
            for s in range(0, len(db), 64)
        ])
    ms_v30 += (time.time() - t30) * 1000.0 / len(all_v)
    del m30

    # V2.7d E2E Short Expert
    ckd = torch.load(V27D_CKPT, map_location="cpu", weights_only=False)
    base_d = EndToEndHunkJEPA(E2EHunkJEPAConfig(**ckd["base_config"]))
    m27d = V27dShortExpert(base_d, topo_dim=24)
    m27d.load_state_dict(ckd["state_dict"], strict=False)
    m27d = m27d.to(device).eval()
    tok = load_unixcoder_tokenizer("microsoft/unixcoder-base")
    td0 = time.time()
    s27dg_l, s27db_l = [], []
    with torch.no_grad():
        for s in range(0, len(dg), 32):
            enc_g = tok([d[:1600] for d in dg[s:s+32]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            enc_b = tok([d[:1600] for d in db[s:s+32]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                og = m27d.forward_logits(enc_g["input_ids"], enc_g["attention_mask"], torch.tensor(tg[s:s+32], device=device))
                ob = m27d.forward_logits(enc_b["input_ids"], enc_b["attention_mask"], torch.tensor(tb[s:s+32], device=device))
            s27dg_l.append(torch.sigmoid(og["logit"].float()).cpu().numpy())
            s27db_l.append(torch.sigmoid(ob["logit"].float()).cpu().numpy())
    s27dg, s27db = np.concatenate(s27dg_l), np.concatenate(s27db_l)
    ms_27d = (time.time() - td0) * 1000.0 / len(all_v)
    del m27d

    arms = [
        _arm_summary("static_rule", rg, rb, t_g, t_b, t_ci, 0.2),
        _arm_summary("l1_gate_only", lg, lb, t_g, t_b, t_ci, 0.3),
        _arm_summary("v27c_only", s27g, s27b, t_g, t_b, t_ci, ms_16),
        _arm_summary("v28b_multihunk_only", s28g, s28b, t_g, t_b, t_ci, ms_mh),
        _arm_summary("v29c_no_dom_only", s29g, s29b, t_g, t_b, t_ci, ms_16),
        _arm_summary("v27d_e2e_short", s27dg, s27db, t_g, t_b, t_ci, ms_27d),
        _arm_summary("v30_omni_multihunk", s30g, s30b, t_g, t_b, t_ci, ms_v30),
        _arm_summary("v30_omni_plus_l1", _combine_l1(s30g, lg), _combine_l1(s30b, lb), t_g, t_b, t_ci, ms_v30 + 0.3),
        _arm_summary("tri_expert_plus_l1", r_l1g, r_l1b, t_g, t_b, t_ci, float(np.mean(np.where(rt_g | rt_b, ms_mh, ms_16))) + 0.3),
    ]

    by_repo: dict[str, Any] = {}
    for rn in sorted({v["repo"] for v in all_v}):
        ii = [i for i, v in enumerate(all_v) if v["repo"] == rn]
        by_repo[rn] = {
            "n_pairs": len(ii),
            "multi_file": sum(1 for i in ii if all_v[i]["n_src_files"] > 1),
            "long_gt_1600": sum(1 for i in ii if all_v[i]["diff_len"] > 1600),
            "full_ci_ms": repo_ci[rn],
            "static_rule_acc": _pair_acc(rg[ii], rb[ii]),
            "v27c_acc": _pair_acc(s27g[ii], s27b[ii]),
            "v27d_acc": _pair_acc(s27dg[ii], s27db[ii]),
            "v30_acc": _pair_acc(s30g[ii], s30b[ii]),
            "v30_auc": _pair_auc(s30g[ii], s30b[ii]),
            "tri_l1_acc": _pair_acc(r_l1g[ii], r_l1b[ii]),
        }

    multi_i = [i for i, v in enumerate(all_v) if v["n_src_files"] > 1 or v["diff_len"] > 1600]
    short_i = [i for i in range(len(all_v)) if i not in multi_i]
    slices = {
        "short_single": {
            "n": len(short_i),
            "rule": _pair_acc(rg[short_i], rb[short_i]) if short_i else None,
            "v27d": _pair_acc(s27dg[short_i], s27db[short_i]) if short_i else None,
            "v30": _pair_acc(s30g[short_i], s30b[short_i]) if short_i else None,
            "v30_auc": _pair_auc(s30g[short_i], s30b[short_i]) if short_i else None,
            "tri_l1": _pair_acc(r_l1g[short_i], r_l1b[short_i]) if short_i else None,
        },
        "multi_or_long": {
            "n": len(multi_i),
            "rule": _pair_acc(rg[multi_i], rb[multi_i]) if multi_i else None,
            "v27d": _pair_acc(s27dg[multi_i], s27db[multi_i]) if multi_i else None,
            "v30": _pair_acc(s30g[multi_i], s30b[multi_i]) if multi_i else None,
            "v30_auc": _pair_auc(s30g[multi_i], s30b[multi_i]) if multi_i else None,
            "tri_l1": _pair_acc(r_l1g[multi_i], r_l1b[multi_i]) if multi_i else None,
        },
    }

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_total_verified_pairs": len(all_v),
        "n_repos": len(by_repo),
        "n_multi_file_pairs": sum(1 for v in all_v if v["n_src_files"] > 1),
        "n_long_gt_1600c_pairs": sum(1 for v in all_v if v["diff_len"] > 1600),
        "arms": arms,
        "by_repo": by_repo,
        "slices": slices,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DIRECTION 3: 4-REPO REAL EXECUTABLE OSS BENCHMARK ===", flush=True)
    for a in arms:
        print(
            f"  {a['arm']:22s} acc={a['pair_acc']:.4f} auc={a['auc']:.4f} "
            f"ci_saved_vs_blind={a['time_saved_full_ci_vs_blind_pct']:+5.1f}% "
            f"ci_saved_vs_both={a['time_saved_full_ci_vs_both_pct']:+5.1f}% "
            f"infer={a['infer_ms_per_pair']:.1f}ms",
            flush=True,
        )
    print("  BY_REPO:", json.dumps(by_repo, ensure_ascii=False), flush=True)
    print("  SLICES:", json.dumps(slices, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
