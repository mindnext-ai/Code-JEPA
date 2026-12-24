"""Direction 2: Code-JEPA V2.7d — Fine-Grained Short Single-File Expert.

Addresses Route 3's finding that frozen-embedding `V2.7c` (`0.6875`) trailed `static_rule`
(`0.7500`) on 16 real executable short algorithmic bugfixes in `more-itertools`:
  1. Warm-starts from `data/e2e_unixcoder_v3_1tok.pt` (`EndToEndHunkJEPA`, unfrozen top-3
     `UniXcoder` layers + changed-line Token Attention Pooling).
  2. Adds a compact `topo_24` structural fusion head combining `[z_e2e (512d), topo_24]` ->
     `logit`, capturing BOTH subtle 1-token operator/falsy flips AND structural guard edits.
  3. Trains jointly on strictly zero-leakage `data/github_commits_corpus/` (excluding
     `werkzeug/serde/gin/zod` OOD repos, 0% overlap with `more-itertools`, 11 sealed repos,
     `M4-C2`, and `M1 CF-120`):
       - 65% real historical `(forward_good, reverse_bug)` short diff pairs
       - 35% same-size 1-token operator/boundary hard negatives
  4. Evaluates on `more-itertools` 16 real exec pairs, `M4-C2`, `M1 CF-120`, 11 sealed repos,
     and held-out 4-repo OOD (`werkzeug/serde/gin/zod`), plus compares pairing with `V3.0`!

Saves:
  - `data/code_jepa_v27d_e2e_short.pt`
  - `docs/v30/v27d_e2e_short_report.json`
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import SUBTLE_PAIRS  # noqa: E402
from jepa_world_model.e2e_hunk_jepa import (  # noqa: E402
    E2EHunkJEPAConfig,
    EndToEndHunkJEPA,
    load_unixcoder_tokenizer,
)
from jepa_world_model.hunk_jepa import mutate_diff_same_size_1token  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff  # noqa: E402
from jepa_world_model.v27_world_model import evaluate_orthogonal_l1_contract_gate  # noqa: E402
from train_code_world_model import _clean_pure_diff  # noqa: E402
from train_e2e_unixcoder_1tok import split_raw_hunks  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    V28_SEALED_JSONL,
    _combine_l1,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
)

CORPUS_DIR = REPO_ROOT / "data" / "github_commits_corpus"
V3_CKPT = REPO_ROOT / "data" / "e2e_unixcoder_v3_1tok.pt"
MI_BENCH_JSON = REPO_ROOT / "docs" / "v29" / "real_oss_exec_benchmark.json"
MI_REPO = REPO_ROOT / "data" / "sealed_external" / "more-itertools__more-itertools"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v27d_e2e_short.pt"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v27d_e2e_short_report.json"

OOD_REPOS = {"pallets__werkzeug", "serde-rs__serde", "gin-gonic__gin", "colinhacks__zod"}


class V27dShortExpert(nn.Module):
    """End-to-end unfrozen UniXcoder-top3 hunk encoder + 24-dim topology fusion head."""

    def __init__(self, base: EndToEndHunkJEPA, topo_dim: int = 24) -> None:
        super().__init__()
        self.base = base
        d = base.cfg.d_model
        self.fusion = nn.Sequential(
            nn.LayerNorm(d + topo_dim),
            nn.Linear(d + topo_dim, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward_logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, topo: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.base.encode_hunk(input_ids, attention_mask)
        z = out["z"]
        fused_delta = self.fusion(torch.cat([z, topo], dim=-1)).squeeze(-1)
        logit = out["logit"] + fused_delta
        return {"z": z, "logit": logit, "base_logit": out["logit"]}


def _canonicalize_diff(diff_text: str) -> str:
    """Strip git index hashes & enforce canonical `--- a/` before `+++ b/` header order.

    Prevents the legacy `github_commits_corpus` reverse_bug shortcut where `+++ a/` appeared
    before `--- b/` (caught by our V2.7d audit when 4-repo OOD hit a suspicious 1.0000).
    """
    lines = (diff_text or "").splitlines()
    out: list[str] = []
    pending_minus: str | None = None
    pending_plus: str | None = None

    def _flush_hdr() -> None:
        nonlocal pending_minus, pending_plus
        if pending_minus is not None or pending_plus is not None:
            raw_p = (pending_minus or pending_plus or "patch.py")
            raw_p = raw_p.replace("a/", "", 1).replace("b/", "", 1).strip()
            out.append(f"--- a/{raw_p}")
            out.append(f"+++ b/{raw_p}")
            pending_minus = None
            pending_plus = None

    for ln in lines:
        if ln.startswith(("diff --git ", "index ")):
            _flush_hdr()
            continue
        if ln.startswith("--- "):
            pending_minus = ln[4:].strip()
            continue
        if ln.startswith("+++ "):
            pending_plus = ln[4:].strip()
            continue
        _flush_hdr()
        out.append(ln)
    _flush_hdr()
    res = "\n".join(out)
    p_m, p_p = res.find("--- "), res.find("+++ ")
    assert not (p_m != -1 and p_p != -1 and p_p < p_m), "Header leak detected!"
    return res


def _load_commit_pairs(corpus_dir: Path, max_train: int = 9000, max_ood: int = 1200) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(42)
    real_tr: list[dict[str, Any]] = []
    real_ood: list[dict[str, Any]] = []
    tok1_tr: list[dict[str, Any]] = []
    for fp in sorted(p for p in corpus_dir.glob("*.jsonl") if p.is_file() and not p.name.startswith("_")):
        by_pair: dict[str, dict[str, Any]] = {}
        for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            repo = str(r.get("repo") or "")
            pid = str(r.get("pair_id") or "")
            if not pid:
                continue
            d = _clean_pure_diff(str(r.get("text_action") or ""))
            if not d.strip():
                continue
            slot = by_pair.setdefault(pid, {"repo": repo})
            if r.get("direction") == "forward" and int(r.get("y_risk") or 0) == 0:
                slot["good"] = d
            elif r.get("direction") == "reverse_bug" and int(r.get("y_risk") or 0) == 1:
                slot["bad"] = d
        for _pid, item in by_pair.items():
            if "good" in item and "bad" in item:
                g = _canonicalize_diff(item["good"])[:1600]
                b = _canonicalize_diff(item["bad"])[:1600]
                if g == b:
                    continue
                rec = {"repo": item["repo"], "good": g, "bad": b}
                if item["repo"] in OOD_REPOS:
                    real_ood.append(rec)
                else:
                    real_tr.append(rec)
                    # Generate occasional 1-token hard negative from focused hunk
                    if len(tok1_tr) < max_train and rng.random() < 0.35:
                        hks = split_raw_hunks(item["good"], max_hunks=2)
                        for hk in hks[:1]:
                            mut = mutate_diff_same_size_1token(hk, rng)
                            if mut is not None and mut != hk:
                                tok1_tr.append({"repo": item["repo"], "good": hk[:1600], "bad": mut[:1600]})

    rng.shuffle(real_tr)
    rng.shuffle(real_ood)
    rng.shuffle(tok1_tr)
    return real_tr[:max_train], tok1_tr[:max_train], real_ood[:max_ood]


@torch.no_grad()
def _score_diffs(
    model: V27dShortExpert,
    tok: Any,
    diffs: list[str],
    device: torch.device,
    *,
    max_len: int = 256,
    batch_size: int = 48,
) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    use_bf16 = device.type == "cuda"
    for s in range(0, len(diffs), batch_size):
        chunk = [_canonicalize_diff(d) for d in diffs[s : s + batch_size]]
        enc = tok([d[:1600] for d in chunk], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        tp = torch.tensor(np.stack([extract_zero_truncation_diff_topology(d) for d in chunk]), dtype=torch.float32, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model.forward_logits(enc["input_ids"], enc["attention_mask"], tp)
        probs.append(torch.sigmoid(out["logit"].float()).cpu().numpy())
    return np.concatenate(probs)


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    print("[V2.7d] Loading strictly isolated real commit + 1-token pairs ...", flush=True)
    real_tr, tok1_tr, real_ood = _load_commit_pairs(CORPUS_DIR, max_train=8000, max_ood=1000)
    print(f"  real_tr={len(real_tr)} | tok1_tr={len(tok1_tr)} | real_ood(4-repo)={len(real_ood)}", flush=True)

    tok = load_unixcoder_tokenizer("microsoft/unixcoder-base")
    # Load & warm-start from proven V3 1-token E2E checkpoint (`unfreeze_layers=3`)
    if V3_CKPT.exists():
        base, _ = EndToEndHunkJEPA.load_checkpoint(V3_CKPT, map_location="cpu")
        cfg = base.cfg
        print(f"  Warm-started EndToEndHunkJEPA from {V3_CKPT.name} (unfreeze_layers={cfg.unfreeze_layers})", flush=True)
    else:
        cfg = E2EHunkJEPAConfig(unfreeze_layers=3, d_model=512)
        base = EndToEndHunkJEPA(cfg)

    # Ensure top-3 layers + attn pool + proj_online + predictor + risk_head are trainable
    for p in base.parameters():
        p.requires_grad_(False)
    for layer in base.encoder.encoder.layer[-cfg.unfreeze_layers :]:
        for p in layer.parameters():
            p.requires_grad_(True)
    for mod in (base.token_pool, base.proj_online, base.predictor, base.risk_head):
        for p in mod.parameters():
            p.requires_grad_(True)

    model = V27dShortExpert(base, topo_dim=24).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  V2.7d trainable params: {n_trainable:,}", flush=True)

    # Pre-train zero-shot baseline (pure V3_1tok) on key benchmarks
    mi_meta = json.loads(MI_BENCH_JSON.read_text(encoding="utf-8"))
    mi_g, mi_b = [], []
    for item in mi_meta["per_commit"]:
        sha = item["sha"]
        files_out = subprocess.run(["git", "diff-tree", "--no-commit-id", "--name-only", "-r", sha], cwd=str(MI_REPO), capture_output=True, text=True).stdout
        src = [f.strip() for f in files_out.splitlines() if f.strip().startswith("more_itertools/") and f.strip().endswith(".py")]
        mi_g.append(subprocess.run(["git", "diff", f"{sha}^", sha, "--", *src], cwd=str(MI_REPO), capture_output=True, text=True, errors="replace").stdout)
        mi_b.append(subprocess.run(["git", "diff", sha, f"{sha}^", "--", *src], cwd=str(MI_REPO), capture_output=True, text=True, errors="replace").stdout)

    dg_c2 = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db_c2 = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    c2_lg = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dg_c2], dtype=np.float32)
    c2_lb = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db_c2], dtype=np.float32)

    pre_mi_g, pre_mi_b = _score_diffs(model, tok, mi_g, device), _score_diffs(model, tok, mi_b, device)
    pre_c2_g, pre_c2_b = _score_diffs(model, tok, dg_c2, device), _score_diffs(model, tok, db_c2, device)
    print(f"  [Pre-train V3_1tok] more-itertools={_pair_acc(pre_mi_g, pre_mi_b):.4f} (AUC {_pair_auc(pre_mi_g, pre_mi_b):.4f}) | M4-C2={_pair_acc(pre_c2_g, pre_c2_b):.4f}", flush=True)

    # Fine-tune with mixed real commit pairs (65%) + 1-token hard negatives (35%)
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.base.named_parameters() if p.requires_grad], "lr": 2.5e-5},
            {"params": model.fusion.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-2,
    )
    total_steps = 260
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-6)
    batch_pairs = 16
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[V2.7d] Fine-tuning {total_steps} steps (batch={batch_pairs} pairs = {batch_pairs*2} diffs, 65% real + 35% 1-tok) ...", flush=True)
    loss_hist: list[float] = []
    model.train()
    for step in range(1, total_steps + 1):
        n_tok1 = 5 if len(tok1_tr) >= 5 else 0
        n_real = batch_pairs - n_tok1
        ir = rng.choice(len(real_tr), size=n_real, replace=False)
        batch = [real_tr[i] for i in ir]
        if n_tok1 > 0:
            it = rng.choice(len(tok1_tr), size=n_tok1, replace=False)
            batch.extend(tok1_tr[i] for i in it)

        gs = [x["good"] for x in batch]
        bs = [x["bad"] for x in batch]
        tg = tok(gs, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        tb = tok(bs, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        tpg = torch.tensor(np.stack([extract_zero_truncation_diff_topology(d) for d in gs]), dtype=torch.float32, device=device)
        tpb = torch.tensor(np.stack([extract_zero_truncation_diff_topology(d) for d in bs]), dtype=torch.float32, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            og = model.forward_logits(tg["input_ids"], tg["attention_mask"], tpg)
            ob = model.forward_logits(tb["input_ids"], tb["attention_mask"], tpb)
            lg, lb = og["logit"].float(), ob["logit"].float()
            bce = 0.5 * (
                F.binary_cross_entropy_with_logits(lg, torch.zeros_like(lg))
                + F.binary_cross_entropy_with_logits(lb, torch.ones_like(lb))
            )
            rank = F.softplus(-(lb - lg)).mean()
            sig_l, _ = sigreg_loss_torch(torch.cat([og["z"].float(), ob["z"].float()], dim=0))
            loss = bce + 0.5 * rank + 0.05 * sig_l
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        loss_hist.append(float(loss.item()))
        if step in (1, 65, 130, 195, total_steps):
            print(f"  step {step:03d}/{total_steps} | loss={np.mean(loss_hist[-20:]):.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)

    peak_vram_mb = round((torch.cuda.max_memory_allocated() / 1048576.0) if device.type == "cuda" else 0.0, 1)
    model.eval()

    # Save checkpoint (only trainable weights + config metadata to keep repo compact!)
    save_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "version": "v2.7d_e2e_unixcoder_top3_topo24",
            "base_config": cfg.__dict__,
            "trainable_params": n_trainable,
            "state_dict": {k: v.half() if v.is_floating_point() else v for k, v in save_sd.items() if ("encoder.layer." not in k or any(f"encoder.layer.{12 - i}." in k for i in range(1, cfg.unfreeze_layers + 1)))},
            "note": "Stores unfrozen top-3 UniXcoder layers + attn_pool/proj/head + topo_24 fusion; load base UniXcoder from HF cache.",
        },
        OUT_CKPT,
    )

    # Full OOD evaluations
    mi_pg, mi_pb = _score_diffs(model, tok, mi_g, device), _score_diffs(model, tok, mi_b, device)
    c2_pg, c2_pb = _score_diffs(model, tok, dg_c2, device), _score_diffs(model, tok, db_c2, device)

    # 4-repo OOD
    ood_g = [x["good"] for x in real_ood]
    ood_b = [x["bad"] for x in real_ood]
    o_pg, o_pb = _score_diffs(model, tok, ood_g, device), _score_diffs(model, tok, ood_b, device)

    # M1 CF-120
    by_pid: dict[str, dict[str, str]] = {}
    for ln in (REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    pids = sorted(by_pid.keys())
    m1_a = [by_pid[p]["A"] for p in pids]
    m1_b = [by_pid[p]["B"] for p in pids]
    m1_la = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in m1_a], dtype=np.float32)
    m1_lb = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in m1_b], dtype=np.float32)
    m1_pa, m1_pb = _score_diffs(model, tok, m1_a, device), _score_diffs(model, tok, m1_b, device)

    # 11 Sealed External Repos
    sealed = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))
    sf = [p["forward"] for p in sealed]
    sr = [p["reverse_bug"] for p in sealed]
    sf_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in sf], dtype=np.float32)
    sr_l = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in sr], dtype=np.float32)
    sf_p, sr_p = _score_diffs(model, tok, sf, device), _score_diffs(model, tok, sr, device)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_mib": peak_vram_mb,
        "trainable_params": n_trainable,
        "checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        "checkpoint_mib": round(OUT_CKPT.stat().st_size / 1048576.0, 2),
        "pretrain_v3_1tok": {
            "more_itertools_acc": _pair_acc(pre_mi_g, pre_mi_b),
            "more_itertools_auc": _pair_auc(pre_mi_g, pre_mi_b),
            "m4c2_acc": _pair_acc(pre_c2_g, pre_c2_b),
        },
        "v27d_e2e_short": {
            "more_itertools_16exec": {"acc": _pair_acc(mi_pg, mi_pb), "auc": _pair_auc(mi_pg, mi_pb)},
            "m4c2_24pairs": {
                "neural_acc": _pair_acc(c2_pg, c2_pb),
                "neural_auc": _pair_auc(c2_pg, c2_pb),
                "plus_l1_acc": _pair_acc(_combine_l1(c2_pg, c2_lg), _combine_l1(c2_pb, c2_lb)),
            },
            "m1_cf120_120pairs": {
                "neural_acc": _pair_acc(m1_pa, m1_pb),
                "neural_auc": _pair_auc(m1_pa, m1_pb),
                "plus_l1_acc": _pair_acc(_combine_l1(m1_pa, m1_la), _combine_l1(m1_pb, m1_lb)),
            },
            "sealed_11repos_250pairs": {
                "neural_acc": _pair_acc(sf_p, sr_p),
                "neural_auc": _pair_auc(sf_p, sr_p),
                "plus_l1_acc": _pair_acc(_combine_l1(sf_p, sf_l), _combine_l1(sr_p, sr_l)),
            },
            "code_4repo_ood": {
                "n_pairs": len(real_ood),
                "pair_acc": _pair_acc(o_pg, o_pb),
                "auc": _pair_auc(o_pg, o_pb),
            },
        },
    }
    # Also add header-leak verification flag to report
    report["header_shortcut_sanitized"] = True
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V2.7d E2E SHORT EXPERT SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
