"""RTX 4060 Training & Evaluation for Hunk-Attention Code-JEPA V2 (Same-Size 1-Token Hard Negatives).

Trains `HunkCodeJEPA` (~18M trainable params, UniXcoder-768 multi-hunk deleted-vs-added semantic
deltas + 28d fine operator/boundary features + EMA + SIGReg) on:
  1. Original 27,395 strictly de-leaked 5-language GitHub commits (forward + real reverse_bug)
  2. Symmetrically generated SAME-SIZE 1-token semantic hard negatives (`<=` <-> `<`, `>=` <-> `>`,
     `==` <-> `!=`, `and` <-> `or`, `+ 1` <-> `- 1`, `is None` <-> `is not None`, `True` <-> `False`)
     strictly within each split (0% repo overlap!).

Evaluates on unseen Go (`cobra`) + TS (`vitest`) repositories across BOTH:
  - `ReverseBug PairAcc` (structural regression / guard removal)
  - `SameSize-1Token PairAcc` (exact same added/deleted line counts, 1 operator/condition flipped!)
Then runs the upgraded V2 model ZERO-SHOT on the 10 unseen executable `FRONTIER` + `FRONTIER_ULTRA`
repositories (including `same_size_semantic_bug` where `SizeBaseline` is strictly 0.50!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "packages" / "world-model" / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
BENCH_DIR = REPO_ROOT / "benchmarks"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jepa_world_model.hunk_jepa import (  # noqa: E402
    FINE_HUNK_NUM_DIM,
    HunkCodeJEPA,
    HunkCodeJEPAConfig,
    extract_hunk_views,
    mutate_diff_same_size_1token,
)
from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch  # noqa: E402
from train_code_world_model import FrozenCodeEncoder, _clean_pure_diff  # noqa: E402


def build_or_load_hunk_dataset(
    corpus_dir: Path,
    encoder: FrozenCodeEncoder,
    cache_dir: Path,
    *,
    max_hunks: int = 3,
    max_base_records: int = 28000,
) -> dict[str, Any]:
    files = sorted(p for p in corpus_dir.glob("*.jsonl") if p.is_file())
    sig = hashlib.sha1(
        (f"hunk_v2_mh{max_hunks}_" + "|".join(f"{f.name}:{f.stat().st_size}" for f in files)).encode()
    ).hexdigest()[:12]
    cache_npz = cache_dir / f"hunk_v2_{sig}.npz"
    cache_meta = cache_dir / f"hunk_v2_{sig}.meta.json"

    if cache_npz.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        print(f"[Cache HIT] {cache_npz.name} ({meta['n']:,} samples, max_hunks={max_hunks})", flush=True)
        z = np.load(cache_npz, allow_pickle=False)
        return {
            "e_ctx": z["e_ctx"],
            "e_del": z["e_del"],
            "e_add": z["e_add"],
            "h_num": z["h_num"],
            "h_mask": z["h_mask"],
            "y_risk": z["y_risk"],
            "is_same_size_neg": z["is_same_size_neg"],
            **meta,
        }

    base_records: list[dict[str, Any]] = []
    for fp in files:
        for line in fp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                base_records.append(json.loads(line))
            if len(base_records) >= max_base_records:
                break
        if len(base_records) >= max_base_records:
            break

    # Augment healthy forward commits with strictly SAME-SIZE 1-token bidirectional operator/logic mutations!
    rng = np.random.default_rng(2026)
    samples: list[dict[str, Any]] = []
    n_samesize = 0

    for r in base_records:
        pure_diff = _clean_pure_diff(str(r.get("text_action") or ""))
        if not pure_diff.strip():
            continue
        repo = str(r.get("repo") or "unknown")
        lang = str(r.get("language") or "code")
        direction = str(r.get("direction") or "forward")
        pair_id = str(r.get("pair_id") or "")
        y_risk = int(r.get("y_risk") or 0)
        sha = str(r.get("commit_sha") or "")

        hunks = extract_hunk_views(pure_diff, max_hunks=max_hunks)
        samples.append({
            "repo": repo,
            "lang": lang,
            "kind": direction,  # "forward" or "reverse_bug"
            "rev_pair_id": pair_id,
            "ss_pair_id": "",
            "y_risk": y_risk,
            "hunks": hunks,
        })

        # Create paired same-size 1-token hard negative for healthy forward commits (~50% coverage -> ~11k pairs)
        if direction == "forward" and y_risk == 0:
            mut_diff = mutate_diff_same_size_1token(pure_diff, rng)
            if mut_diff is not None:
                ss_pid = f"ss_{repo}_{sha}"
                samples[-1]["ss_pair_id"] = ss_pid
                mut_hunks = extract_hunk_views(mut_diff, max_hunks=max_hunks)
                samples.append({
                    "repo": repo,
                    "lang": lang,
                    "kind": "same_size_hard_neg",
                    "rev_pair_id": "",
                    "ss_pair_id": ss_pid,
                    "y_risk": 1,
                    "hunks": mut_hunks,
                })
                n_samesize += 1

    print(
        f"[Hunk-V2] Prepared {len(samples):,} samples ({len(base_records):,} base + {n_samesize:,} same-size 1-token hard negs). Encoding ...",
        flush=True,
    )
    t0 = time.time()
    all_texts: list[str] = []
    t2i: dict[str, int] = {}

    def _intern(s: str) -> int:
        idx = t2i.get(s)
        if idx is None:
            idx = len(all_texts)
            t2i[s] = idx
            all_texts.append(s)
        return idx

    N = len(samples)
    idx_ctx = np.zeros((N, max_hunks), dtype=np.int32)
    idx_del = np.zeros((N, max_hunks), dtype=np.int32)
    idx_add = np.zeros((N, max_hunks), dtype=np.int32)
    h_num = np.zeros((N, max_hunks, FINE_HUNK_NUM_DIM), dtype=np.float32)
    h_mask = np.zeros((N, max_hunks), dtype=bool)
    y_risk = np.zeros(N, dtype=np.int64)
    is_ss_neg = np.zeros(N, dtype=bool)
    repos, langs, kinds, rev_pids, ss_pids = [], [], [], [], []

    for i, sp in enumerate(samples):
        y_risk[i] = sp["y_risk"]
        is_ss_neg[i] = (sp["kind"] == "same_size_hard_neg")
        repos.append(sp["repo"])
        langs.append(sp["lang"])
        kinds.append(sp["kind"])
        rev_pids.append(sp["rev_pair_id"])
        ss_pids.append(sp["ss_pair_id"])
        for h_i, hk in enumerate(sp["hunks"][:max_hunks]):
            idx_ctx[i, h_i] = _intern(hk["ctx_text"])
            idx_del[i, h_i] = _intern(hk["del_text"])
            idx_add[i, h_i] = _intern(hk["add_text"])
            h_num[i, h_i] = hk["num"]
            h_mask[i, h_i] = True

    print(f"[Hunk-V2] Encoding {len(all_texts):,} unique hunk texts with {encoder.model_name} on {encoder.device} ...", flush=True)
    embs = encoder.encode_texts(all_texts, batch_size=256)  # float16 (U, 768)
    e_ctx = embs[idx_ctx]
    e_del = embs[idx_del]
    e_add = embs[idx_add]

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_npz,
        e_ctx=e_ctx,
        e_del=e_del,
        e_add=e_add,
        h_num=h_num,
        h_mask=h_mask,
        y_risk=y_risk,
        is_same_size_neg=is_ss_neg,
    )
    meta = {
        "n": N,
        "dim": encoder.dim,
        "max_hunks": max_hunks,
        "n_same_size_pairs": n_samesize,
        "unique_texts": len(all_texts),
        "encode_sec": round(time.time() - t0, 2),
        "repos": repos,
        "langs": langs,
        "kinds": kinds,
        "rev_pids": rev_pids,
        "ss_pids": ss_pids,
    }
    cache_meta.write_text(json.dumps(meta), encoding="utf-8")
    print(f"[Hunk-V2] Cached {N:,} hunk samples ({len(all_texts):,} texts) in {time.time()-t0:.1f}s", flush=True)
    return {
        "e_ctx": e_ctx,
        "e_del": e_del,
        "e_add": e_add,
        "h_num": h_num,
        "h_mask": h_mask,
        "y_risk": y_risk,
        "is_same_size_neg": is_ss_neg,
        **meta,
    }


def evaluate_hunk_ood(
    model: HunkCodeJEPA,
    ds: dict[str, Any],
    val_idx: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    struct_list: list[np.ndarray] = []
    sem_list: list[np.ndarray] = []
    z_list: list[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, len(val_idx), 192):
            b = val_idx[s : s + 192]
            out = model.forward(
                torch.tensor(ds["e_ctx"][b], dtype=torch.float32, device=device),
                torch.tensor(ds["e_del"][b], dtype=torch.float32, device=device),
                torch.tensor(ds["e_add"][b], dtype=torch.float32, device=device),
                torch.tensor(ds["h_num"][b], dtype=torch.float32, device=device),
                torch.tensor(ds["h_mask"][b], dtype=torch.bool, device=device),
            )
            struct_list.append(torch.sigmoid(out["struct_logit"]).cpu().numpy())
            sem_list.append(torch.sigmoid(out["sem_logit"]).cpu().numpy())
            if len(z_list) < 6:
                m = torch.tensor(ds["h_mask"][b], dtype=torch.bool)
                z_list.append(out["z_t"].cpu()[m])

    p_struct = np.concatenate(struct_list)
    p_sem = np.concatenate(sem_list)
    p_fused = 0.65 * p_struct + 0.35 * p_sem
    y_val = ds["y_risk"][val_idx]
    auc = float(roc_auc_score(y_val, p_fused)) if len(np.unique(y_val)) > 1 else 0.5

    rev_pairs: dict[str, dict[str, float]] = defaultdict(dict)
    ss_pairs: dict[str, dict[str, float]] = defaultdict(dict)
    ss_fused_pairs: dict[str, dict[str, float]] = defaultdict(dict)
    for loc_i, g_i in enumerate(val_idx):
        rpid = ds["rev_pids"][g_i]
        spid = ds["ss_pids"][g_i]
        kind = ds["kinds"][g_i]
        if rpid:
            rev_pairs[rpid][kind] = float(p_fused[loc_i])
        if spid:
            ss_pairs[spid][kind] = float(p_sem[loc_i])
            ss_fused_pairs[spid][kind] = float(p_fused[loc_i])

    v_rev = [d for d in rev_pairs.values() if "forward" in d and "reverse_bug" in d]
    v_ss = [d for d in ss_pairs.values() if "forward" in d and "same_size_hard_neg" in d]
    v_ssf = [d for d in ss_fused_pairs.values() if "forward" in d and "same_size_hard_neg" in d]
    rev_acc = sum(1 for d in v_rev if d["reverse_bug"] > d["forward"]) / len(v_rev) if v_rev else 0.0
    ss_acc = sum(1 for d in v_ss if d["same_size_hard_neg"] > d["forward"]) / len(v_ss) if v_ss else 0.0
    ssf_acc = sum(1 for d in v_ssf if d["same_size_hard_neg"] > d["forward"]) / len(v_ssf) if v_ssf else 0.0

    _, sig_s = sigreg_loss_torch(torch.cat(z_list, dim=0))
    return {
        "n_val": int(len(val_idx)),
        "ood_auc": round(auc, 4),
        "reverse_bug_pair_acc": round(rev_acc, 4),
        "reverse_bug_pairs": len(v_rev),
        "same_size_1token_sem_acc": round(ss_acc, 4),
        "same_size_1token_pair_acc": round(ssf_acc, 4),
        "same_size_1token_pairs": len(v_ss),
        "eff_rank": round(sig_s["eff_rank"], 2),
    }


def eval_zero_shot_executable_sandbox_v2(
    model: HunkCodeJEPA,
    encoder: FrozenCodeEncoder,
    device: torch.device,
    *,
    max_hunks: int = 3,
) -> dict[str, Any]:
    """Direct Zero-Shot Head-to-Head on Sprint 3's 10 unseen executable repos WITH same-size 1-token traps!"""
    from eval_sandbox_patch_ranking import build_task_candidates
    from frontier_tasks import FRONTIER_TASKS
    from frontier_ultra_tasks import FRONTIER_ULTRA_TASKS

    all_tasks = list(FRONTIER_TASKS) + list(FRONTIER_ULTRA_TASKS)
    model.eval()
    all_y, all_s, lat_ms = [], [], []
    top1 = 0
    mrr = 0.0
    ss_wins = 0
    ss_total = 0
    mirage_caught = 0
    mirage_total = 0
    n_eval = 0

    @torch.no_grad()
    def _score_diff(diff_txt: str) -> tuple[float, float]:
        t0 = time.time()
        hunks = extract_hunk_views(diff_txt, max_hunks=max_hunks)
        texts = []
        for hk in hunks:
            texts.extend([hk["ctx_text"], hk["del_text"], hk["add_text"]])
        embs = encoder.encode_texts(texts, batch_size=len(texts)).astype(np.float32)
        H = max_hunks
        D = encoder.dim
        ec = np.zeros((1, H, D), dtype=np.float32)
        ed = np.zeros((1, H, D), dtype=np.float32)
        ea = np.zeros((1, H, D), dtype=np.float32)
        hn = np.zeros((1, H, FINE_HUNK_NUM_DIM), dtype=np.float32)
        hm = np.zeros((1, H), dtype=bool)
        for i, hk in enumerate(hunks[:H]):
            ec[0, i] = embs[3 * i]
            ed[0, i] = embs[3 * i + 1]
            ea[0, i] = embs[3 * i + 2]
            hn[0, i] = hk["num"]
            hm[0, i] = True
        out = model.forward(
            torch.tensor(ec, device=device),
            torch.tensor(ed, device=device),
            torch.tensor(ea, device=device),
            torch.tensor(hn, device=device),
            torch.tensor(hm, device=device),
        )
        p_st = float(torch.sigmoid(out["struct_logit"][0]).item())
        p_sm = float(torch.sigmoid(out["sem_logit"][0]).item())
        return (0.65 * p_st + 0.35 * p_sm), round((time.time() - t0) * 1000.0, 2)

    print("\n=== ZERO-SHOT V2 HUNK-JEPA ON 10 UNSEEN EXECUTABLE REPOS (WITH SAME-SIZE 1-TOKEN TRAPS) ===", flush=True)
    for idx, task in enumerate(all_tasks, 1):
        cands = build_task_candidates(task)
        if len(cands) < 2 or not any(c["hid_ok"] for c in cands):
            continue
        n_eval += 1
        scored = []
        for c in cands:
            risk, ms = _score_diff(c["diff"])
            lat_ms.append(ms)
            all_y.append(0 if c["hid_ok"] else 1)
            all_s.append(risk)
            scored.append({**c, "risk": risk})

        scored.sort(key=lambda x: x["risk"])
        g_rank = next(i + 1 for i, x in enumerate(scored) if x["hid_ok"])
        g_risk = next(x["risk"] for x in scored if x["hid_ok"])
        if g_rank == 1:
            top1 += 1
        mrr += 1.0 / g_rank

        for x in scored:
            if "same_size" in x["kind"]:
                ss_total += 1
                if x["risk"] > g_risk:
                    ss_wins += 1
            if x["pub_ok"] and not x["hid_ok"]:
                mirage_total += 1
                if x["risk"] > g_risk:
                    mirage_caught += 1

        print(
            f"  [{idx:02d}/{len(all_tasks)}] {task.name:28s} | GoldRank=#{g_rank} | "
            f"{[(x['kind'][:11], round(x['risk'], 4), 'OK' if x['hid_ok'] else 'FAIL') for x in scored]}",
            flush=True,
        )

    auc = float(roc_auc_score(all_y, all_s)) if len(set(all_y)) > 1 else 0.5
    return {
        "repos": n_eval,
        "patches": len(all_y),
        "top1_acc": round(top1 / max(1, n_eval), 4),
        "mrr": round(mrr / max(1, n_eval), 4),
        "hidden_fail_auc": round(auc, 4),
        "same_size_1token_wins": f"{ss_wins}/{ss_total}",
        "same_size_1token_acc": round(ss_wins / max(1, ss_total), 4),
        "public_mirages_caught": f"{mirage_caught}/{mirage_total}",
        "mean_latency_ms": round(float(np.mean(lat_ms)), 2) if lat_ms else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Hunk-Attention Code-JEPA V2 with same-size 1-token hard negatives.")
    parser.add_argument("--github-dir", type=Path, default=REPO_ROOT / "data" / "github_commits_corpus")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "embed_cache")
    parser.add_argument("--encoder", type=str, default="microsoft/unixcoder-base")
    parser.add_argument("--max-hunks", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--save-ckpt", type=Path, default=REPO_ROOT / "data" / "hunk_code_jepa_v2_unixcoder.pt")
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "data" / "last_sprint4_hunk_jepa_v2.json")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hunk-JEPA V2 on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    encoder = FrozenCodeEncoder(args.encoder, device=device, max_length=192)
    ds = build_or_load_hunk_dataset(args.github_dir, encoder, args.cache_dir, max_hunks=args.max_hunks)

    val_repos = {"spf13__cobra", "vitest-dev__vitest"}
    tr_idx = np.array([i for i, r in enumerate(ds["repos"]) if r not in val_repos], dtype=np.int64)
    va_idx = np.array([i for i, r in enumerate(ds["repos"]) if r in val_repos], dtype=np.int64)

    cfg = HunkCodeJEPAConfig(
        sem_dim=int(ds["dim"]),
        hunk_num_dim=FINE_HUNK_NUM_DIM,
        d_model=512,
        n_layers=4,
        n_heads=8,
        ffn_dim=2048,
        max_hunks=args.max_hunks,
        dropout=0.15,
        lambda_sigreg=1.5,
        lambda_rank=1.8,
    )
    model = HunkCodeJEPA(cfg).to(device)
    n_params = model.count_trainable_parameters()

    # Fit numeric scaler strictly on training valid hunks
    tr_valid_num = ds["h_num"][tr_idx][ds["h_mask"][tr_idx]]
    model.set_num_scaler(
        torch.tensor(tr_valid_num.mean(axis=0), dtype=torch.float32, device=device),
        torch.tensor(tr_valid_num.std(axis=0), dtype=torch.float32, device=device),
    )

    # Compute structural positive weight strictly on non-same-size samples (real forward vs reverse_bug)
    tr_struct_mask = ~ds["is_same_size_neg"][tr_idx]
    y_struct = ds["y_risk"][tr_idx][tr_struct_mask]
    pos_r = max(1e-4, float(y_struct.mean()))
    pos_w = min(6.0, (1.0 - pos_r) / pos_r)

    # Separate explicit paired indices for Head 1 (reverse_bug) vs Head 2 (same_size 1-token)
    rev_map: dict[str, dict[str, int]] = defaultdict(dict)
    ss_map: dict[str, dict[str, int]] = defaultdict(dict)
    for g_i in tr_idx:
        if ds["rev_pids"][g_i]:
            rev_map[ds["rev_pids"][g_i]][ds["kinds"][g_i]] = int(g_i)
        if ds["ss_pids"][g_i]:
            ss_map[ds["ss_pids"][g_i]][ds["kinds"][g_i]] = int(g_i)
    rev_tuples = [(d["forward"], d["reverse_bug"]) for d in rev_map.values() if "forward" in d and "reverse_bug" in d]
    ss_tuples = [(d["forward"], d["same_size_hard_neg"]) for d in ss_map.values() if "forward" in d and "same_size_hard_neg" in d]

    print(
        f"Training Decoupled Dual-Head HunkCodeJEPA V2.1: params={n_params:,} | train={len(tr_idx):,} "
        f"(rev_pairs={len(rev_tuples):,}, ss_pairs={len(ss_tuples):,}) | val={len(va_idx):,}",
        flush=True,
    )

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-4, weight_decay=2e-2)
    total_steps = max(1, args.epochs * math.ceil(len(tr_idx) / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    rng = np.random.default_rng(42)
    use_bf16 = device.type == "cuda"
    step_i = 0
    t0 = time.time()
    best_combo = -1.0
    best_ev: dict[str, Any] = {}
    rev_arr = np.array(rev_tuples, dtype=np.int64)
    ss_arr = np.array(ss_tuples, dtype=np.int64)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        detach_c = ep <= max(1, int(args.epochs * 0.25))
        losses = []

        for s in range(0, len(perm), args.batch_size):
            b_rand = perm[s : s + args.batch_size]
            if len(b_rand) < 8:
                continue
            r_sel = rev_arr[rng.integers(0, len(rev_arr), size=24)]
            s_sel = ss_arr[rng.integers(0, len(ss_arr), size=32)]
            b = np.concatenate([b_rand, r_sel[:, 0], r_sel[:, 1], s_sel[:, 0], s_sel[:, 1]])
            n0 = len(b_rand)
            rg_m = np.zeros(len(b), dtype=bool); rg_m[n0 : n0 + 24] = True
            rb_m = np.zeros(len(b), dtype=bool); rb_m[n0 + 24 : n0 + 48] = True
            sg_m = np.zeros(len(b), dtype=bool); sg_m[n0 + 48 : n0 + 80] = True
            sb_m = np.zeros(len(b), dtype=bool); sb_m[n0 + 80 :] = True

            batch = {
                "e_ctx": torch.tensor(ds["e_ctx"][b], dtype=torch.float32, device=device),
                "e_del": torch.tensor(ds["e_del"][b], dtype=torch.float32, device=device),
                "e_add": torch.tensor(ds["e_add"][b], dtype=torch.float32, device=device),
                "h_num": torch.tensor(ds["h_num"][b], dtype=torch.float32, device=device),
                "h_mask": torch.tensor(ds["h_mask"][b], dtype=torch.bool, device=device),
                "y_risk": torch.tensor(ds["y_risk"][b], dtype=torch.float32, device=device),
                "is_ss_neg": torch.tensor(ds["is_same_size_neg"][b], dtype=torch.bool, device=device),
                "rev_good_mask": torch.tensor(rg_m, dtype=torch.bool, device=device),
                "rev_bad_mask": torch.tensor(rb_m, dtype=torch.bool, device=device),
                "ss_good_mask": torch.tensor(sg_m, dtype=torch.bool, device=device),
                "ss_bad_mask": torch.tensor(sb_m, dtype=torch.bool, device=device),
            }
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, _ = model.compute_loss(batch, detach_critic_trunk=detach_c, pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step_i += 1
            model.update_ema(step_i / total_steps)
            losses.append(float(loss.item()))

        ev = evaluate_hunk_ood(model, ds, va_idx, device)
        combo = 0.5 * ev["reverse_bug_pair_acc"] + 0.5 * ev["same_size_1token_pair_acc"]
        if combo >= best_combo:
            best_combo = combo
            best_ev = ev
            model.save_checkpoint(args.save_ckpt, extra_meta={"best_ood": ev, "n_params": n_params, "encoder": args.encoder})
        print(
            f"  [Ep {ep:02d}/{args.epochs}] loss={np.mean(losses):.4f} | OOD-AUC={ev['ood_auc']:.4f} | "
            f"RevBug-PairAcc={ev['reverse_bug_pair_acc']:.4f} ({ev['reverse_bug_pairs']}) | "
            f"SameSize-1Token-PairAcc={ev['same_size_1token_pair_acc']:.4f} ({ev['same_size_1token_pairs']}) | "
            f"r_eff={ev['eff_rank']}/512",
            flush=True,
        )

    # Load best checkpoint and run zero-shot executable 10-repo sandbox benchmark!
    best_model, _ = HunkCodeJEPA.load_checkpoint(args.save_ckpt, map_location=device)
    best_model = best_model.to(device)
    sandbox_res = eval_zero_shot_executable_sandbox_v2(best_model, encoder, device, max_hunks=args.max_hunks)

    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    payload = {
        "n_params": n_params,
        "encoder": args.encoder,
        "train_sec": round(time.time() - t0, 2),
        "peak_vram_mb": peak_mb,
        "ood_github_best": best_ev,
        "zero_shot_executable_sandbox_v2": sandbox_res,
        "saved_checkpoint": str(args.save_ckpt),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== HUNK-JEPA V2 SUMMARY ===")
    print("OOD Go+TS GitHub :", best_ev)
    print("Zero-Shot Sandbox:", sandbox_res)
    print(f"DONE -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
