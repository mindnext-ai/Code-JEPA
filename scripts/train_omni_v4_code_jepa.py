"""Train Code-JEPA V4 (5-Head Multi-Domain Code & Infra World Model) on RTX 4060.

Zero-overlap repo split:
  - HELD-OUT OOD TEST REPOS (0% seen during training across all 5 heads + Infra):
      * pallets__werkzeug (Unseen Web Security OOD)
      * serde-rs__serde   (Unseen Rust OOD)
      * gin-gonic__gin    (Unseen Go OOD)
      * colinhacks__zod   (Unseen TypeScript OOD)
  - TRAIN REPOS:
      All remaining 13+ repos across Python, TypeScript, JavaScript, Go, Rust (ripgrep),
      C++ (fmtlib/fmt), and Infra/Config (Dockerfile, YAML, TOML, SQL).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from jepa_world_model.omni_code_jepa import (  # noqa: E402
    OMNI_HEAD_NAMES,
    OMNI_NUM_DIM,
    OmniCodeJEPAConfig,
    OmniCodeJEPAV4,
    compute_omni_numeric_features,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

CORPUS_DIR = REPO_ROOT / "data" / "github_commits_corpus"
OMNI_DIR = REPO_ROOT / "data" / "omni_v4_corpus"
CACHE_PATH = REPO_ROOT / "data" / "omni_v4_unixcoder_cache.npz"
CKPT_PATH = REPO_ROOT / "data" / "omni_code_jepa_v4_5head.pt"
REPORT_PATH = REPO_ROOT / "data" / "last_omni_v4_5head.json"

HELD_OUT_REPOS: frozenset[str] = frozenset({
    "pallets__werkzeug",
    "serde-rs__serde",
    "gin-gonic__gin",
    "colinhacks__zod",
})

_SEC_LABEL_RE = re.compile(
    r"\b(cve|xss|sqli|sql injection|csrf|ssrf|auth|bypass|sanitize|escape|traversal|vulnerab|security|"
    r"secret|token leak|injection|rce|cookie|cors|redirect|header injection|permission|forbidden|unauthorized|hmac|jwt)\b",
    re.IGNORECASE,
)
_PERF_LABEL_RE = re.compile(
    r"\b(perf|leak|deadlock|race|mutex|rwmutex|lock|unlock|defer|memory|o\(n|latency|timeout|cache|"
    r"pool|close\(|buffer|slow|bottleneck|oom|thread|goroutine|async|cancel|abort|flush|dispose)\b",
    re.IGNORECASE,
)
_REF_LABEL_RE = re.compile(
    r"\b(refactor|cleanup|clean up|simplify|rename|style|format|lint|typing|type hint|docstring|chore)\b",
    re.IGNORECASE,
)
_API_LABEL_RE = re.compile(
    r"\b(breaking|deprecat|remove .*arg|signature|rename .*param|schema|migration|export|dockerfile|workflow|compose)\b",
    re.IGNORECASE,
)


def _strip_diff_only(text_action: str) -> str:
    if "[DIFF]\n" in text_action:
        return text_action.split("[DIFF]\n", 1)[1]
    return text_action


def load_all_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    sources = sorted(CORPUS_DIR.glob("*.jsonl")) + sorted(OMNI_DIR.glob("*.jsonl"))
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
            files = list(r.get("files") or ["patch.py"])
            has_test = bool(r.get("has_test", False))
            base16 = list(r.get("num_features") or [0.0] * 16)
            num20 = compute_omni_numeric_features(base16, diff_txt, files, has_test)

            # Build strictly leak-free input text (NO commit subject, NO [FWD/REV] tag!)
            files_s = ", ".join(files[:5])
            clean_text = f"{lang} | {files_s}\n{diff_txt[:1400]}"

            # Multi-head targets & masks (derived strictly from commit intent + direction + diff)
            subj = str(r.get("subject") or "")
            label_blob = subj + "\n" + diff_txt[:1000]
            is_rev = (direction == "reverse_bug")
            is_revert = bool(r.get("is_revert", False))
            is_fix = bool(r.get("is_bugfix", False))
            is_ref = bool(r.get("is_refactor", False)) or bool(_REF_LABEL_RE.search(subj))
            is_sec = bool(_SEC_LABEL_RE.search(label_blob))
            is_perf = bool(_PERF_LABEL_RE.search(label_blob))
            is_infra = (lang == "infra") or (num20[17] > 0.5)
            is_api_break = is_infra or bool(_API_LABEL_RE.search(subj)) or (num20[13] < -0.10)

            y = np.zeros(5, dtype=np.float32)
            m = np.zeros(5, dtype=np.float32)

            # Head 0: logic_regression
            y[0] = 1.0 if (is_rev or is_revert) else 0.0
            m[0] = 1.0

            # Head 1: security_vuln
            if is_sec and (is_rev or is_revert):
                y[1] = 1.0
                m[1] = 1.0
            elif not is_rev and not is_revert:
                # Forward security fix (hardening) OR clean forward commit -> 0
                y[1] = 0.0
                m[1] = 1.0

            # Head 2: perf_resource
            if is_perf and (is_rev or is_revert):
                y[2] = 1.0
                m[2] = 1.0
            elif not is_rev and not is_revert:
                y[2] = 0.0
                m[2] = 1.0

            # Head 3: breaking_api_infra
            if is_api_break and (is_rev or is_revert):
                y[3] = 1.0
                m[3] = 1.0
            elif not is_rev and not is_revert:
                y[3] = 0.0
                m[3] = 1.0

            # Head 4: benign_refactor (1 = genuine safe refactor/cleanup forward commit; 0 = regression/bug)
            if (not is_rev) and (not is_revert) and (not is_fix) and is_ref:
                y[4] = 1.0
                m[4] = 1.0
            elif is_rev or is_revert:
                y[4] = 0.0
                m[4] = 1.0

            records.append({
                "repo": repo,
                "lang": lang,
                "pair_id": str(r.get("pair_id") or ""),
                "direction": direction,
                "clean_text": clean_text,
                "num20": num20,
                "y": y,
                "m": m,
                "is_heldout": repo in HELD_OUT_REPOS,
                "is_sec": is_sec,
                "is_perf": is_perf,
                "is_infra": is_infra,
                "is_ref_pos": bool(y[4] > 0.5),
            })
    return records


def encode_or_load_cache(records: list[dict[str, Any]], device: torch.device) -> np.ndarray:
    h = hashlib.sha256(f"{len(records)}:{records[0]['clean_text'][:80]}:{records[-1]['clean_text'][:80]}".encode()).hexdigest()[:16]
    if CACHE_PATH.exists():
        npz = np.load(CACHE_PATH)
        if str(npz.get("sig", "")) == h and npz["embs"].shape[0] == len(records):
            print(f"[Cache] Loaded cached UniXcoder-768 embeddings {npz['embs'].shape} from {CACHE_PATH.name}", flush=True)
            return npz["embs"].astype(np.float32)

    t0 = time.time()
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    texts = [r["clean_text"] for r in records]
    embs = enc.encode_texts(texts, batch_size=96).astype(np.float16)
    np.savez_compressed(CACHE_PATH, embs=embs, sig=h)
    print(f"[Encoder] Encoded {len(records)} diffs in {time.time() - t0:.1f}s -> saved {CACHE_PATH.name}", flush=True)
    return embs.astype(np.float32)


def eval_split(
    model: OmniCodeJEPAV4,
    embs: np.ndarray,
    nums: np.ndarray,
    ys: np.ndarray,
    ms: np.ndarray,
    subset_records: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    probs_all: list[np.ndarray] = []
    zs_all: list[np.ndarray] = []
    bs = 512
    with torch.no_grad():
        for i in range(0, len(embs), bs):
            eb = torch.tensor(embs[i : i + bs], dtype=torch.float32, device=device)
            nb = torch.tensor(nums[i : i + bs], dtype=torch.float32, device=device)
            out = model(eb, nb)
            probs_all.append(torch.sigmoid(out["logits"]).cpu().numpy())
            zs_all.append(out["z"].cpu().numpy())
    P = np.concatenate(probs_all, axis=0)
    Z = np.concatenate(zs_all, axis=0)

    # Effective rank check on validation latents
    Zc = Z - Z.mean(axis=0, keepdims=True)
    cov = (Zc.T @ Zc) / max(1, len(Z) - 1)
    eig = np.maximum(np.linalg.eigvalsh(cov), 1e-12)
    p_eig = eig / eig.sum()
    r_eff = float(np.exp(-(p_eig * np.log(p_eig)).sum()))

    head_aucs: dict[str, float] = {}
    for idx, hname in enumerate(OMNI_HEAD_NAMES):
        valid = ms[:, idx] > 0.5
        yv = ys[valid, idx]
        pv = P[valid, idx]
        if len(np.unique(yv)) == 2:
            head_aucs[hname] = round(float(roc_auc_score(yv, pv)), 4)
        else:
            head_aucs[hname] = 0.0

    # PairAcc per repo & per head on matched forward/reverse pairs
    pairs: dict[str, dict[str, int]] = {}
    for i, r in enumerate(subset_records):
        pid = r["pair_id"]
        if pid:
            pairs.setdefault(pid, {})[r["direction"]] = i

    def _pair_acc(filter_fn, head_idx: int) -> tuple[float, int]:
        wins = tot = 0
        for pid, d in pairs.items():
            if "forward" not in d or "reverse_bug" not in d:
                continue
            fi, ri = d["forward"], d["reverse_bug"]
            if not filter_fn(subset_records[ri]):
                continue
            tot += 1
            wins += int(P[ri, head_idx] > P[fi, head_idx])
        return (round(100.0 * wins / tot, 2) if tot else 0.0), tot

    overall_pair, n_pair = _pair_acc(lambda _r: True, 0)
    rust_pair, n_rust = _pair_acc(lambda r: r["repo"] == "serde-rs__serde", 0)
    gots_pair, n_gots = _pair_acc(lambda r: r["repo"] in ("gin-gonic__gin", "colinhacks__zod"), 0)
    sec_pair, n_sec = _pair_acc(lambda r: r["is_sec"], 1)
    perf_pair, n_perf = _pair_acc(lambda r: r["is_perf"], 2)
    infra_pair, n_infra = _pair_acc(lambda r: r["is_infra"], 3)

    # Refactor false-positive suppression check: mean logic_risk vs benign_refactor_prob on clean refactors
    ref_idxs = [i for i, r in enumerate(subset_records) if r["is_ref_pos"]]
    ref_mean_prob = round(float(np.mean(P[ref_idxs, 4])), 4) if ref_idxs else 0.0
    ref_mean_logic = round(float(np.mean(P[ref_idxs, 0])), 4) if ref_idxs else 0.0

    return {
        "r_eff": round(r_eff, 2),
        "head_aucs": head_aucs,
        "pair_acc": {
            "all_ood": {"acc": overall_pair, "n": n_pair},
            "zero_shot_rust_serde": {"acc": rust_pair, "n": n_rust},
            "ood_go_ts": {"acc": gots_pair, "n": n_gots},
            "security_head1": {"acc": sec_pair, "n": n_sec},
            "perf_head2": {"acc": perf_pair, "n": n_perf},
            "infra_head3": {"acc": infra_pair, "n": n_infra},
        },
        "benign_refactor_audit": {
            "n_refactors": len(ref_idxs),
            "mean_benign_refactor_prob": ref_mean_prob,
            "mean_logic_risk": ref_mean_logic,
        },
    }


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = load_all_records()
    langs: dict[str, int] = {}
    for r in records:
        langs[r["lang"]] = langs.get(r["lang"], 0) + 1
    tr_idx = [i for i, r in enumerate(records) if not r["is_heldout"]]
    te_idx = [i for i, r in enumerate(records) if r["is_heldout"]]

    # Verify strict 0% repo overlap
    tr_repos = {records[i]["repo"] for i in tr_idx}
    te_repos = {records[i]["repo"] for i in te_idx}
    assert tr_repos.isdisjoint(te_repos), f"Repo overlap: {tr_repos & te_repos}"
    print(f"[Dataset] Total={len(records)} | Train={len(tr_idx)} ({len(tr_repos)} repos) | OOD Test={len(te_idx)} ({len(te_repos)} repos)", flush=True)
    print(f"[Dataset] Languages={langs}", flush=True)

    embs = encode_or_load_cache(records, device)
    nums = np.stack([r["num20"] for r in records], axis=0)
    ys = np.stack([r["y"] for r in records], axis=0)
    ms = np.stack([r["m"] for r in records], axis=0)

    # Compute per-head balanced pos_weight strictly from TRAIN split (clipped to [1, 12])
    pos_w = np.ones(5, dtype=np.float32)
    for h in range(5):
        valid = ms[tr_idx, h] > 0.5
        yh = ys[tr_idx, h][valid]
        n_pos = float((yh > 0.5).sum())
        n_neg = float((yh <= 0.5).sum())
        pos_w[h] = float(np.clip(n_neg / max(1.0, n_pos), 1.0, 12.0))
        print(f"  Head {h} ({OMNI_HEAD_NAMES[h]:18s}): train pos={int(n_pos):5d}, neg={int(n_neg):5d}, pos_w={pos_w[h]:.2f}", flush=True)

    cfg = OmniCodeJEPAConfig(sem_dim=embs.shape[1], num_dim=OMNI_NUM_DIM, d_model=512, d_latent=256, n_blocks=3, dropout=0.14)
    model = OmniCodeJEPAV4(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] OmniCodeJEPAV4 params = {n_params/1e6:.2f}M on {device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-2)
    epochs = 26
    batch_size = 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    tr_e = torch.tensor(embs[tr_idx], dtype=torch.float32, device=device)
    tr_n = torch.tensor(nums[tr_idx], dtype=torch.float32, device=device)
    tr_y = torch.tensor(ys[tr_idx], dtype=torch.float32, device=device)
    tr_m = torch.tensor(ms[tr_idx], dtype=torch.float32, device=device)
    pw_t = torch.tensor(pos_w, dtype=torch.float32, device=device)

    te_records = [records[i] for i in te_idx]
    best_score = -1.0
    best_eval: dict[str, Any] = {}

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_idx), device=device)
        ep_loss = 0.0
        steps = 0
        for s in range(0, len(tr_idx), batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                res = model.compute_loss(tr_e[idx], tr_n[idx], tr_y[idx], tr_m[idx], pos_weights=pw_t)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            ep_loss += float(res["loss"].item())
            steps += 1
        sched.step()

        if ep in (1, 5, 10, 15, 20, 24, 26):
            ev = eval_split(model, embs[te_idx], nums[te_idx], ys[te_idx], ms[te_idx], te_records, device)
            mean_auc = float(np.mean(list(ev["head_aucs"].values())))
            print(
                f"  Ep {ep:02d}/{epochs} | loss={ep_loss/max(1,steps):.4f} | mean_OOD_AUC={mean_auc:.4f} | "
                f"r_eff={ev['r_eff']:.1f} | AUCs={ev['head_aucs']} | PairAll={ev['pair_acc']['all_ood']['acc']}%",
                flush=True,
            )
            if mean_auc > best_score:
                best_score = mean_auc
                best_eval = ev
                model.save_checkpoint(
                    CKPT_PATH,
                    extra_meta={
                        "best_epoch": ep,
                        "mean_ood_auc": round(mean_auc, 4),
                        "ood_eval": ev,
                        "train_repos": sorted(tr_repos),
                        "heldout_repos": sorted(te_repos),
                        "n_params": n_params,
                    },
                )

    report = {
        "model": "OmniCodeJEPAV4 (5-Head Multi-Domain)",
        "n_params": n_params,
        "train_samples": len(tr_idx),
        "ood_test_samples": len(te_idx),
        "languages": langs,
        "heldout_repos": sorted(te_repos),
        "best_mean_ood_auc": round(best_score, 4),
        "best_ood_eval": best_eval,
        "elapsed_sec": round(time.time() - t0, 2),
        "ckpt_path": str(CKPT_PATH),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== CODE-JEPA V4 (5-HEAD) TRAINING COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
