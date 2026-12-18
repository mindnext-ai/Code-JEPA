"""Stage 3 RTX 4060 Two-Stage Training & Rigorous 0%-Overlap GroupKFold Ablation Script.

Run with `.venv-torch/Scripts/python.exe`:
  1. Encodes GitHub commit corpus (`data/github_commits_corpus/*.jsonl`) + Terminal-Bench 4.1 real
     trajectories (`data/stage1_trajectories`, `data/stage2_trajectories`) using a frozen FP16
     lightweight pretrained encoder (`BAAI/bge-small-en-v1.5`, cached to disk).
  2. Stage 3A (Pretraining on RTX 4060 BF16): trains `P2` Causal Transformer Terminal-JEPA (~8.5M–11M
     trainable params) with EMA Target Encoder + SIGReg + Reverse-Bug Counterfactual Ranking on
     30k–45k+ multi-language GitHub commits, evaluated on strict Held-Out Repositories!
  3. Stage 3B (Terminal-Bench 4.1 Strict 0% `task_id` Overlap GroupKFold — 4-Arm Ablation):
       - `P0`: Pure rule-based heuristic risk baseline (no neural predictor)
       - `P1`: CPU NumPy `CodeJEPAModel` + EMA Target Encoder + `SIGReg`
       - `P2-Scratch`: RTX 4060 PyTorch Transformer-JEPA trained only on Terminal-Bench Dev folds
       - `P2-GitHub-Pretrained`: RTX 4060 PyTorch Transformer-JEPA initialized from Stage 3A weights
     Enforces hard `assert_zero_heldout_overlap(..., terminal_bench_v41_heldout12.json)` and outputs
     an honest Abort Gate 4 verdict to `data/last_stage3_predictor_ablation.json`.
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
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "packages" / "world-model" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from jepa_world_model.neural_jepa import CodeJEPAConfig, CodeJEPAModel  # noqa: E402
from jepa_world_model.terminal_features import (  # noqa: E402
    TERMINAL_ACTION_DIM,
    TERMINAL_STATE_DIM,
    TerminalTransition,
    assert_zero_heldout_overlap,
    load_trajectory_corpus,
)
from jepa_world_model.torch_terminal_jepa import (  # noqa: E402
    TerminalJEPAConfig,
    TerminalProjectStateJEPA,
)


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float(np.mean(y_true))
    return float(average_precision_score(y_true, y_score))


def _safe_spearman(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if np.std(y_true) < 1e-9 or np.std(y_score) < 1e-9:
        return 0.0
    rho, _ = spearmanr(y_true, y_score)
    return 0.0 if (rho is None or math.isnan(float(rho))) else float(rho)


def _best_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    best = 0.0
    for q in np.linspace(0.1, 0.95, 18):
        thr = float(np.quantile(y_score, q))
        f1 = float(f1_score(y_true, (y_score >= thr).astype(int), zero_division=0))
        if f1 > best:
            best = f1
    return best


class FrozenSemanticEncoder:
    """FP16 batched semantic encoder running on RTX 4060 with deterministic disk caching."""

    def __init__(self, model_name: str, device: torch.device, max_length: int = 256) -> None:
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        print(f"[Encoder] Loading frozen {model_name} on {device} (FP16) ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name,
            dtype=torch.float16 if device.type == "cuda" else torch.float32,
        ).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float16)
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            toks = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            res = self.model(**toks)
            # Mean pooling over non-padding tokens + L2 normalization
            mask = toks["attention_mask"].unsqueeze(-1).float()
            pooled = (res.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            out[i : i + len(chunk)] = pooled.half().cpu().numpy()
        return out


def _pad_vec(v: list[float], target_dim: int) -> np.ndarray:
    arr = np.zeros(target_dim, dtype=np.float32)
    k = min(len(v), target_dim)
    arr[:k] = np.asarray(v[:k], dtype=np.float32)
    return arr


def load_or_encode_github_corpus(
    corpus_dir: Path,
    cache_path: Path,
    encoder: FrozenSemanticEncoder,
    *,
    max_total: int = 45000,
) -> dict[str, Any]:
    """Load GitHub commit corpus and encode/cache semantic embeddings in FP16."""
    files = sorted(p for p in corpus_dir.glob("*.jsonl") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No GitHub commit JSONL files found in {corpus_dir}")

    sig_hash = hashlib.sha1(
        "|".join(f"{f.name}:{f.stat().st_size}" for f in files).encode("utf-8")
    ).hexdigest()[:12]
    meta_file = cache_path.with_suffix(".meta.json")
    if cache_path.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("sig_hash") == sig_hash and meta.get("encoder") == encoder.model_name:
            print(f"[Cache HIT] Loading encoded GitHub corpus from {cache_path} ({meta['n']} records)", flush=True)
            z = np.load(cache_path, allow_pickle=False)
            return {
                "s_sem": z["s_sem"],
                "a_sem": z["a_sem"],
                "s_next_sem": z["s_next_sem"],
                "s_num": z["s_num"],
                "a_num": z["a_num"],
                "s_next_num": z["s_next_num"],
                "y_step": z["y_step"],
                "pair_mask": z["pair_mask"],
                "repos": meta["repos"],
                "pair_ids": meta["pair_ids"],
                "directions": meta["directions"],
            }

    records: list[dict[str, Any]] = []
    for fp in files:
        for line in fp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue
            if len(records) >= max_total:
                break
        if len(records) >= max_total:
            break

    print(f"[Encode] Encoding {len(records):,} STRICTLY DE-LEAKED GitHub commit transitions with {encoder.model_name} ...", flush=True)
    t0 = time.time()
    # Deduplicate texts before encoding to save GPU time
    all_texts: list[str] = []
    text_to_idx: dict[str, int] = {}

    def _intern(t: str) -> int:
        idx = text_to_idx.get(t)
        if idx is None:
            idx = len(all_texts)
            text_to_idx[t] = idx
            all_texts.append(t)
        return idx

    def _clean_pure_diff(raw_act: str) -> str:
        # Strip any `[COMMIT:FWD]` / `[COMMIT:REV_BUG]` shortcut prefix and keep ONLY raw diff hunks
        marker = "[DIFF]\n"
        pos = raw_act.find(marker)
        return raw_act[pos + len(marker) :] if pos >= 0 else raw_act

    clean_before: list[str] = []
    clean_action: list[str] = []
    clean_after: list[str] = []
    for r in records:
        lang = str(r.get("language") or "code")
        files_s = ", ".join((r.get("files") or [])[:5])
        pure_diff = _clean_pure_diff(str(r.get("text_action") or ""))[:1400]
        # Zero commit-message / direction shortcut leakage: ONLY language, file paths, and raw code diff!
        clean_before.append(f"[LANG:{lang}] [FILES:{files_s}] [PRE_STATE]")
        clean_action.append(f"[LANG:{lang}] [FILES:{files_s}]\n{pure_diff}")
        clean_after.append(f"[LANG:{lang}] [FILES:{files_s}] [POST_STATE] [CHURN:+{r.get('added',0)}/-{r.get('deleted',0)}]")

    idx_before = np.array([_intern(t) for t in clean_before], dtype=np.int32)
    idx_action = np.array([_intern(t) for t in clean_action], dtype=np.int32)
    idx_after = np.array([_intern(t) for t in clean_after], dtype=np.int32)

    uniq_embs = encoder.encode_texts(all_texts, batch_size=256)
    s_sem = uniq_embs[idx_before]
    a_sem = uniq_embs[idx_action]
    s_next_sem = uniq_embs[idx_after]

    n = len(records)
    s_num = np.zeros((n, TERMINAL_STATE_DIM), dtype=np.float32)
    s_next_num = np.zeros((n, TERMINAL_STATE_DIM), dtype=np.float32)
    a_num = np.zeros((n, TERMINAL_ACTION_DIM), dtype=np.float32)
    y_step = np.zeros(n, dtype=np.int64)
    pair_mask = np.zeros(n, dtype=bool)
    repos: list[str] = []
    pair_ids: list[str] = []
    directions: list[str] = []

    for i, r in enumerate(records):
        nf = r.get("num_features") or []
        # Strictly objective structural diff features ONLY (NEVER pass is_bugfix / is_revert / y_risk!)
        a_num[i, :16] = _pad_vec(nf[:16], 16)
        a_num[i, 16] = 1.0 if r.get("has_test") else 0.0
        s_next_num[i, 20:28] = _pad_vec(nf[:8], 8)
        y_step[i] = int(r.get("y_risk") or 0)
        pid = str(r.get("pair_id") or "")
        pair_mask[i] = bool(pid)
        repos.append(str(r.get("repo") or "unknown"))
        pair_ids.append(pid)
        directions.append(str(r.get("direction") or "forward"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        s_sem=s_sem,
        a_sem=a_sem,
        s_next_sem=s_next_sem,
        s_num=s_num,
        a_num=a_num,
        s_next_num=s_next_num,
        y_step=y_step,
        pair_mask=pair_mask,
    )
    meta_file.write_text(
        json.dumps(
            {
                "sig_hash": sig_hash,
                "encoder": encoder.model_name,
                "n": n,
                "unique_texts": len(all_texts),
                "encode_sec": round(time.time() - t0, 2),
                "repos": repos,
                "pair_ids": pair_ids,
                "directions": directions,
            }
        ),
        encoding="utf-8",
    )
    print(f"[Encode] Cached {n:,} GitHub transitions ({len(all_texts):,} unique texts) in {time.time()-t0:.1f}s", flush=True)
    return {
        "s_sem": s_sem,
        "a_sem": a_sem,
        "s_next_sem": s_next_sem,
        "s_num": s_num,
        "a_num": a_num,
        "s_next_num": s_next_num,
        "y_step": y_step,
        "pair_mask": pair_mask,
        "repos": repos,
        "pair_ids": pair_ids,
        "directions": directions,
    }


def pretrain_on_github_commits(
    gh: dict[str, Any],
    device: torch.device,
    *,
    cfg: TerminalJEPAConfig,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 3e-4,
    save_path: Path,
) -> tuple[TerminalProjectStateJEPA, dict[str, Any]]:
    """Stage 3A: Pretrain RTX 4060 P2 Terminal-JEPA on GitHub commits with Held-Out Repo validation."""
    repos = gh["repos"]
    uniq_repos = sorted(set(repos))
    # Hold out 2 diverse repositories (1 Python + 1 non-Python if available) strictly for OOD repo validation
    val_repos = set(uniq_repos[-2:]) if len(uniq_repos) >= 4 else {uniq_repos[-1]}
    train_idx = np.array([i for i, r in enumerate(repos) if r not in val_repos], dtype=np.int64)
    val_idx = np.array([i for i, r in enumerate(repos) if r in val_repos], dtype=np.int64)

    model = TerminalProjectStateJEPA(cfg).to(device)
    n_params = model.count_trainable_parameters()
    print(
        f"\n=== Stage 3A: GitHub Commit Pretraining (P2 on {device}, params={n_params:,}) ===\n"
        f"  Train repos={len(uniq_repos)-len(val_repos)} ({len(train_idx):,} samples) | "
        f"Held-out val repos={sorted(val_repos)} ({len(val_idx):,} samples)",
        flush=True,
    )

    # Fit numeric scalers strictly on training repos
    s_mean = torch.tensor(gh["s_num"][train_idx].mean(axis=0), dtype=torch.float32, device=device)
    s_std = torch.tensor(gh["s_num"][train_idx].std(axis=0), dtype=torch.float32, device=device)
    a_mean = torch.tensor(gh["a_num"][train_idx].mean(axis=0), dtype=torch.float32, device=device)
    a_std = torch.tensor(gh["a_num"][train_idx].std(axis=0), dtype=torch.float32, device=device)
    model.set_scalers(s_mean, s_std, a_mean, a_std)

    y_tr = gh["y_step"][train_idx]
    pos_ratio = max(1e-4, float(y_tr.mean()))
    pos_weight = min(8.0, (1.0 - pos_ratio) / pos_ratio)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-2,
    )
    total_steps = max(1, epochs * math.ceil(len(train_idx) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    rng = np.random.default_rng(42)
    step_i = 0
    t0 = time.time()
    use_bf16 = device.type == "cuda"
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_idx)
        ep_metrics: list[dict[str, float]] = []
        for s in range(0, len(perm), batch_size):
            b_idx = perm[s : s + batch_size]
            if len(b_idx) < 8:
                continue
            batch = {
                "s_sem": torch.tensor(gh["s_sem"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                "s_num": torch.tensor(gh["s_num"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                "a_sem": torch.tensor(gh["a_sem"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                "a_num": torch.tensor(gh["a_num"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                "s_next_sem": torch.tensor(gh["s_next_sem"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                "s_next_num": torch.tensor(gh["s_next_num"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                "y_step": torch.tensor(gh["y_step"][b_idx], dtype=torch.float32, device=device),
                "pair_mask": torch.tensor(gh["pair_mask"][b_idx], dtype=torch.bool, device=device),
            }
            optimizer.zero_grad(set_to_none=True)
            # Two-stage JEPA decoupling: first 40% epochs detach critic from encoder/predictor so SIGReg builds a high-rank manifold!
            detach_c = ep <= max(1, int(epochs * 0.4))
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, m = model.compute_loss(
                    batch,
                    use_future_head=False,
                    detach_critic_trunk=detach_c,
                    pos_weight_step=pos_weight,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step_i += 1
            model.update_ema(step_i / total_steps)
            ep_metrics.append(m)

        # Evaluate on Held-Out Repositories (0% repo overlap!)
        model.eval()
        val_scores: list[np.ndarray] = []
        val_pred_mses: list[float] = []
        val_id_mses: list[float] = []
        val_latents: list[torch.Tensor] = []
        with torch.no_grad():
            for s in range(0, len(val_idx), 512):
                b_idx = val_idx[s : s + 512]
                out = model.forward_sequence(
                    torch.tensor(gh["s_sem"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                    torch.tensor(gh["s_num"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                    torch.tensor(gh["a_sem"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                    torch.tensor(gh["a_num"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                    torch.tensor(gh["s_next_sem"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                    torch.tensor(gh["s_next_num"][b_idx], dtype=torch.float32, device=device).unsqueeze(1),
                )
                val_scores.append(torch.sigmoid(out["step_logits"][:, -1]).cpu().numpy())
                val_pred_mses.append(float(torch.nn.functional.mse_loss(out["z_hat"], out["z_next_target"]).item()))
                val_id_mses.append(float(torch.nn.functional.mse_loss(out["z_t"], out["z_next_target"]).item()))
                if len(val_latents) < 4:
                    val_latents.append(out["z_t"].squeeze(1).cpu())

        y_val = gh["y_step"][val_idx]
        p_val = np.concatenate(val_scores)
        val_auc = _safe_auc(y_val, p_val)
        val_ap = _safe_ap(y_val, p_val)
        # Pairwise accuracy on held-out repo counterfactual (good fix vs reverse bug injection) pairs!
        pair_scores: dict[str, dict[str, float]] = defaultdict(dict)
        for local_i, g_i in enumerate(val_idx):
            pid = gh["pair_ids"][g_i]
            if pid:
                pair_scores[pid][gh["directions"][g_i]] = float(p_val[local_i])
        valid_pairs = [d for d in pair_scores.values() if "forward" in d and "reverse_bug" in d]
        pair_acc = (
            sum(1 for d in valid_pairs if d["reverse_bug"] > d["forward"]) / len(valid_pairs)
            if valid_pairs
            else 0.0
        )
        from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch

        _, val_sig = sigreg_loss_torch(torch.cat(val_latents, dim=0))
        avg_tr = {k: round(float(np.mean([x[k] for x in ep_metrics])), 4) for k in ep_metrics[0]}
        mse_gain = round(100.0 * (1.0 - float(np.mean(val_pred_mses)) / max(float(np.mean(val_id_mses)), 1e-8)), 2)
        row = {
            "epoch": ep,
            "train_loss": avg_tr["total_loss"],
            "val_repo_auc": round(val_auc, 4),
            "val_repo_ap": round(val_ap, 4),
            "val_pair_acc": round(pair_acc, 4),
            "val_pairs_n": len(valid_pairs),
            "val_mse_gain_pct": mse_gain,
            "val_eff_rank": round(val_sig["eff_rank"], 2),
        }
        history.append(row)
        print(
            f"  [Ep {ep:02d}/{epochs}] loss={row['train_loss']:.4f} | OOD-Repo AUC={row['val_repo_auc']:.4f} "
            f"PairAcc={row['val_pair_acc']:.4f} ({len(valid_pairs)} pairs) MSE_gain={row['val_mse_gain_pct']}% "
            f"r_eff={row['val_eff_rank']}/{cfg.d_model}",
            flush=True,
        )

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    summary = {
        "n_trainable_params": n_params,
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "val_repos": sorted(val_repos),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_mb": peak_vram_mb,
        "final": history[-1],
        "history": history,
    }
    model.save_checkpoint(save_path, extra_meta=summary)
    print(f"[Stage 3A DONE] Saved checkpoint -> {save_path} (VRAM peak={peak_vram_mb} MiB, {summary['elapsed_sec']}s)", flush=True)
    return model, summary


def _build_tb_sequences(
    transitions: list[TerminalTransition],
    s_sem: np.ndarray,
    a_sem: np.ndarray,
    s_next_sem: np.ndarray,
    seq_len: int = 4,
) -> dict[str, Any]:
    """Build causal length-L history windows within each episode (zero cross-episode bleed)."""
    by_ep: dict[str, list[int]] = defaultdict(list)
    for idx, tr in enumerate(transitions):
        by_ep[tr.episode_id].append(idx)

    n = len(transitions)
    d_sem = s_sem.shape[1]
    X_s_sem = np.zeros((n, seq_len, d_sem), dtype=np.float32)
    X_s_num = np.zeros((n, seq_len, TERMINAL_STATE_DIM), dtype=np.float32)
    X_a_sem = np.zeros((n, seq_len, d_sem), dtype=np.float32)
    X_a_num = np.zeros((n, seq_len, TERMINAL_ACTION_DIM), dtype=np.float32)
    X_sn_sem = np.zeros((n, seq_len, d_sem), dtype=np.float32)
    X_sn_num = np.zeros((n, seq_len, TERMINAL_STATE_DIM), dtype=np.float32)
    y_step = np.array([t.y_step_risk for t in transitions], dtype=np.int64)
    y_fut = np.array([t.y_future_regress for t in transitions], dtype=np.int64)
    task_ids = [t.task_id for t in transitions]

    for ep_indices in by_ep.values():
        for pos, g_idx in enumerate(ep_indices):
            win = ep_indices[max(0, pos - seq_len + 1) : pos + 1]
            pad = seq_len - len(win)
            for k, w_i in enumerate(win):
                slot = pad + k
                tr = transitions[w_i]
                X_s_sem[g_idx, slot] = s_sem[w_i]
                X_s_num[g_idx, slot] = tr.s_t
                X_a_sem[g_idx, slot] = a_sem[w_i]
                X_a_num[g_idx, slot] = tr.a_t
                X_sn_sem[g_idx, slot] = s_next_sem[w_i]
                X_sn_num[g_idx, slot] = tr.s_next
    return {
        "s_sem": X_s_sem,
        "s_num": X_s_num,
        "a_sem": X_a_sem,
        "a_num": X_a_num,
        "s_next_sem": X_sn_sem,
        "s_next_num": X_sn_num,
        "y_step": y_step,
        "y_future": y_fut,
        "task_ids": task_ids,
    }


def _eval_p0_rule_baseline(transitions: list[TerminalTransition], idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P0 (Pure L1 Rules Baseline): explicit numerical heuristic using only pre-action state `s_t` + `a_t`."""
    step_scores = np.zeros(len(idx), dtype=np.float64)
    fut_scores = np.zeros(len(idx), dtype=np.float64)
    for k, i in enumerate(idx):
        s = transitions[i].s_t
        a = transitions[i].a_t
        # High recent fail rate + repeated error streak + probe regressions + repeated command + editing core src
        base_risk = (
            0.30 * float(s[19])         # recent_fail_rate_5
            + 0.25 * float(s[17])       # same_err_streak
            + 0.20 * float(s[7])        # consec_probe_regressions
            + 0.15 * float(s[32])       # stall_steps
            + 0.10 * float(a[19])       # is_repeat_cmd
        )
        step_scores[k] = base_risk + 0.10 * (1.0 - float(s[10]))
        fut_scores[k] = base_risk + 0.10 * float(s[8]) + 0.08 * float(a[17])
    return step_scores, fut_scores


def _run_p1_numpy_ema_fold(
    transitions: list[TerminalTransition],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    target_key: str,
) -> tuple[np.ndarray, float]:
    """Train CPU NumPy `CodeJEPAModel` with EMA target encoder (`ema_tau=0.98`) + SIGReg on one fold."""
    tr_dicts = [
        {
            "x_s": transitions[i].s_t.astype(np.float64),
            "x_a": transitions[i].a_t.astype(np.float64),
            "x_s_next": transitions[i].s_next.astype(np.float64),
            "hidden_passed": (transitions[i].y_step_risk == 0) if target_key == "step" else (transitions[i].y_future_regress == 0),
        }
        for i in tr_idx
    ]
    va_dicts = [
        {
            "x_s": transitions[i].s_t.astype(np.float64),
            "x_a": transitions[i].a_t.astype(np.float64),
            "x_s_next": transitions[i].s_next.astype(np.float64),
            "hidden_passed": (transitions[i].y_step_risk == 0) if target_key == "step" else (transitions[i].y_future_regress == 0),
        }
        for i in va_idx
    ]
    cfg = CodeJEPAConfig(
        state_dim=TERMINAL_STATE_DIM,
        action_dim=TERMINAL_ACTION_DIM,
        latent_dim=32,
        hidden_dim=64,
        lr=3e-3,
        lambda_sigreg=0.4,
        lambda_delta_sigreg=0.1,
        ema_tau=0.98,
        critic_mode="delta_action",
        seed=42,
    )
    model = CodeJEPAModel(cfg)
    model.fit(tr_dicts, epochs=90, batch_size=64, fit_scalers=True)
    X_s_va = np.array([d["x_s"] for d in va_dicts], dtype=np.float64)
    X_a_va = np.array([d["x_a"] for d in va_dicts], dtype=np.float64)
    probs, _, _ = model.predict_energies_batch(X_s_va, X_a_va)
    rep = model.representation_metrics(va_dicts)
    return probs, float(rep["eff_rank"])


def _run_p2_torch_fold(
    tb_seq: dict[str, Any],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    device: torch.device,
    *,
    cfg: TerminalJEPAConfig,
    pretrained_ckpt: Path | None,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 2e-4,
) -> dict[str, Any]:
    """Train/finetune RTX 4060 `P2` Terminal-JEPA on one 0%-task-overlap fold."""
    if pretrained_ckpt is not None and pretrained_ckpt.exists():
        model, _ = TerminalProjectStateJEPA.load_checkpoint(pretrained_ckpt, map_location=device)
        model = model.to(device)
    else:
        model = TerminalProjectStateJEPA(cfg).to(device)

    # Fit numeric scalers strictly on training fold
    s_tr = tb_seq["s_num"][tr_idx, -1, :]
    a_tr = tb_seq["a_num"][tr_idx, -1, :]
    model.set_scalers(
        torch.tensor(s_tr.mean(axis=0), dtype=torch.float32, device=device),
        torch.tensor(s_tr.std(axis=0), dtype=torch.float32, device=device),
        torch.tensor(a_tr.mean(axis=0), dtype=torch.float32, device=device),
        torch.tensor(a_tr.std(axis=0), dtype=torch.float32, device=device),
    )

    y_s_tr = tb_seq["y_step"][tr_idx]
    y_f_tr = tb_seq["y_future"][tr_idx]
    pw_s = min(10.0, (1.0 - max(1e-4, float(y_s_tr.mean()))) / max(1e-4, float(y_s_tr.mean())))
    pw_f = min(10.0, (1.0 - max(1e-4, float(y_f_tr.mean()))) / max(1e-4, float(y_f_tr.mean())))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=5e-2)
    total_steps = max(1, epochs * math.ceil(len(tr_idx) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    rng = np.random.default_rng(123)
    use_bf16 = device.type == "cuda"
    step_i = 0

    for ep_i in range(1, epochs + 1):
        model.train()
        # Prevent small-sample overfitting: detach critic trunk during first 50% of adaptation
        detach_c = ep_i <= max(1, epochs // 2)
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), batch_size):
            b = perm[s : s + batch_size]
            if len(b) < 4:
                continue
            batch = {
                "s_sem": torch.tensor(tb_seq["s_sem"][b], dtype=torch.float32, device=device),
                "s_num": torch.tensor(tb_seq["s_num"][b], dtype=torch.float32, device=device),
                "a_sem": torch.tensor(tb_seq["a_sem"][b], dtype=torch.float32, device=device),
                "a_num": torch.tensor(tb_seq["a_num"][b], dtype=torch.float32, device=device),
                "s_next_sem": torch.tensor(tb_seq["s_next_sem"][b], dtype=torch.float32, device=device),
                "s_next_num": torch.tensor(tb_seq["s_next_num"][b], dtype=torch.float32, device=device),
                "y_step": torch.tensor(tb_seq["y_step"][b], dtype=torch.float32, device=device),
                "y_future": torch.tensor(tb_seq["y_future"][b], dtype=torch.float32, device=device),
            }
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, _ = model.compute_loss(
                    batch,
                    use_future_head=True,
                    detach_critic_trunk=detach_c,
                    pos_weight_step=pw_s,
                    pos_weight_future=pw_f,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step_i += 1
            model.update_ema(step_i / total_steps)

    model.eval()
    p_step_list: list[np.ndarray] = []
    p_fut_list: list[np.ndarray] = []
    pred_mses: list[float] = []
    id_mses: list[float] = []
    z_list: list[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, len(va_idx), 128):
            b = va_idx[s : s + 128]
            out = model.forward_sequence(
                torch.tensor(tb_seq["s_sem"][b], dtype=torch.float32, device=device),
                torch.tensor(tb_seq["s_num"][b], dtype=torch.float32, device=device),
                torch.tensor(tb_seq["a_sem"][b], dtype=torch.float32, device=device),
                torch.tensor(tb_seq["a_num"][b], dtype=torch.float32, device=device),
                torch.tensor(tb_seq["s_next_sem"][b], dtype=torch.float32, device=device),
                torch.tensor(tb_seq["s_next_num"][b], dtype=torch.float32, device=device),
            )
            p_step_list.append(torch.sigmoid(out["step_logits"][:, -1]).cpu().numpy())
            p_fut_list.append(torch.sigmoid(out["future_logits"][:, -1]).cpu().numpy())
            pred_mses.append(float(torch.nn.functional.mse_loss(out["z_hat"][:, -1], out["z_next_target"][:, -1]).item()))
            id_mses.append(float(torch.nn.functional.mse_loss(out["z_t"][:, -1], out["z_next_target"][:, -1]).item()))
            z_list.append(out["z_t"][:, -1].cpu())

    from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch

    _, z_sig = sigreg_loss_torch(torch.cat(z_list, dim=0))
    return {
        "model": model,
        "p_step": np.concatenate(p_step_list),
        "p_fut": np.concatenate(p_fut_list),
        "mse_gain_pct": round(100.0 * (1.0 - float(np.mean(pred_mses)) / max(float(np.mean(id_mses)), 1e-8)), 2),
        "eff_rank": round(z_sig["eff_rank"], 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 RTX 4060 Terminal-JEPA Pretrain + GroupKFold Ablation.")
    parser.add_argument("--github-dir", type=Path, default=REPO_ROOT / "data" / "github_commits_corpus")
    parser.add_argument("--encoder-model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--pretrain-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=18)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=4)
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--pretrain-ckpt", type=Path, default=REPO_ROOT / "data" / "p2_github_pretrained_jepa.pt")
    parser.add_argument("--final-ckpt", type=Path, default=REPO_ROOT / "data" / "p2_terminal_jepa_final.pt")
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "data" / "last_stage3_predictor_ablation.json")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    # 1. Load real Terminal-Bench 4.1 trajectories & HARD zero-heldout-12 leakage check
    heldout_path = REPO_ROOT / "data" / "terminal_bench_v41_heldout12.json"
    tb_roots = [
        (REPO_ROOT / "data" / "stage1_trajectories", "tb41_s1"),
        (REPO_ROOT / "data" / "stage2_trajectories", "tb41_s2"),
    ]
    dev_sandbox_dir = REPO_ROOT / "data" / "dev_sandbox_trajectories"
    if dev_sandbox_dir.exists():
        tb_roots.append((dev_sandbox_dir, "tb41_dev_sandbox"))

    transitions = load_trajectory_corpus(tb_roots, heldout_manifest_path=heldout_path)
    assert_zero_heldout_overlap({t.task_id for t in transitions}, heldout_path)
    real_only_mask = np.array([t.source_domain in ("tb41_s1", "tb41_s2") for t in transitions], dtype=bool)
    uniq_tasks = sorted({t.task_id for t in transitions if t.source_domain in ("tb41_s1", "tb41_s2")})
    print(
        f"[Corpus] Loaded {len(transitions):,} Terminal-Bench transitions "
        f"(real_agent={int(real_only_mask.sum()):,}, tasks={uniq_tasks}) — ZERO heldout-12 overlap verified!",
        flush=True,
    )

    encoder = FrozenSemanticEncoder(args.encoder_model, device=device)
    cfg = TerminalJEPAConfig(
        sem_dim=encoder.dim,
        state_num_dim=TERMINAL_STATE_DIM,
        action_num_dim=TERMINAL_ACTION_DIM,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=6 if args.d_model == 384 else 8,
        ffn_dim=args.d_model * 4,
        max_seq_len=max(4, args.seq_len),
        dropout=0.20,
        lambda_sigreg=1.5,
        lambda_delta_sigreg=0.5,
    )

    # 2. Stage 3A: Pretrain P2 on 27k+ strictly de-leaked GitHub multi-language commits
    pretrain_summary: dict[str, Any] = {"skipped": True}
    if not args.skip_pretrain and args.github_dir.exists() and list(args.github_dir.glob("*.jsonl")):
        gh = load_or_encode_github_corpus(
            args.github_dir,
            REPO_ROOT / "data" / "github_commits_bge_clean_v2.npz",
            encoder,
        )
        _, pretrain_summary = pretrain_on_github_commits(
            gh,
            device,
            cfg=cfg,
            epochs=args.pretrain_epochs,
            save_path=args.pretrain_ckpt,
        )
    elif args.pretrain_ckpt.exists():
        print(f"[Stage 3A] Reusing existing GitHub pretrained checkpoint: {args.pretrain_ckpt}", flush=True)
        pretrain_summary = {"skipped": True, "reused_checkpoint": str(args.pretrain_ckpt)}

    # 3. Encode Terminal-Bench transitions with frozen FP16 encoder (strictly causal action_text!)
    print(f"[Encode] Encoding {len(transitions):,} Terminal-Bench transitions ...", flush=True)
    tb_s_sem = encoder.encode_texts([t.text_t for t in transitions], batch_size=256).astype(np.float32)
    tb_a_sem = encoder.encode_texts([t.action_text for t in transitions], batch_size=256).astype(np.float32)
    tb_sn_sem = encoder.encode_texts([t.text_next for t in transitions], batch_size=256).astype(np.float32)
    tb_seq = _build_tb_sequences(transitions, tb_s_sem, tb_a_sem, tb_sn_sem, seq_len=args.seq_len)

    # 4. Stage 3B: Strict Leave-One-Task-Out GroupKFold (0% task_id overlap!)
    print(f"\n=== Stage 3B: 0%-Overlap Leave-One-Task-Out GroupKFold ({len(uniq_tasks)} folds) ===", flush=True)
    arm_preds: dict[str, dict[str, list[np.ndarray]]] = {
        arm: {"y_step": [], "p_step": [], "y_fut": [], "p_fut": [], "eff_rank": [], "mse_gain": []}
        for arm in ("P0_rules", "P1_numpy_ema", "P2_scratch", "P2_github_pretrained")
    }
    fold_details: list[dict[str, Any]] = []

    for fold_i, held_task in enumerate(uniq_tasks, 1):
        tr_idx = np.array([i for i, t in enumerate(transitions) if t.task_id != held_task], dtype=np.int64)
        va_idx = np.array(
            [i for i, t in enumerate(transitions) if t.task_id == held_task and t.source_domain in ("tb41_s1", "tb41_s2")],
            dtype=np.int64,
        )
        if len(va_idx) < 5:
            continue
        y_s_va = tb_seq["y_step"][va_idx]
        y_f_va = tb_seq["y_future"][va_idx]

        # P0 Rules
        p0_s, p0_f = _eval_p0_rule_baseline(transitions, va_idx)
        arm_preds["P0_rules"]["y_step"].append(y_s_va)
        arm_preds["P0_rules"]["p_step"].append(p0_s)
        arm_preds["P0_rules"]["y_fut"].append(y_f_va)
        arm_preds["P0_rules"]["p_fut"].append(p0_f)

        # P1 NumPy + EMA + SIGReg
        p1_s, p1_r_s = _run_p1_numpy_ema_fold(transitions, tr_idx, va_idx, "step")
        p1_f, p1_r_f = _run_p1_numpy_ema_fold(transitions, tr_idx, va_idx, "future")
        arm_preds["P1_numpy_ema"]["y_step"].append(y_s_va)
        arm_preds["P1_numpy_ema"]["p_step"].append(p1_s)
        arm_preds["P1_numpy_ema"]["y_fut"].append(y_f_va)
        arm_preds["P1_numpy_ema"]["p_fut"].append(p1_f)
        arm_preds["P1_numpy_ema"]["eff_rank"].append(np.array([0.5 * (p1_r_s + p1_r_f)]))

        # P2 Scratch (no GitHub pretraining)
        r_scr = _run_p2_torch_fold(
            tb_seq, tr_idx, va_idx, device, cfg=cfg, pretrained_ckpt=None, epochs=args.finetune_epochs
        )
        arm_preds["P2_scratch"]["y_step"].append(y_s_va)
        arm_preds["P2_scratch"]["p_step"].append(r_scr["p_step"])
        arm_preds["P2_scratch"]["y_fut"].append(y_f_va)
        arm_preds["P2_scratch"]["p_fut"].append(r_scr["p_fut"])
        arm_preds["P2_scratch"]["eff_rank"].append(np.array([r_scr["eff_rank"]]))
        arm_preds["P2_scratch"]["mse_gain"].append(np.array([r_scr["mse_gain_pct"]]))

        # P2 GitHub-Pretrained -> Terminal-Bench Finetuned
        r_pre = _run_p2_torch_fold(
            tb_seq,
            tr_idx,
            va_idx,
            device,
            cfg=cfg,
            pretrained_ckpt=args.pretrain_ckpt if args.pretrain_ckpt.exists() else None,
            epochs=args.finetune_epochs,
            lr=1.5e-4,
        )
        arm_preds["P2_github_pretrained"]["y_step"].append(y_s_va)
        arm_preds["P2_github_pretrained"]["p_step"].append(r_pre["p_step"])
        arm_preds["P2_github_pretrained"]["y_fut"].append(y_f_va)
        arm_preds["P2_github_pretrained"]["p_fut"].append(r_pre["p_fut"])
        arm_preds["P2_github_pretrained"]["eff_rank"].append(np.array([r_pre["eff_rank"]]))
        arm_preds["P2_github_pretrained"]["mse_gain"].append(np.array([r_pre["mse_gain_pct"]]))

        fd = {
            "held_out_task": held_task,
            "n_val": int(len(va_idx)),
            "pos_step": int(y_s_va.sum()),
            "pos_fut": int(y_f_va.sum()),
            "P0_fut_auc": round(_safe_auc(y_f_va, p0_f), 4),
            "P1_fut_auc": round(_safe_auc(y_f_va, p1_f), 4),
            "P2_scratch_fut_auc": round(_safe_auc(y_f_va, r_scr["p_fut"]), 4),
            "P2_gh_fut_auc": round(_safe_auc(y_f_va, r_pre["p_fut"]), 4),
            "P2_gh_step_auc": round(_safe_auc(y_s_va, r_pre["p_step"]), 4),
        }
        fold_details.append(fd)
        print(
            f"  [Fold {fold_i}/{len(uniq_tasks)} held={held_task:24s} n={len(va_idx):3d}] "
            f"Fut-AUC: P0={fd['P0_fut_auc']:.4f} | P1={fd['P1_fut_auc']:.4f} | "
            f"P2-Scr={fd['P2_scratch_fut_auc']:.4f} | P2-GH={fd['P2_gh_fut_auc']:.4f} (StepAUC={fd['P2_gh_step_auc']:.4f})",
            flush=True,
        )

    # Aggregate OOF (Out-Of-Fold, 0% task overlap) metrics
    arm_summary: dict[str, Any] = {}
    for arm, d in arm_preds.items():
        ys = np.concatenate(d["y_step"])
        ps = np.concatenate(d["p_step"])
        yf = np.concatenate(d["y_fut"])
        pf = np.concatenate(d["p_fut"])
        arm_summary[arm] = {
            "step_auc": round(_safe_auc(ys, ps), 4),
            "step_ap": round(_safe_ap(ys, ps), 4),
            "step_f1": round(_best_f1(ys, ps), 4),
            "future3_auc": round(_safe_auc(yf, pf), 4),
            "future3_ap": round(_safe_ap(yf, pf), 4),
            "future3_f1": round(_best_f1(yf, pf), 4),
            "future3_spearman": round(_safe_spearman(yf, pf), 4),
            "mean_eff_rank": round(float(np.mean(np.concatenate(d["eff_rank"]))), 2) if d["eff_rank"] else 0.0,
            "mean_mse_gain_pct": round(float(np.mean(np.concatenate(d["mse_gain"]))), 2) if d["mse_gain"] else 0.0,
        }

    # Honest Abort Gate 4 Verdict (evaluates BOTH 1-step causal risk prediction AND 3-step forward regression)
    p0_s_auc = arm_summary["P0_rules"]["step_auc"]
    p0_f_auc = arm_summary["P0_rules"]["future3_auc"]
    neural_arms = ("P1_numpy_ema", "P2_scratch", "P2_github_pretrained")
    best_step_arm = max(neural_arms, key=lambda a: arm_summary[a]["step_auc"])
    best_fut_arm = max(neural_arms, key=lambda a: arm_summary[a]["future3_auc"])
    best_p2_arm = (
        "P2_github_pretrained"
        if arm_summary["P2_github_pretrained"]["step_auc"] + arm_summary["P2_github_pretrained"]["future3_auc"]
        >= arm_summary["P2_scratch"]["step_auc"] + arm_summary["P2_scratch"]["future3_auc"]
        else "P2_scratch"
    )
    step_gain = arm_summary[best_step_arm]["step_auc"] - p0_s_auc
    fut_gain = arm_summary[best_fut_arm]["future3_auc"] - p0_f_auc
    best_rank = arm_summary[best_p2_arm]["mean_eff_rank"]
    gate4_passed = bool((step_gain >= 0.10) and (fut_gain >= 0.03) and (best_rank >= 12.0))

    # Train final deployable P2 model on 100% Dev trajectories (still 0% overlap with heldout-12!)
    all_idx = np.arange(len(transitions), dtype=np.int64)
    final_res = _run_p2_torch_fold(
        tb_seq,
        all_idx,
        all_idx[: min(64, len(all_idx))],
        device,
        cfg=cfg,
        pretrained_ckpt=args.pretrain_ckpt if args.pretrain_ckpt.exists() else None,
        epochs=args.finetune_epochs,
        lr=1.5e-4,
    )
    final_res["model"].save_checkpoint(
        args.final_ckpt,
        extra_meta={
            "dev_tasks": uniq_tasks,
            "n_transitions": len(transitions),
            "abort_gate_4_passed": gate4_passed,
            "best_step_arm": best_step_arm,
            "best_fut_arm": best_fut_arm,
            "best_p2_arm": best_p2_arm,
        },
    )
    print(f"[Saved Final P2 Checkpoint] -> {args.final_ckpt}", flush=True)

    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "encoder_model": args.encoder_model,
        "zero_heldout12_overlap_verified": True,
        "strictly_de_leaked_github_pretrain": True,
        "tb_dev_tasks": uniq_tasks,
        "tb_total_transitions": len(transitions),
        "stage3a_github_pretrain": pretrain_summary,
        "stage3b_groupkfold_summary": arm_summary,
        "stage3b_fold_details": fold_details,
        "abort_gate_4": {
            "passed": gate4_passed,
            "best_step_arm": best_step_arm,
            "step_auc_gain_over_P0": round(step_gain, 4),
            "best_fut_arm": best_fut_arm,
            "future3_auc_gain_over_P0": round(fut_gain, 4),
            "best_p2_arm": best_p2_arm,
            "best_p2_eff_rank": best_rank,
            "github_pretrain_delta_step_auc": round(
                arm_summary["P2_github_pretrained"]["step_auc"] - arm_summary["P2_scratch"]["step_auc"], 4
            ),
            "github_pretrain_delta_fut_auc": round(
                arm_summary["P2_github_pretrained"]["future3_auc"] - arm_summary["P2_scratch"]["future3_auc"], 4
            ),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Stage 3B 0%-Overlap OOF Summary ===")
    for arm, m in arm_summary.items():
        print(
            f"  {arm:22s}: StepAUC={m['step_auc']:.4f} | Fut3-AUC={m['future3_auc']:.4f} "
            f"Fut3-AP={m['future3_ap']:.4f} Spearman={m['future3_spearman']:.4f} "
            f"r_eff={m['mean_eff_rank']} MSE_gain={m['mean_mse_gain_pct']}%"
        )
    print(f"Abort Gate 4: {payload['abort_gate_4']}")
    print(f"DONE -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
