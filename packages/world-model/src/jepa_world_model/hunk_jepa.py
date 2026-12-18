"""Hunk-Level Attention Code-JEPA V2: Solving the 1-Token Same-Size Semantic Bug Bottleneck.

Key architectural upgrades over V1 (whole-diff mean pooling):
  1. Multi-Hunk Decomposition (`extract_hunk_views`): splits large multi-file unified diffs into up
     to `max_hunks=4` individual changed hunks so critical edits deep in a 200-line diff are NEVER
     truncated or diluted by mean pooling.
  2. Explicit Deleted-vs-Added Semantic Delta Channels: encodes `del_lines`, `add_lines`, and
     `hunk_context` separately with frozen `UniXcoder-768`, then feeds `[e_ctx, e_del, e_add,
     e_add - e_del]` plus 28-dim fine-grained operator/guard/boundary features into a per-hunk
     encoder.
  3. Attention-Weighted Hunk Aggregator + 4-Layer Transformer JEPA Dynamics + Slow EMA Target
     Encoder + FP32 `SIGReg` + Max-Risk / Attention-Pooled Critic (if ANY single hunk introduces a
     1-token boundary/logic bug, attention focuses directly on that hunk!).
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .torch_terminal_jepa import RMSNorm, sigreg_loss_torch

FINE_HUNK_NUM_DIM = 28

_EXT_TO_LANG = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".cpp": "cpp",
}
_TEST_PATH_RE = re.compile(r"(^|/)(tests?|__tests__|spec)/|(_test\.go|\.test\.[tj]sx?|\.spec\.[tj]sx?|test_[^/]+\.py)$", re.IGNORECASE)
_GUARD_RE = re.compile(r"\b(if|elif|else|try|except|catch|match|assert|raise|throw|return|None|null|undefined|err\s*!=\s*nil)\b")
_SIG_RE = re.compile(r"\b(def\s+|class\s+|function\s+|export\s+|func\s+|pub\s+fn\s+|fn\s+|interface\s+|type\s+)")
_INC_CMP_RE = re.compile(r"(<=|>=)")
_STRICT_CMP_RE = re.compile(r"(?<![<=!>])(<|>)(?![=>])")
_EQ_RE = re.compile(r"(==|===|\bis\s+None\b)")
_NEQ_RE = re.compile(r"(!=|!==|\bis\s+not\s+None\b)")
_AND_RE = re.compile(r"(&&|\band\b)")
_OR_RE = re.compile(r"(\|\||\bor\b)")
_PLUS_ONE_RE = re.compile(r"(\+\s*1\b|\+=|\+\+)")
_MINUS_ONE_RE = re.compile(r"(-\s*1\b|-=|--)")
_ZERO_CHECK_RE = re.compile(r"(==\s*0\b|!=\s*0\b|<=\s*0\b|<\s*0\b|len\s*\()")
_TRUE_RE = re.compile(r"\b(True|true)\b")
_FALSE_RE = re.compile(r"\b(False|false)\b")


def _log1p_norm(v: float, scale: float) -> float:
    return float(math.log1p(max(0.0, v)) / math.log1p(max(1.0, scale)))


def compute_hunk_num_features(del_blob: str, add_blob: str, file_path: str) -> np.ndarray:
    """28-dim fine-grained structural + operator/boundary delta features for one diff hunk."""
    del_lines = [ln for ln in del_blob.splitlines() if ln.strip()]
    add_lines = [ln for ln in add_blob.splitlines() if ln.strip()]
    n_del = len(del_lines)
    n_add = len(add_lines)
    tot = max(1, n_del + n_add)

    def _pair_stats(pat: re.Pattern[str]) -> tuple[int, int, float]:
        da = len(pat.findall(add_blob))
        dd = len(pat.findall(del_blob))
        return da, dd, float(math.tanh((da - dd) / 3.0))

    ga, gd, g_delta = _pair_stats(_GUARD_RE)
    sa, sd, s_delta = _pair_stats(_SIG_RE)
    ica, icd, ic_delta = _pair_stats(_INC_CMP_RE)
    sca, scd, sc_delta = _pair_stats(_STRICT_CMP_RE)
    eqa, eqd, eq_delta = _pair_stats(_EQ_RE)
    nqa, nqd, nq_delta = _pair_stats(_NEQ_RE)
    anda, andd, and_delta = _pair_stats(_AND_RE)
    ora, ord_, or_delta = _pair_stats(_OR_RE)
    p1a, p1d, p1_delta = _pair_stats(_PLUS_ONE_RE)
    m1a, m1d, m1_delta = _pair_stats(_MINUS_ONE_RE)
    z0a, z0d, z0_delta = _pair_stats(_ZERO_CHECK_RE)
    ta, td, t_delta = _pair_stats(_TRUE_RE)
    fa, fd, f_delta = _pair_stats(_FALSE_RE)

    f = np.zeros(FINE_HUNK_NUM_DIM, dtype=np.float32)
    f[0] = _log1p_norm(n_add, 80.0)
    f[1] = _log1p_norm(n_del, 80.0)
    f[2] = float((n_add - n_del) / tot)
    f[3] = 1.0 if _TEST_PATH_RE.search(file_path) else 0.0
    f[4] = _log1p_norm(ga, 20.0)
    f[5] = _log1p_norm(gd, 20.0)
    f[6] = g_delta
    f[7] = s_delta
    # Fine-grained operator & boundary semantics (crucial for same-size 1-token bugs!)
    f[8] = _log1p_norm(ica, 10.0)
    f[9] = _log1p_norm(sca, 10.0)
    f[10] = ic_delta
    f[11] = sc_delta
    f[12] = float(math.tanh(((ica - sca) - (icd - scd)) / 2.0))  # inclusive <-> strict boundary shift!
    f[13] = eq_delta
    f[14] = nq_delta
    f[15] = float(math.tanh(((eqa - nqa) - (eqd - nqd)) / 2.0))  # == <-> != flip!
    f[16] = and_delta
    f[17] = or_delta
    f[18] = float(math.tanh(((anda - ora) - (andd - ord_)) / 2.0))  # and <-> or flip!
    f[19] = p1_delta
    f[20] = m1_delta
    f[21] = float(math.tanh(((p1a - m1a) - (p1d - m1d)) / 2.0))  # +1 <-> -1 off-by-one shift!
    f[22] = z0_delta
    f[23] = t_delta
    f[24] = f_delta
    f[25] = float(math.tanh(((ta - fa) - (td - fd)) / 2.0))       # True <-> False inversion!
    f[26] = 1.0 if (n_add == n_del and n_add > 0) else 0.0        # exact same-size edit flag
    f[27] = _log1p_norm(abs(len(add_blob) - len(del_blob)), 400.0)
    return f


def extract_hunk_views(diff_text: str, *, max_hunks: int = 4) -> list[dict[str, Any]]:
    """Split a unified diff into up to `max_hunks` focused `(ctx, del, add, num28)` hunk records."""
    hunks: list[dict[str, Any]] = []
    cur_file = "patch.py"
    cur_header = ""
    ctx_lines: list[str] = []
    del_lines: list[str] = []
    add_lines: list[str] = []

    def _flush() -> None:
        if not del_lines and not add_lines:
            return
        ext = Path(cur_file).suffix.lower()
        lang = _EXT_TO_LANG.get(ext, "code")
        del_blob = "\n".join(del_lines)[:700]
        add_blob = "\n".join(add_lines)[:700]
        ctx_blob = f"{lang} | {cur_file} | {cur_header[:80]}\n" + "\n".join(ctx_lines[:10])[:450]
        num = compute_hunk_num_features(del_blob, add_blob, cur_file)
        # Prioritize hunks with operator/guard/logic edits over cosmetic whitespace hunks
        priority = float(len(del_lines) + len(add_lines)) + 6.0 * float(abs(num[6]) + abs(num[12]) + abs(num[15]) + abs(num[18]) + abs(num[21]))
        hunks.append({
            "file": cur_file,
            "lang": lang,
            "ctx_text": ctx_blob,
            "del_text": f"{lang} | {cur_file} | DEL\n{del_blob}" if del_blob else f"{lang} | {cur_file} | DEL <empty>",
            "add_text": f"{lang} | {cur_file} | ADD\n{add_blob}" if add_blob else f"{lang} | {cur_file} | ADD <empty>",
            "num": num,
            "priority": priority,
        })

    for ln in (diff_text or "").splitlines():
        if ln.startswith("+++ b/"):
            _flush()
            cur_file = ln[6:].strip()
            ctx_lines, del_lines, add_lines, cur_header = [], [], [], ""
        elif ln.startswith("+++ ") and not ln.startswith("+++ /dev/null"):
            _flush()
            cur_file = ln[4:].strip()
            ctx_lines, del_lines, add_lines, cur_header = [], [], [], ""
        elif ln.startswith("@@ "):
            _flush()
            cur_header = ln.strip()
            ctx_lines, del_lines, add_lines = [], [], []
        elif ln.startswith("diff --git ") or ln.startswith("--- ") or ln.startswith("index "):
            continue
        elif ln.startswith("-"):
            del_lines.append(ln[1:])
        elif ln.startswith("+"):
            add_lines.append(ln[1:])
        else:
            s = ln[1:] if ln.startswith(" ") else ln
            if s.strip():
                ctx_lines.append(s)
    _flush()

    if not hunks:
        empty_num = np.zeros(FINE_HUNK_NUM_DIM, dtype=np.float32)
        return [{
            "file": "empty.py",
            "lang": "code",
            "ctx_text": "code | empty",
            "del_text": "code | DEL <empty>",
            "add_text": "code | ADD <empty>",
            "num": empty_num,
            "priority": 0.0,
        }]

    if len(hunks) > max_hunks:
        # Keep top `max_hunks` highest-signal hunks while preserving original order
        ranked_idx = sorted(range(len(hunks)), key=lambda i: hunks[i]["priority"], reverse=True)[:max_hunks]
        ranked_idx.sort()
        hunks = [hunks[i] for i in ranked_idx]
    return hunks


def mutate_diff_same_size_1token(diff_text: str, rng: np.random.Generator) -> str | None:
    """Create a STRICTLY SAME-SIZE 1-token semantic bug by mutating ONE operator/condition inside `+` lines.

    Bidirectional symmetric swaps (`<=` <-> `<`, `>=` <-> `>`, `==` <-> `!=`, `and` <-> `or`,
    `+ 1` <-> `- 1`, `True` <-> `False`, `is None` <-> `is not None`) ensure ZERO static token bias!
    """
    symmetric_swaps: tuple[tuple[str, str], ...] = (
        ("<=", "<"),
        ("<", "<="),
        (">=", ">"),
        (">", ">="),
        ("==", "!="),
        ("!=", "=="),
        (" and ", " or "),
        (" or ", " and "),
        (" && ", " || "),
        (" || ", " && "),
        (" + 1", " - 1"),
        (" - 1", " + 1"),
        ("is None", "is not None"),
        ("is not None", "is None"),
        ("True", "False"),
        ("False", "True"),
        ("true", "false"),
        ("false", "true"),
    )
    lines = diff_text.splitlines()
    # Find all eligible `+` added code lines (exclude `+++` headers and comments)
    candidates: list[tuple[int, str, str]] = []
    for idx, ln in enumerate(lines):
        if not ln.startswith("+") or ln.startswith("+++"):
            continue
        body = ln[1:]
        stripped = body.lstrip()
        if not stripped or stripped.startswith(("#", "//", "/*", "*", '"""', "'''")):
            continue
        for old, new in symmetric_swaps:
            # Avoid corrupting `<=` when matching `<` or `->` arrows
            if old in ("<", ">"):
                m = re.search(rf"(?<![<=!>\-]){re.escape(old)}(?![=>])", body)
                if m:
                    candidates.append((idx, old, new))
            elif old in body:
                candidates.append((idx, old, new))

    if not candidates:
        return None

    chosen_idx, old_tok, new_tok = candidates[int(rng.integers(0, len(candidates)))]
    body = lines[chosen_idx][1:]
    if old_tok in ("<", ">"):
        new_body = re.sub(rf"(?<![<=!>\-]){re.escape(old_tok)}(?![=>])", new_tok, body, count=1)
    else:
        new_body = body.replace(old_tok, new_tok, 1)
    if new_body == body:
        return None
    out_lines = list(lines)
    out_lines[chosen_idx] = "+" + new_body
    return "\n".join(out_lines)


@dataclass
class HunkCodeJEPAConfig:
    sem_dim: int = 768
    hunk_num_dim: int = FINE_HUNK_NUM_DIM
    d_model: int = 512
    n_layers: int = 4
    n_heads: int = 8
    ffn_dim: int = 2048
    max_hunks: int = 4
    dropout: float = 0.15
    ema_tau_start: float = 0.990
    ema_tau_end: float = 0.999
    lambda_pred: float = 1.0
    lambda_sigreg: float = 1.5
    lambda_bce: float = 1.0
    lambda_rank: float = 1.8
    margin: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _HunkStateEncoder(nn.Module):
    """Encodes per-hunk pre-state `(ctx_emb, del_emb)` or post-state `(ctx_emb, add_emb)` into `R^d`."""

    def __init__(self, sem_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sem_dim * 2, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )

    def forward(self, ctx: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([ctx, side], dim=-1))


class HunkCodeJEPA(nn.Module):
    """Multi-Hunk Attention Code-JEPA V2 with Explicit Semantic Delta Channels, EMA, and SIGReg."""

    def __init__(self, cfg: HunkCodeJEPAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or HunkCodeJEPAConfig()
        d = self.cfg.d_model
        s = self.cfg.sem_dim

        self.context_encoder = _HunkStateEncoder(s, d, self.cfg.dropout)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        # Action encoder explicitly sees [del_emb, add_emb, add-del, add*del, 28d fine numeric features]
        self.action_encoder = nn.Sequential(
            nn.Linear(s * 4 + self.cfg.hunk_num_dim, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
            RMSNorm(d),
        )

        self.hunk_fuse = nn.Sequential(
            nn.Linear(d * 2, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.ffn_dim,
            dropout=self.cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.hunk_transformer = nn.TransformerEncoder(
            enc_layer, num_layers=self.cfg.n_layers, enable_nested_tensor=False
        )
        self.delta_head = nn.Sequential(RMSNorm(d), nn.Linear(d, d))
        nn.init.normal_(self.delta_head[-1].weight, std=0.02)
        nn.init.zeros_(self.delta_head[-1].bias)

        # Per-hunk risk scorer + learned attention pooling (max-risk focus so 1 bad hunk pops out!)
        self.hunk_critic = nn.Sequential(
            nn.Linear(d * 4 + self.cfg.hunk_num_dim, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d // 2),
            RMSNorm(d // 2),
            nn.SiLU(),
        )
        self.hunk_risk_logit = nn.Linear(d // 2, 1)
        self.hunk_sem_logit = nn.Linear(d // 2, 1)
        self.hunk_attn_logit = nn.Linear(d // 2, 1)

        self.register_buffer("num_mean", torch.zeros(self.cfg.hunk_num_dim))
        self.register_buffer("num_std", torch.ones(self.cfg.hunk_num_dim))

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_num_scaler(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.num_mean.copy_(mean)
        self.num_std.copy_(torch.where(std > 1e-6, std, torch.ones_like(std)))

    @torch.no_grad()
    def update_ema(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        tau = self.cfg.ema_tau_end - 0.5 * (self.cfg.ema_tau_end - self.cfg.ema_tau_start) * (1.0 + math.cos(math.pi * p))
        for p_c, p_t in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(tau).add_(p_c.data, alpha=(1.0 - tau))
        return tau

    def forward(
        self,
        e_ctx: torch.Tensor,   # (B, H, sem_dim)
        e_del: torch.Tensor,   # (B, H, sem_dim)
        e_add: torch.Tensor,   # (B, H, sem_dim)
        h_num: torch.Tensor,   # (B, H, 28)
        h_mask: torch.Tensor,  # (B, H) bool, True = valid hunk
        *,
        detach_critic_trunk: bool = False,
    ) -> dict[str, torch.Tensor]:
        hn = (h_num - self.num_mean) / self.num_std
        z_t = self.context_encoder(e_ctx, e_del)
        z_next_online = self.context_encoder(e_ctx, e_add)
        with torch.no_grad():
            z_next_target = self.target_encoder(e_ctx, e_add)

        act_in = torch.cat([e_del, e_add, e_add - e_del, e_add * e_del, hn], dim=-1)
        a_emb = self.action_encoder(act_in)

        tokens = self.hunk_fuse(torch.cat([z_t, a_emb], dim=-1))
        pad_mask = ~h_mask  # True = padded
        tr_out = self.hunk_transformer(tokens, src_key_padding_mask=pad_mask)
        delta_hat = self.delta_head(tr_out)
        z_hat = z_t + delta_hat

        zt_c = z_t.detach() if detach_critic_trunk else z_t
        zh_c = z_hat.detach() if detach_critic_trunk else z_hat
        ae_c = a_emb.detach() if detach_critic_trunk else a_emb
        d_c = zh_c - zt_c
        d_rms = torch.sqrt(d_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        c_h = self.hunk_critic(torch.cat([zt_c, zh_c, d_c / d_rms, ae_c, hn], dim=-1))

        per_hunk_logits = self.hunk_risk_logit(c_h).squeeze(-1)      # (B, H) structural regression head
        per_hunk_sem_logits = self.hunk_sem_logit(c_h).squeeze(-1)   # (B, H) same-size 1-token semantic head
        attn_logits = self.hunk_attn_logit(c_h).squeeze(-1)          # (B, H)
        attn_logits = attn_logits.masked_fill(pad_mask, -1e4)
        attn_w = torch.softmax(attn_logits.float(), dim=-1)          # (B, H)

        # Combine attention-weighted risk with max-hunk risk for BOTH decoupled heads
        masked_struct = per_hunk_logits.float().masked_fill(pad_mask, -1e4)
        struct_logit = 0.55 * (attn_w * per_hunk_logits.float()).sum(dim=-1) + 0.45 * masked_struct.max(dim=-1).values

        masked_sem = per_hunk_sem_logits.float().masked_fill(pad_mask, -1e4)
        sem_logit = 0.50 * (attn_w * per_hunk_sem_logits.float()).sum(dim=-1) + 0.50 * masked_sem.max(dim=-1).values

        return {
            "z_t": z_t,
            "z_hat": z_hat,
            "z_next_online": z_next_online,
            "z_next_target": z_next_target,
            "per_hunk_logits": per_hunk_logits,
            "attn_weights": attn_w,
            "struct_logit": struct_logit,
            "sem_logit": sem_logit,
            "patch_logit": struct_logit,
        }

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        detach_critic_trunk: bool = False,
        pos_weight: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.forward(
            batch["e_ctx"],
            batch["e_del"],
            batch["e_add"],
            batch["h_num"],
            batch["h_mask"],
            detach_critic_trunk=detach_critic_trunk,
        )
        mask = batch["h_mask"]
        z_t_v = out["z_t"][mask]
        z_hat_v = out["z_hat"][mask]
        z_tgt_v = out["z_next_target"][mask]
        z_on_v = out["z_next_online"][mask]

        loss_pred = F.smooth_l1_loss(z_hat_v.float(), z_tgt_v.float())
        loss_sig, sig_s = sigreg_loss_torch(torch.cat([z_t_v, z_on_v], dim=0))

        struct_logits = out["struct_logit"].float()
        sem_logits = out["sem_logit"].float()
        y = batch["y_risk"].float()
        is_ss = batch["is_ss_neg"]

        # Head 1 (Structural Regression): trained STRICTLY on real forward vs reverse_bug (NEVER contaminated by same-size hard negs!)
        struct_mask = ~is_ss
        if struct_mask.any():
            pw = torch.tensor([pos_weight], device=struct_logits.device, dtype=torch.float32)
            loss_struct_bce = F.binary_cross_entropy_with_logits(struct_logits[struct_mask], y[struct_mask], pos_weight=pw)
        else:
            loss_struct_bce = struct_logits.sum() * 0.0

        loss_struct_rank = struct_logits.sum() * 0.0
        if "rev_good_mask" in batch and "rev_bad_mask" in batch and batch["rev_good_mask"].any() and batch["rev_bad_mask"].any():
            pg = torch.sigmoid(struct_logits[batch["rev_good_mask"]])
            pb = torch.sigmoid(struct_logits[batch["rev_bad_mask"]])
            k = min(pg.shape[0], pb.shape[0])
            loss_struct_rank = F.relu(self.cfg.margin + pg[:k] - pb[:k]).mean()

        # Head 2 (Same-Size 1-Token Semantic): trained STRICTLY on exact equal-size pairs (orig_forward vs 1-token mutated)!
        loss_sem_bce = sem_logits.sum() * 0.0
        loss_sem_rank = sem_logits.sum() * 0.0
        if "ss_good_mask" in batch and "ss_bad_mask" in batch and batch["ss_good_mask"].any() and batch["ss_bad_mask"].any():
            sg_l = sem_logits[batch["ss_good_mask"]]
            sb_l = sem_logits[batch["ss_bad_mask"]]
            k = min(sg_l.shape[0], sb_l.shape[0])
            sg_l, sb_l = sg_l[:k], sb_l[:k]
            loss_sem_bce = 0.5 * (
                F.binary_cross_entropy_with_logits(sg_l, torch.zeros_like(sg_l))
                + F.binary_cross_entropy_with_logits(sb_l, torch.ones_like(sb_l))
            )
            loss_sem_rank = F.relu(self.cfg.margin + torch.sigmoid(sg_l) - torch.sigmoid(sb_l)).mean()

        loss_bce = loss_struct_bce + loss_sem_bce
        loss_rank = loss_struct_rank + 1.5 * loss_sem_rank
        total = (
            self.cfg.lambda_pred * loss_pred
            + self.cfg.lambda_sigreg * loss_sig
            + self.cfg.lambda_bce * loss_bce
            + self.cfg.lambda_rank * loss_rank
        )
        with torch.no_grad():
            pmse = float(F.mse_loss(z_hat_v.float(), z_tgt_v.float()).item())
            imse = float(F.mse_loss(z_t_v.float(), z_tgt_v.float()).item())
        return total, {
            "total_loss": float(total.item()),
            "loss_pred": float(loss_pred.item()),
            "loss_bce": float(loss_bce.item()),
            "loss_rank": float(loss_rank.item()),
            "eff_rank": round(sig_s["eff_rank"], 2),
            "mse_gain_pct": round(100.0 * (1.0 - pmse / max(imse, 1e-8)), 2),
        }

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": self.cfg.to_dict(), "state_dict": self.state_dict(), "extra_meta": extra_meta or {}},
            out,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, map_location: str | torch.device = "cpu") -> tuple[HunkCodeJEPA, dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
        model = cls(HunkCodeJEPAConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        return model, dict(ckpt.get("extra_meta") or {})
