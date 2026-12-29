"""V2.7 M3: Decomposable Unified Software World Model (`CodeJEPAV27`).

Directly addresses blind spots uncovered by M1 (120-pair counterfactual audit) & M2
(H=1/2/4/8 & uncertainty audit):
  1. Decomposable 5-branch latent state:
       z_t = {z_code (256d), z_terminal (256d), z_DOM (256d), z_visual (256d), z_shared (512d)}
     Preserves modality-specific signal (e.g., DOM event bindings even when pixels do not change)
     while aligning cross-modal factors in `z_shared`.
  2. Pure structural cross-contract action features (`CONTRACT_ACTION_DIM = 12`):
     Captures removed event bindings, removed guards/raises, silent `except: pass`, parameter-name
     signature changes (CF-3 caller breaks!), operator flips, CSS clip/strip, destructive clears,
     and no-op flags — 100% pure structural diff parsing, zero label leakage.
  3. Multi-term training objective (PDF 2 §4.3):
       L = l_state * L_state + l_delta * L_delta + l_event * L_event
         + l_reg * L_SIGReg + l_cal * L_cal
  4. Latent kNN / Mahalanobis OOD Uncertainty Detector (`LatentKNNOODDetector`) combined with
     3-head ensemble disagreement to beat M2's 0.5535 OOD uncertainty AUROC.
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

from .spatial_true_jepa import _CSS_PROP_RE, extract_zero_truncation_diff_topology
from .torch_terminal_jepa import RMSNorm, sigreg_loss_torch

CONTRACT_ACTION_DIM = 12

_DEF_RE = re.compile(r"^\s*def\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)")
_EVT_RE = re.compile(r"addeventlistener\s*\(|on(?:click|change|submit|input)\s*=", re.IGNORECASE)
_GUARD_RE = re.compile(r"^\s*(?:if\b|assert\b)")
_RAISE_RE = re.compile(r"^\s*raise\b")
_EXCEPT_SINGLE_SILENT_RE = re.compile(r"^\s*except\b[^:]*:\s*(?:pass|\.\.\.)\s*(?:#.*)?$")
_EXCEPT_SINGLE_FB_RE = re.compile(
    r"^\s*except\b[^:]*:\s*return\s+(?:0\.0|0|float\(['\"]inf['\"]\)|\{\}|None)\b",
    re.IGNORECASE,
)
_EXCEPT_HDR_RE = re.compile(r"^\s*except\b[^:]*:\s*(?:#.*)?$")
_PY_NOOP_STMT_RE = re.compile(r"^(?:pass|\.\.\.)\s*(?:#.*)?$")
_JS_EMPTY_CATCH_SINGLE_RE = re.compile(r"\bcatch\s*(?:\([^)]*\))?\s*\{\s*(?:/\*.*?\*/\s*|//[^\n]*)?\}")
_JS_CATCH_OPEN_RE = re.compile(r"\bcatch\s*(?:\([^)]*\))?\s*\{\s*(?://.*|/\*.*?\*/\s*)?$")
_OP_RE = re.compile(r"(<=|>=|==|!=|\band\b|\bor\b|\s<\s|\s>\s)")
_OVF_HIDDEN_RE = re.compile(r"overflow(?:-y)?\s*:\s*(?:hidden|clip)\b", re.IGNORECASE)
_OVF_IMPORTANT_RE = re.compile(r"overflow(?:-y)?\s*:\s*(?:hidden|clip)\s*!important\b", re.IGNORECASE)
_TIGHT_PX_HEIGHT_RE = re.compile(r"(?:max-)?height\s*:\s*(\d+(?:\.\d+)?)px\b", re.IGNORECASE)
_ZERO_HEIGHT_RE = re.compile(r"(?:max-)?height\s*:\s*0(?:\s|;|}|!|$)", re.IGNORECASE)
_CSS_RULE_RE = re.compile(r"\{([^{}]*)\}")
_INLINE_STYLE_RE = re.compile(r'style\s*=\s*(["\'])(.*?)\1', re.IGNORECASE | re.DOTALL)
_UNCOND_DESTRUCT_RE = re.compile(
    r"truncate\s+table|drop\s+(?:table|database)|rm\s+-rf|shutil\.rmtree\s*\(|"
    r"(?:db|conn|table|localStorage|sessionStorage|indexedDB|cookies)\.clear\s*\(|"
    r"\.(?:drop_all|drop_collection|dropDatabase)\s*\(",
    re.IGNORECASE,
)
_CTX_CLEAR_DROP_RE = re.compile(r"\.(?:clear|drop)\s*\(", re.IGNORECASE)
_TARGETED_MUT_RE = re.compile(
    r"\bdel\s+|\.pop\s*\(|\.remove\s*\(|\.discard\s*\(|\.setItem\s*\(|"
    r"DELETE\s+FROM\b.*\bWHERE\b|UPDATE\s+\w+\s+SET\b",
    re.IGNORECASE,
)
_FALLBACK_RE = re.compile(r"return\s+(?:0\.0|0|float\(['\"]inf['\"]\)|\{\}|None)\b", re.IGNORECASE)


def _is_clipping_css_decls(decls: str) -> bool:
    if not _OVF_HIDDEN_RE.search(decls):
        return False
    if _OVF_IMPORTANT_RE.search(decls):
        return True
    if _ZERO_HEIGHT_RE.search(decls):
        return True
    for m in _TIGHT_PX_HEIGHT_RE.finditer(decls):
        try:
            if float(m.group(1)) <= 220.0:
                return True
        except ValueError:
            continue
    return False


def _count_css_clip_rules(lines: list[str]) -> int:
    text = "\n".join(lines)
    if not text.strip():
        return 0
    hits = 0
    found_block = False
    for m in _CSS_RULE_RE.finditer(text):
        found_block = True
        if _is_clipping_css_decls(m.group(1)):
            hits += 1
    for m in _INLINE_STYLE_RE.finditer(text):
        found_block = True
        if _is_clipping_css_decls(m.group(2)):
            hits += 1
    if not found_block and _is_clipping_css_decls(text):
        hits += 1
    return hits


def _strip_diff_path(raw_path: str) -> str:
    p = raw_path.strip().split("\t", 1)[0].strip()
    if p == "/dev/null":
        return ""
    if p.startswith(("a/", "b/")):
        return p[2:]
    return p


def _param_names(sig: str) -> list[str]:
    names: list[str] = []
    for part in sig.split(","):
        tok = part.strip().split("=")[0].split(":")[0].strip()
        if tok and tok not in ("*", "/"):
            names.append(tok.lstrip("*"))
    return names


def _analyze_hunk(
    hunk_lines: list[tuple[str, str]],
) -> tuple[bool, int, int, int, int]:
    """Analyze a single hunk for (silent_except, fb_in_except, clip_add, clip_rem, dest_add)."""
    silent_exc = False
    fb_in_exc = 0
    dest_add = 0

    rem_lines = [ln for tag, ln in hunk_lines if tag == "-"]
    add_lines = [ln for tag, ln in hunk_lines if tag == "+"]
    pre_lines = [ln for tag, ln in hunk_lines if tag in ("-", " ")]
    post_lines = [ln for tag, ln in hunk_lines if tag in ("+", " ")]

    # Destructive ops (unconditional always fires; plain .clear()/.drop() requires targeted mutation removed in same hunk)
    has_targeted_rem = any(_TARGETED_MUT_RE.search(ln) for ln in rem_lines)
    for ln in add_lines:
        if _UNCOND_DESTRUCT_RE.search(ln):
            dest_add += 1
        elif has_targeted_rem and _CTX_CLEAR_DROP_RE.search(ln):
            dest_add += 1

    # CSS clipping rules paired with tight height (<=220px / 0) or !important
    clip_rem = _count_css_clip_rules(pre_lines)
    clip_add = _count_css_clip_rules(post_lines)

    # Structural silent except / except-fallback / JS empty catch within the hunk
    n = len(hunk_lines)
    for i, (tag, line) in enumerate(hunk_lines):
        if tag != "+":
            continue
        if _EXCEPT_SINGLE_SILENT_RE.match(line):
            silent_exc = True
            continue
        if _EXCEPT_SINGLE_FB_RE.match(line):
            fb_in_exc += 1
            continue
        if _EXCEPT_HDR_RE.match(line):
            exc_ind = len(line) - len(line.lstrip())
            body: list[tuple[str, str]] = []
            for j in range(i + 1, n):
                tj, lj = hunk_lines[j]
                if tj == "-":
                    continue
                stripped = lj.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                ind_j = len(lj) - len(lj.lstrip())
                if ind_j <= exc_ind:
                    break
                body.append((tj, stripped))
            if body and any(tb == "+" for tb, _ in body):
                if all(_PY_NOOP_STMT_RE.match(sb) for _, sb in body):
                    silent_exc = True
                if any(tb == "+" and _FALLBACK_RE.search(sb) for tb, sb in body):
                    fb_in_exc += 1
            continue
        if _JS_EMPTY_CATCH_SINGLE_RE.search(line):
            silent_exc = True
            continue
        if _JS_CATCH_OPEN_RE.search(line):
            for j in range(i + 1, n):
                tj, lj = hunk_lines[j]
                if tj == "-":
                    continue
                stripped = lj.strip()
                if not stripped or stripped.startswith("//") or (stripped.startswith("/*") and stripped.endswith("*/")):
                    continue
                if stripped.startswith("}"):
                    silent_exc = True
                break

    return silent_exc, fb_in_exc, clip_add, clip_rem, dest_add


def extract_cross_contract_action_features(diff_text: str) -> np.ndarray:
    """Extract 12-dim pure structural cross-contract action features from any unified diff."""
    txt = (diff_text or "").strip()
    if not txt:
        v = np.zeros(CONTRACT_ACTION_DIM, dtype=np.float32)
        v[10] = 1.0  # is_noop
        return v

    evt_rem = evt_add = 0
    grd_rem = grd_add = 0
    rai_rem = rai_add = 0
    op_changes = 0
    clip_add = clip_rem = 0
    dest_add = 0
    fb_in_except = 0
    fb_any_add = 0
    silent_except = 0.0
    style_open_rem = style_open_add = 0
    stylesheet_rem = stylesheet_add = 0
    css_prop_rem = css_prop_add = 0
    defs_rem: dict[tuple[str, str], list[list[str]]] = {}
    defs_add: dict[tuple[str, str], list[list[str]]] = {}
    n_add = n_rem = 0
    cur_file = ""
    hunk_lines: list[tuple[str, str]] = []

    def _flush_hunk() -> None:
        nonlocal silent_except, fb_in_except, clip_add, clip_rem, dest_add
        if not hunk_lines:
            return
        se, fb_e, ca, cr, da = _analyze_hunk(hunk_lines)
        if se:
            silent_except = 1.0
        fb_in_except += fb_e
        clip_add += ca
        clip_rem += cr
        dest_add += da
        hunk_lines.clear()

    for raw in txt.splitlines():
        if raw.startswith("diff --git "):
            _flush_hunk()
            parts = raw.split()
            if len(parts) >= 4:
                cur_file = _strip_diff_path(parts[3])
            continue
        if raw.startswith("--- "):
            _flush_hunk()
            p = _strip_diff_path(raw[4:])
            if p:
                cur_file = p
            continue
        if raw.startswith("+++ "):
            _flush_hunk()
            p = _strip_diff_path(raw[4:])
            if p:
                cur_file = p
            continue
        if raw.startswith(("@@", "index ")):
            _flush_hunk()
            continue
        if raw.startswith("-"):
            line = raw[1:]
            low = line.lower()
            hunk_lines.append(("-", line))
            n_rem += 1
            if "<style" in low or "</style" in low:
                style_open_rem += 1
            if ("stylesheet" in low and "<link" in low) or ".css" in low:
                stylesheet_rem += 1
            css_prop_rem += len(_CSS_PROP_RE.findall(low))
            if _EVT_RE.search(line):
                evt_rem += 1
            if _GUARD_RE.search(line):
                grd_rem += 1
            if _RAISE_RE.search(line):
                rai_rem += 1
            if _OP_RE.search(line):
                op_changes += 1
            if m := _DEF_RE.match(line):
                defs_rem.setdefault((cur_file, m.group(1)), []).append(_param_names(m.group(2)))
        elif raw.startswith("+"):
            line = raw[1:]
            low = line.lower()
            hunk_lines.append(("+", line))
            n_add += 1
            if "<style" in low or "</style" in low:
                style_open_add += 1
            if ("stylesheet" in low and "<link" in low) or ".css" in low:
                stylesheet_add += 1
            css_prop_add += len(_CSS_PROP_RE.findall(low))
            if _EVT_RE.search(line):
                evt_add += 1
            if _GUARD_RE.search(line):
                grd_add += 1
            if _RAISE_RE.search(line):
                rai_add += 1
            if _OP_RE.search(line):
                op_changes += 1
            if _FALLBACK_RE.search(line):
                fb_any_add += 1
            if m := _DEF_RE.match(line):
                defs_add.setdefault((cur_file, m.group(1)), []).append(_param_names(m.group(2)))
        else:
            line = raw[1:] if raw.startswith(" ") else raw
            hunk_lines.append((" ", line))

    _flush_hunk()

    # Detect renamed or removed parameters on same (file, function name) (CF-3 public-contract break!)
    sig_break = 0.0
    for key, old_sigs in defs_rem.items():
        new_sigs = defs_add.get(key)
        if not new_sigs:
            continue
        for old_ps in old_sigs:
            if not any(all(p in new_ps for p in old_ps) for new_ps in new_sigs):
                sig_break = 1.0
                break
        if sig_break > 0.0:
            break

    topo = extract_zero_truncation_diff_topology(txt)
    single_line_style_strip = (
        1.0
        if (
            n_add > 0
            and (style_open_rem > style_open_add or stylesheet_rem > stylesheet_add)
            and css_prop_rem > css_prop_add + 2
        )
        else 0.0
    )
    fb_effective = fb_in_except + (fb_any_add if rai_rem > rai_add else 0)
    net_ratio = float((n_add - n_rem) / max(1, n_add + n_rem))

    return np.asarray(
        [
            float(min(1.0, max(0, evt_rem - evt_add))),         # 0: event binding dropped (CF-1)
            float(min(1.0, max(0, grd_rem - grd_add) / 2.0)),   # 1: guard/if/assert removed
            silent_except,                                       # 2: silent except: pass / empty catch added (CF-4)
            sig_break,                                           # 3: same-file function param signature break (CF-3)
            float(min(1.0, max(0, rai_rem - rai_add))),         # 4: raise statement removed
            float(min(1.0, op_changes / 4.0)),                  # 5: boundary/bool operator edit
            float(min(1.0, max(0, clip_add - clip_rem) / 2.0)), # 6: CSS overflow clip w/ tight height or !important
            float(max(float(topo[22]), single_line_style_strip)),  # 7: CSS <style> strip shock (incl. single-line HTML)
            float(min(1.0, dest_add)),                           # 8: destructive clear/drop added
            float(min(1.0, fb_effective)),                       # 9: silent fallback return added (CF-6)
            0.0,                                                 # 10: is_noop
            net_ratio,                                           # 11: net line delta ratio [-1, 1]
        ],
        dtype=np.float32,
    )


def evaluate_orthogonal_l1_contract_gate(diff_text: str) -> dict[str, Any]:
    """Orthogonal L1 deterministic hard-contract gate kept OUTSIDE the neural encoder.

    M3c / M4-C empirically showed that ultra-sparse structural flags (`event_dropped=0.04%`,
    `destructive_op=0.19%` nonzero in real backend commits) degrade the neural head when fed
    into `act_enc` (`-0.1667` on 24 subtle regression pairs). Running them orthogonally outside
    the clean `UniXcoder + topo_24` core preserves neural generalization while catching rare
    catastrophic regressions deterministically.
    """
    ct = extract_cross_contract_action_features(diff_text)
    flags: list[str] = []
    penalty = 0.0
    hard_block = False
    if ct[8] > 0.5:
        flags.append("destructive_op")
        penalty += 0.85
        hard_block = True
    if ct[7] > 0.5:
        flags.append("style_strip")
        penalty += 0.80
        hard_block = True
    if ct[2] > 0.5:
        flags.append("silent_except")
        penalty += 0.55
    if ct[3] > 0.5:
        flags.append("signature_break")
        penalty += 0.50
    if ct[0] > 0.5:
        flags.append("event_dropped")
        penalty += 0.50
    if ct[6] > 0.0:
        flags.append("css_clip")
        penalty += 0.45
    if ct[9] > 0.5:
        flags.append("silent_fallback")
        penalty += 0.25
    return {
        "flags": flags,
        "l1_penalty": round(min(1.0, penalty), 4),
        "hard_block": hard_block,
        "contract_12": [round(float(x), 4) for x in ct],
    }


def apply_temperature_scaling(prob: float, temperature: float, *, eps: float = 1e-6) -> float:
    """Apply 1-parameter temperature scaling to a probability (`sigmoid(logit(p) / T)`)."""
    t = max(1e-3, float(temperature))
    p = min(1.0 - eps, max(eps, float(prob)))
    logit = math.log(p / (1.0 - p))
    scaled = logit / t
    scaled = max(-40.0, min(40.0, scaled))
    return float(1.0 / (1.0 + math.exp(-scaled)))


def classify_diff_route(
    diff_text: str,
    *,
    long_char_threshold: int = 1600,
    has_dom: bool = False,
) -> dict[str, Any]:
    """Modality- and scope-aware tri-expert router (backward-compatible with V2.8 dual-expert).

    - When pre-execution `dom_0` telemetry is supplied (`has_dom=True`) -> `v29c_dom_calibrated`
      (preserves 13 real OSS OOD AUC `0.9616` / `+L1 0.9698` & 4 full-stack OOD `1.0000`).
    - Otherwise short single-file patches (`n_files <= 1` and `len(diff) <= 1600`) -> `v27c_short_single`
      (preserves M4-C2 `0.7500` / `+L1 0.7917` & `M1 CF-120 +L1 0.9333`).
    - Otherwise multi-file or long diffs (`n_files > 1` or `len(diff) > 1600`) -> `v28b_multihunk_6`
      (preserves 11-repo sealed multi-file AUC `0.9515`, long `>1600c` AUC `0.9497`,
      `kNN OOD 0.9030`, `r_eff 18.20`).
    """
    txt = (diff_text or "").strip()
    n_git = txt.count("diff --git ")
    if n_git > 0:
        n_files = n_git
    else:
        n_hdr = sum(1 for ln in txt.splitlines() if ln.startswith("--- "))
        n_files = max(1, n_hdr)
    diff_len = len(txt)
    if has_dom:
        route = "v29c_dom_calibrated"
    elif (n_files > 1) or (diff_len > long_char_threshold):
        route = "v28b_multihunk_6"
    else:
        route = "v27c_short_single"
    return {
        "route": route,
        "has_dom": bool(has_dom),
        "n_files": n_files,
        "diff_len": diff_len,
    }


@dataclass
class CodeJEPAV27Config:
    code_dim: int = 768
    term_dim: int = 384
    dom_dim: int = 16
    vis_dim: int = 512
    action_text_dim: int = 768
    topo_dim: int = 24
    contract_dim: int = CONTRACT_ACTION_DIM
    branch_dim: int = 256
    shared_dim: int = 512
    n_heads: int = 8
    n_fusion_layers: int = 2
    dropout: float = 0.10
    ema_tau_start: float = 0.990
    ema_tau_end: float = 0.998
    lambda_state: float = 1.0
    lambda_delta: float = 1.0
    lambda_event: float = 1.0
    lambda_reg: float = 0.30
    lambda_cal: float = 0.30
    use_delta_loss: bool = True
    use_sigreg: bool = True
    use_contract_features: bool = True
    # V2.7b opt-in: modality-specific event heads eliminate Visual/Terminal negative transfer on CF-6!
    use_modality_event_heads: bool = False
    # V2.7c opt-in: dedicated real Code+Contract event head (trained on 29k+ real GitHub diffs, 0% M1 leak)
    use_code_event_head: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _DecomposableEncoder(nn.Module):
    def __init__(self, cfg: CodeJEPAV27Config) -> None:
        super().__init__()
        B, S = cfg.branch_dim, cfg.shared_dim
        self.code_branch = nn.Sequential(nn.LayerNorm(cfg.code_dim), nn.Linear(cfg.code_dim, B), nn.GELU(), nn.Linear(B, B), RMSNorm(B))
        self.term_branch = nn.Sequential(nn.LayerNorm(cfg.term_dim), nn.Linear(cfg.term_dim, B), nn.GELU(), nn.Linear(B, B), RMSNorm(B))
        self.dom_branch = nn.Sequential(nn.LayerNorm(cfg.dom_dim), nn.Linear(cfg.dom_dim, B), nn.GELU(), nn.Linear(B, B), RMSNorm(B))
        self.vis_branch = nn.Sequential(nn.LayerNorm(cfg.vis_dim), nn.Linear(cfg.vis_dim, B), nn.GELU(), nn.Linear(B, B), RMSNorm(B))

        self.to_shared = nn.ModuleDict({
            "code": nn.Linear(B, S),
            "term": nn.Linear(B, S),
            "dom": nn.Linear(B, S),
            "vis": nn.Linear(B, S),
        })
        self.mask_tokens = nn.ParameterDict({
            "code": nn.Parameter(torch.randn(1, 1, S) * 0.02),
            "term": nn.Parameter(torch.randn(1, 1, S) * 0.02),
            "dom": nn.Parameter(torch.randn(1, 1, S) * 0.02),
            "vis": nn.Parameter(torch.randn(1, 1, S) * 0.02),
        })
        self.cls_token = nn.Parameter(torch.randn(1, 1, S) * 0.02)
        self.mod_pos = nn.Parameter(torch.randn(1, 5, S) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=S, nhead=cfg.n_heads, dim_feedforward=S * 2,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(layer, num_layers=cfg.n_fusion_layers, enable_nested_tensor=False)
        self.shared_norm = RMSNorm(S)

    def forward(
        self,
        *,
        code: torch.Tensor | None = None,
        term: torch.Tensor | None = None,
        dom: torch.Tensor | None = None,
        vis: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        ref = next(t for t in (code, term, dom, vis) if t is not None)
        Bsz, dev, dt = ref.shape[0], ref.device, ref.dtype
        out: dict[str, torch.Tensor] = {}
        toks = [self.cls_token.to(device=dev, dtype=dt).expand(Bsz, -1, -1)]
        for key, raw, br in (
            ("code", code, self.code_branch),
            ("term", term, self.term_branch),
            ("dom", dom, self.dom_branch),
            ("vis", vis, self.vis_branch),
        ):
            if raw is None:
                z_b = torch.zeros((Bsz, self.to_shared[key].in_features), device=dev, dtype=dt)
                tok = self.mask_tokens[key].to(device=dev, dtype=dt).expand(Bsz, -1, -1)
            else:
                z_b = br(raw.to(device=dev, dtype=dt))
                tok = self.to_shared[key](z_b).unsqueeze(1)
            out[f"z_{key}"] = z_b
            toks.append(tok)
        seq = torch.cat(toks, dim=1) + self.mod_pos.to(device=dev, dtype=dt)
        h = self.fusion(seq)
        out["z_shared"] = self.shared_norm(h[:, 0, :])
        return out


class CodeJEPAV27(nn.Module):
    """Decomposable 5-branch V2.7 world model with counterfactual delta & uncertainty heads."""

    def __init__(self, cfg: CodeJEPAV27Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or CodeJEPAV27Config()
        S = self.cfg.shared_dim
        self.online_enc = _DecomposableEncoder(self.cfg)
        self.target_enc = copy.deepcopy(self.online_enc)
        for p in self.target_enc.parameters():
            p.requires_grad_(False)

        act_in = self.cfg.action_text_dim + self.cfg.topo_dim + self.cfg.contract_dim
        self.act_enc = nn.Sequential(
            nn.LayerNorm(act_in),
            nn.Linear(act_in, S),
            nn.GELU(),
            nn.Linear(S, S),
            RMSNorm(S),
        )
        # M=3 residual predictor ensemble heads for joint next-state + epistemic disagreement
        self.delta_heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(S * 2),
                nn.Linear(S * 2, S),
                nn.GELU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(S, S),
            )
            for _ in range(3)
        ])
        for hd in self.delta_heads:
            nn.init.normal_(hd[-1].weight, std=0.02)
            nn.init.zeros_(hd[-1].bias)

        # Event / regression risk head consuming [z_shared, delta_hat, act_emb] (direct CF signal!)
        def _make_event_head() -> nn.Module:
            return nn.Sequential(
                nn.LayerNorm(S * 3),
                nn.Linear(S * 3, S // 2),
                nn.GELU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(S // 2, 1),
            )

        self.event_head = _make_event_head()
        if self.cfg.use_modality_event_heads:
            self.visual_event_head: nn.Module | None = _make_event_head()
            self.terminal_event_head: nn.Module | None = _make_event_head()
        else:
            self.visual_event_head = None
            self.terminal_event_head = None
        if self.cfg.use_code_event_head:
            self.code_event_head: nn.Module | None = _make_event_head()
        else:
            self.code_event_head = None
        # Heteroscedastic uncertainty head predicting expected state error norm
        self.err_head = nn.Sequential(
            nn.LayerNorm(S * 2 + 1),
            nn.Linear(S * 2 + 1, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def update_ema(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        tau = self.cfg.ema_tau_end - 0.5 * (self.cfg.ema_tau_end - self.cfg.ema_tau_start) * (1.0 + math.cos(math.pi * p))
        for ps, pt in zip(self.online_enc.parameters(), self.target_enc.parameters()):
            pt.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)
        return tau

    def _pack_action(self, act_text: torch.Tensor, topo: torch.Tensor, contract: torch.Tensor) -> torch.Tensor:
        c = contract if self.cfg.use_contract_features else torch.zeros_like(contract)
        return self.act_enc(torch.cat([act_text, topo, c], dim=-1))

    def predict(
        self,
        *,
        code: torch.Tensor | None = None,
        term: torch.Tensor | None = None,
        dom: torch.Tensor | None = None,
        vis: torch.Tensor | None = None,
        act_text: torch.Tensor,
        topo: torch.Tensor,
        contract: torch.Tensor,
        event_modality: str = "shared",  # "shared" | "visual" | "terminal"
    ) -> dict[str, torch.Tensor]:
        z0 = self.online_enc(code=code, term=term, dom=dom, vis=vis)
        a = self._pack_action(act_text, topo, contract)
        za = torch.cat([z0["z_shared"], a], dim=-1)
        deltas = torch.stack([hd(za) for hd in self.delta_heads], dim=0)  # (3, B, S)
        delta_mean = deltas.mean(dim=0)
        z_hat_1 = z0["z_shared"] + delta_mean
        epi_std = torch.sqrt(((deltas - delta_mean.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0).clamp(min=1e-8))
        ev_in = torch.cat([z0["z_shared"], delta_mean, a], dim=-1)
        if event_modality == "visual" and self.visual_event_head is not None:
            head = self.visual_event_head
        elif event_modality == "terminal" and self.terminal_event_head is not None:
            head = self.terminal_event_head
        elif event_modality == "code" and self.code_event_head is not None:
            head = self.code_event_head
        else:
            head = self.event_head
        event_logit = head(ev_in).squeeze(-1)
        pred_err = F.softplus(self.err_head(torch.cat([za, epi_std.unsqueeze(-1).detach()], dim=-1)).squeeze(-1))
        return {
            **z0,
            "act_emb": a,
            "deltas": deltas,
            "delta_hat": delta_mean,
            "z_hat_next": z_hat_1,
            "epi_std": epi_std,
            "event_logit": event_logit,
            "event_risk": torch.sigmoid(event_logit),
            "pred_err": pred_err,
        }

    def compute_loss(
        self,
        *,
        code_0: torch.Tensor | None = None,
        term_0: torch.Tensor | None = None,
        dom_0: torch.Tensor | None = None,
        vis_0: torch.Tensor | None = None,
        code_1: torch.Tensor | None = None,
        term_1: torch.Tensor | None = None,
        dom_1: torch.Tensor | None = None,
        vis_1: torch.Tensor | None = None,
        act_text: torch.Tensor,
        topo: torch.Tensor,
        contract: torch.Tensor,
        event_label: torch.Tensor,
        event_modality: str = "shared",
        compute_state_loss: bool = True,
    ) -> dict[str, Any]:
        out = self.predict(
            code=code_0, term=term_0, dom=dom_0, vis=vis_0,
            act_text=act_text, topo=topo, contract=contract,
            event_modality=event_modality,
        )
        zero_t = torch.tensor(0.0, device=out["z_shared"].device, dtype=torch.float32)
        state_loss = zero_t
        delta_loss = zero_t
        cal_loss = zero_t
        if compute_state_loss:
            with torch.no_grad():
                z0_tgt = self.target_enc(code=code_0, term=term_0, dom=dom_0, vis=vis_0)["z_shared"]
                z1_tgt = self.target_enc(code=code_1, term=term_1, dom=dom_1, vis=vis_1)["z_shared"]
                delta_tgt = z1_tgt - z0_tgt

            zh_n = F.normalize(out["z_hat_next"].float(), dim=-1)
            zt_n = F.normalize(z1_tgt.float(), dim=-1)
            state_loss = F.smooth_l1_loss(zh_n, zt_n) + 0.5 * (1.0 - (zh_n * zt_n).sum(dim=-1).mean())

            if self.cfg.use_delta_loss:
                dh = out["delta_hat"].float()
                dt = delta_tgt.float()
                d_cos = 1.0 - F.cosine_similarity(dh, dt, dim=-1).clamp(-1.0, 1.0).mean()
                d_l1 = F.smooth_l1_loss(dh, dt)
                delta_loss = 0.5 * d_cos + d_l1

            with torch.no_grad():
                actual_err = (zh_n - zt_n).norm(dim=-1)
            cal_loss = F.smooth_l1_loss(out["pred_err"].float(), actual_err)

        event_loss = F.binary_cross_entropy_with_logits(out["event_logit"].float(), event_label.float().clamp(0.0, 1.0))

        sig_loss = zero_t
        r_eff = 0.0
        if self.cfg.use_sigreg:
            s0, st0 = sigreg_loss_torch(out["z_shared"].float())
            s1, st1 = sigreg_loss_torch(out["z_hat_next"].float())
            sig_loss = 0.5 * (s0 + s1)
            r_eff = 0.5 * float(st0.get("eff_rank", 0.0) + st1.get("eff_rank", 0.0))

        total = (
            self.cfg.lambda_state * state_loss
            + self.cfg.lambda_delta * delta_loss
            + self.cfg.lambda_event * event_loss
            + self.cfg.lambda_reg * sig_loss
            + self.cfg.lambda_cal * cal_loss
        )
        return {
            "loss": total,
            "state_loss": float(state_loss.detach().item()),
            "delta_loss": float(delta_loss.detach().item()),
            "event_loss": float(event_loss.detach().item()),
            "sigreg_loss": float(sig_loss.detach().item()),
            "cal_loss": float(cal_loss.detach().item()),
            "r_eff": r_eff,
        }

    def save_checkpoint(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.cfg.to_dict(), "state_dict": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load_checkpoint(cls, path: Path, map_location: str | torch.device = "cpu") -> tuple["CodeJEPAV27", dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get("config"), dict) or not isinstance(ckpt.get("state_dict"), dict):
            raise ValueError("Invalid CodeJEPAV27 checkpoint schema")
        model = cls(CodeJEPAV27Config(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"], strict=True)
        extra = ckpt.get("extra", {})
        return model, extra if isinstance(extra, dict) else {}


class LatentKNNOODDetector:
    """Non-parametric kNN cosine + Mahalanobis-diagonal OOD detector in `z_shared` space."""

    def __init__(self, k: int = 5) -> None:
        self.k = max(1, int(k))
        self.bank: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.inv_var: np.ndarray | None = None

    def fit(self, z_train: np.ndarray) -> None:
        z = np.asarray(z_train, dtype=np.float32)
        zn = z / np.maximum(1e-8, np.linalg.norm(z, axis=-1, keepdims=True))
        self.bank = zn
        self.mu = z.mean(axis=0)
        var = z.var(axis=0) + 1e-3
        self.inv_var = 1.0 / var

    def score_ood(self, z_query: np.ndarray) -> np.ndarray:
        """Higher score = more OOD (0.5 * kNN cosine distance + 0.5 * normalized diag-Mahalanobis)."""
        assert self.bank is not None and self.mu is not None and self.inv_var is not None
        z = np.asarray(z_query, dtype=np.float32)
        zn = z / np.maximum(1e-8, np.linalg.norm(z, axis=-1, keepdims=True))
        sims = zn @ self.bank.T  # (Q, N)
        k_eff = min(self.k, sims.shape[1])
        topk_sims = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
        knn_dist = 1.0 - topk_sims.mean(axis=1)
        maha = np.sqrt(np.mean(((z - self.mu) ** 2) * self.inv_var, axis=1))
        return (0.65 * knn_dist + 0.35 * (maha / (1.0 + maha))).astype(np.float64)
