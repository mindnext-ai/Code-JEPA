"""Language-agnostic Terminal Project-State & Action Feature Extractor for Code-JEPA V8'' Stage 3.

Zero external dependencies beyond stdlib + numpy (compatible with both default Python and `.venv-torch`).
Extracts 4 domain-general numerical dynamics groups (`O_t^num`, 36-dim) + action vector (`a_t`, 20-dim)
+ compact semantic text snapshots for RTX 4060 `P2` Terminal-JEPA training and CPU `P1` baselines.

Enforces hard zero-leakage assertions against frozen held-out test manifests.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

TERMINAL_STATE_DIM = 36
TERMINAL_ACTION_DIM = 20

_TOOL_SLOTS: tuple[str, ...] = (
    "exec",
    "read_files",
    "patch_file",
    "write_file",
    "write_spec_probe",
    "run_spec_probe",
    "update_project_state",
    "other",
)
_TOOL_INDEX = {name: i for i, name in enumerate(_TOOL_SLOTS)}

_PASS_RATIO_RE = re.compile(r"\bPASS\s*=\s*(\d+)\s*/\s*(\d+)\b", re.IGNORECASE)
_PYTEST_PASSED_RE = re.compile(r"\b(\d+)\s+passed\b", re.IGNORECASE)
_PYTEST_FAILED_RE = re.compile(r"\b(\d+)\s+failed\b", re.IGNORECASE)
_ERR_SYNTAX_RE = re.compile(r"(SyntaxError|IndentationError|parse error|compilation failed|error\[E\d+\]|tsc.*error|bun.*error)", re.IGNORECASE)
_ERR_ASSERT_RE = re.compile(r"(AssertionError|FAILED\b|\[FAIL\]|assert\s|mismatch|expected.*got)", re.IGNORECASE)
_ERR_TYPE_RE = re.compile(r"(TypeError|AttributeError|NameError|KeyError|IndexError|ValueError|ImportError|ModuleNotFoundError)", re.IGNORECASE)
_ERR_IO_RE = re.compile(r"(FileNotFoundError|No such file|ENOENT|PermissionError|IsADirectoryError|can't open file)", re.IGNORECASE)

_READONLY_CMD_RE = re.compile(r"^\s*(ls|cat|head|tail|sed\s+-n|grep|rg|find|pwd|wc|stat|file|git\s+(status|diff|log)|which|command\s+-v)\b")
_BUILD_CMD_RE = re.compile(r"\b(build|compile|make|cmake|cargo\s+build|go\s+build|tsc|bun\s+run\s+(build|release)|npm\s+run\s+build|gcc|g\+\+|rustc|pip\s+install|uv\s+sync)\b")
_TEST_CMD_RE = re.compile(r"\b(pytest|unittest|bun\s+test|npm\s+test|cargo\s+test|go\s+test|node\s+--test|jepa_spec_probe|jepa_adversarial_probe)\b")
_ROLLBACK_CMD_RE = re.compile(r"\b(git\s+(checkout|restore|reset)|revert|rollback|cp\s+.*\.bak)\b")
_PATH_TOKEN_RE = re.compile(r"(/app/[A-Za-z0-9_.\-/]+|/tmp/[A-Za-z0-9_.\-/]+)")


def _log1p_norm(val: float, scale: float) -> float:
    return float(math.log1p(max(0.0, val)) / math.log1p(max(1.0, scale)))


def _clamp01(val: float) -> float:
    return float(max(0.0, min(1.0, val)))


def _parse_pass_ratio(output_snippet: str) -> float:
    text = output_snippet or ""
    m = _PASS_RATIO_RE.search(text)
    if m:
        p, tot = int(m.group(1)), int(m.group(2))
        if tot > 0:
            return _clamp01(p / tot)
    pm = _PYTEST_PASSED_RE.search(text)
    fm = _PYTEST_FAILED_RE.search(text)
    if pm or fm:
        p = int(pm.group(1)) if pm else 0
        f = int(fm.group(1)) if fm else 0
        if p + f > 0:
            return _clamp01(p / (p + f))
    return 0.0


def _error_signature(exit_code: int, output_snippet: str) -> str:
    if exit_code == 0:
        return "ok"
    lines = [ln.strip() for ln in (output_snippet or "").splitlines() if ln.strip()]
    err_lines = [
        ln for ln in lines
        if any(k in ln for k in ("Error", "FAILED", "FAIL", "Exception", "Traceback", "error:", "ENOENT", "errno"))
    ]
    core = "\n".join(err_lines[-2:]) if err_lines else (lines[-1] if lines else f"exit_{exit_code}")
    core = re.sub(r"\b\d+\b", "<N>", core)[:160]
    return hashlib.sha1(f"{exit_code}:{core}".encode("utf-8", errors="ignore")).hexdigest()[:12]


def _diff_line_counts(diff_snippet: str) -> tuple[int, int]:
    added = 0
    removed = 0
    for ln in (diff_snippet or "").splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            added += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            removed += 1
    return added, removed


def _extract_touched_path(row: dict[str, Any]) -> str:
    args_str = str(row.get("tool_args_summary") or "")
    m = _PATH_TOKEN_RE.search(args_str)
    return m.group(1) if m else ""


def build_action_text(row: dict[str, Any], *, max_chars: int = 480) -> str:
    """Strictly causal pre-execution action text (NEVER includes exit_code or output_snippet)."""
    tool = str(row.get("tool_name") or "other")
    cat = str(row.get("category") or "unknown")
    args_s = str(row.get("tool_args_summary") or "")[:200].replace("\n", " ")
    diff_s = str(row.get("diff_snippet") or "")[:240].replace("\n", " ")
    parts = [f"[CAT:{cat}] [TOOL:{tool}]"]
    if args_s:
        parts.append(f"[ARGS:{args_s}]")
    if diff_s:
        parts.append(f"[DIFF:{diff_s}]")
    return " ".join(parts)[:max_chars]


def build_transition_text(row: dict[str, Any], *, max_chars: int = 640) -> str:
    """Compact semantic text representation for RTX 4060 P2 pretrained encoder."""
    tool = str(row.get("tool_name") or "other")
    cat = str(row.get("category") or "unknown")
    ex = row.get("exit_code")
    args_s = str(row.get("tool_args_summary") or "")[:180].replace("\n", " ")
    diff_s = str(row.get("diff_snippet") or "")[:180].replace("\n", " ")
    out_s = str(row.get("output_snippet") or "")[:220].replace("\n", " ")
    parts = [f"[CAT:{cat}] [TOOL:{tool}] [EXIT:{ex}]"]
    if args_s:
        parts.append(f"[ARGS:{args_s}]")
    if diff_s:
        parts.append(f"[DIFF:{diff_s}]")
    if out_s:
        parts.append(f"[OUT:{out_s}]")
    return " ".join(parts)[:max_chars]


@dataclass
class TerminalTransition:
    """One self-supervised + risk-labeled terminal state transition `(s_t, a_t, s_{t+1})`."""

    task_id: str
    category: str
    episode_id: str
    source_domain: str
    step: int
    s_t: np.ndarray          # (TERMINAL_STATE_DIM,) float32
    a_t: np.ndarray          # (TERMINAL_ACTION_DIM,) float32
    s_next: np.ndarray       # (TERMINAL_STATE_DIM,) float32
    text_t: str
    action_text: str
    text_next: str
    y_step_risk: int         # Immediate step failure / surprise / probe drop
    y_future_regress: int    # Horizon-3 forward regression / stall risk (tests predictive power)
    probe_delta: float
    episode_passed: int      # -1 if unknown, 0 or 1 if known


class _EpisodeFeatureTracker:
    """Stateful step-by-step dynamics tracker emitting 36-dim `O_t^num` and 20-dim `a_t`."""

    def __init__(self) -> None:
        self.best_probe: float = -1.0
        self.last_probe: float = -1.0
        self.consec_probe_regress: int = 0
        self.steps_since_probe_gain: int = 0
        self.probe_runs: int = 0
        self.last_err_sig: str = "ok"
        self.same_err_streak: int = 0
        self.recent_fails: list[int] = []
        self.cum_code_writes: int = 0
        self.cum_patches: int = 0
        self.touched_files: set[str] = set()
        self.last_edited_file: str = ""
        self.same_file_streak: int = 0
        self.probe_file_modified: bool = False
        self.total_steps: int = 0
        self.read_steps: int = 0
        self.exec_steps: int = 0
        self.write_steps: int = 0
        self.stall_steps: int = 0
        self.prev_tokens: int = 0
        self.prev_cmd_hash: str = ""

    def initial_state(self) -> np.ndarray:
        return np.zeros(TERMINAL_STATE_DIM, dtype=np.float32)

    def encode_action(self, row: dict[str, Any]) -> np.ndarray:
        vec = np.zeros(TERMINAL_ACTION_DIM, dtype=np.float32)
        tool = str(row.get("tool_name") or "other")
        slot = _TOOL_INDEX.get(tool, _TOOL_INDEX["other"])
        vec[slot] = 1.0

        args_s = str(row.get("tool_args_summary") or "")
        diff_s = str(row.get("diff_snippet") or "")
        added, removed = _diff_line_counts(diff_s)

        is_readonly = 1.0 if (tool == "read_files" or (tool == "exec" and _READONLY_CMD_RE.search(args_s))) else 0.0
        is_build = 1.0 if (tool == "exec" and _BUILD_CMD_RE.search(args_s)) else 0.0
        is_test = 1.0 if (tool in ("write_spec_probe", "run_spec_probe") or _TEST_CMD_RE.search(args_s)) else 0.0
        is_edit = 1.0 if tool in ("patch_file", "write_file") else 0.0
        is_rollback = 1.0 if _ROLLBACK_CMD_RE.search(args_s) else 0.0
        touches_tmp = 1.0 if "/tmp/" in args_s else 0.0

        vec[8] = is_readonly
        vec[9] = is_build
        vec[10] = is_test
        vec[11] = is_edit
        vec[12] = is_rollback
        vec[13] = touches_tmp

        cmd_hash = hashlib.sha1(f"{tool}:{args_s[:240]}".encode("utf-8", errors="ignore")).hexdigest()[:10]
        is_repeat = 1.0 if (cmd_hash == self.prev_cmd_hash and self.prev_cmd_hash != "") else 0.0
        self.prev_cmd_hash = cmd_hash

        vec[14] = _log1p_norm(added, 200.0)
        vec[15] = _log1p_norm(removed, 200.0)
        vec[16] = _log1p_norm(len(args_s), 500.0)
        vec[17] = 1.0 if ("/app/" in args_s and is_edit > 0.5) else 0.0
        vec[18] = 1.0 if "predicted_outcome" in args_s else 0.0
        vec[19] = is_repeat
        return vec

    def step_state(self, row: dict[str, Any]) -> tuple[np.ndarray, float]:
        self.total_steps += 1
        tool = str(row.get("tool_name") or "other")
        out = str(row.get("output_snippet") or "")
        diff_s = str(row.get("diff_snippet") or "")
        exit_code = int(row.get("exit_code") or 0)
        step_num = int(row.get("step") or self.total_steps)

        if tool == "read_files":
            self.read_steps += 1
        elif tool == "exec":
            self.exec_steps += 1
        elif tool in ("patch_file", "write_file"):
            self.write_steps += 1

        # Group A: Probe & Test dynamics
        pb = row.get("probe_score_before")
        pa = row.get("probe_score_after")
        probe_delta = 0.0
        has_probe = 0.0
        if pa is not None:
            pa_f = float(pa)
            pb_f = float(pb) if pb is not None else self.last_probe
            has_probe = 1.0
            if tool in ("write_spec_probe", "run_spec_probe"):
                self.probe_runs += 1
            if pb_f >= 0.0:
                probe_delta = pa_f - pb_f
            if pa_f > self.best_probe:
                self.best_probe = pa_f
                self.consec_probe_regress = 0
                self.steps_since_probe_gain = 0
                self.stall_steps = 0
            elif self.best_probe >= 0.0 and pa_f < self.best_probe:
                self.consec_probe_regress += 1
                self.steps_since_probe_gain += 1
            else:
                self.steps_since_probe_gain += 1
            self.last_probe = pa_f
        else:
            if self.best_probe >= 0.0:
                self.steps_since_probe_gain += 1
                has_probe = 1.0

        curr_probe = max(0.0, self.last_probe)
        best_probe = max(0.0, self.best_probe)
        pass_ratio = _parse_pass_ratio(out)

        # Group B: Execution & Error-signature dynamics
        failed = 1 if exit_code != 0 else 0
        self.recent_fails.append(failed)
        if len(self.recent_fails) > 5:
            self.recent_fails.pop(0)
        sig = _error_signature(exit_code, out)
        if exit_code != 0 and sig == self.last_err_sig:
            self.same_err_streak += 1
        elif exit_code != 0:
            self.same_err_streak = 1
        else:
            self.same_err_streak = 0
        self.last_err_sig = sig

        # Group C: Workspace edit dynamics
        added, removed = _diff_line_counts(diff_s)
        tpath = _extract_touched_path(row)
        if tool in ("patch_file", "write_file") and not tpath.startswith("/tmp/"):
            self.cum_code_writes += 1
            if tool == "patch_file":
                self.cum_patches += 1
            if tpath:
                self.touched_files.add(tpath)
                if tpath == self.last_edited_file:
                    self.same_file_streak += 1
                else:
                    self.same_file_streak = 1
                self.last_edited_file = tpath
            self.stall_steps = 0
        else:
            self.stall_steps += 1
        if tool == "write_spec_probe":
            self.probe_file_modified = True

        # Group D: Pacing & token dynamics
        cum_tok = int(row.get("cum_total_tokens") or 0)
        cached_tok = int(row.get("cached_tokens") or 0)
        delta_tok = max(0, cum_tok - self.prev_tokens)
        self.prev_tokens = max(self.prev_tokens, cum_tok)
        cache_ratio = _clamp01(cached_tok / max(1, delta_tok)) if delta_tok > 0 else 0.0
        elapsed = float(row.get("elapsed_sec") or 0.0)

        s = np.zeros(TERMINAL_STATE_DIM, dtype=np.float32)
        # Group A (0..9)
        s[0] = has_probe
        s[1] = _log1p_norm(curr_probe, 1200.0)
        s[2] = 1.0 if curr_probe >= 1000.0 else 0.0
        s[3] = float(math.tanh(probe_delta / 50.0))
        s[4] = _log1p_norm(best_probe, 1200.0)
        s[5] = _log1p_norm(max(0.0, best_probe - curr_probe), 1000.0)
        s[6] = pass_ratio
        s[7] = _clamp01(self.consec_probe_regress / 5.0)
        s[8] = _clamp01(self.steps_since_probe_gain / 25.0)
        s[9] = _log1p_norm(self.probe_runs, 15.0)

        # Group B (10..19)
        s[10] = 1.0 if exit_code == 0 else 0.0
        s[11] = 1.0 if exit_code in (2, 126, 127) else 0.0
        s[12] = 1.0 if exit_code == 124 else 0.0
        s[13] = 1.0 if (exit_code != 0 and _ERR_SYNTAX_RE.search(out)) else 0.0
        s[14] = 1.0 if (exit_code != 0 and _ERR_ASSERT_RE.search(out)) else 0.0
        s[15] = 1.0 if (exit_code != 0 and _ERR_TYPE_RE.search(out)) else 0.0
        s[16] = 1.0 if (exit_code != 0 and _ERR_IO_RE.search(out)) else 0.0
        s[17] = _clamp01(self.same_err_streak / 5.0)
        s[18] = _log1p_norm(len(out), 2000.0)
        s[19] = float(sum(self.recent_fails) / max(1, len(self.recent_fails)))

        # Group C (20..27)
        s[20] = _log1p_norm(added, 200.0)
        s[21] = _log1p_norm(removed, 200.0)
        s[22] = float((added - removed) / max(1, added + removed))
        s[23] = _log1p_norm(self.cum_code_writes, 40.0)
        s[24] = _log1p_norm(self.cum_patches, 30.0)
        s[25] = _log1p_norm(len(self.touched_files), 15.0)
        s[26] = _clamp01(self.same_file_streak / 8.0)
        s[27] = 1.0 if self.probe_file_modified else 0.0

        # Group D (28..35)
        s[28] = _clamp01(step_num / 90.0)
        s[29] = float(self.read_steps / max(1, self.total_steps))
        s[30] = float(self.exec_steps / max(1, self.total_steps))
        s[31] = float(self.write_steps / max(1, self.total_steps))
        s[32] = _clamp01(self.stall_steps / 15.0)
        s[33] = _log1p_norm(elapsed, 1800.0)
        s[34] = _log1p_norm(delta_tok, 120000.0)
        s[35] = cache_ratio

        return s, probe_delta


def extract_transitions_from_jsonl(
    jsonl_path: Path,
    *,
    source_domain: str = "tb41_real",
    episode_passed: int = -1,
    horizon: int = 3,
) -> list[TerminalTransition]:
    """Convert one trajectory JSONL file into `(s_t, a_t, s_{t+1})` transitions with horizon-k labels."""
    raw_rows: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw_rows.append(json.loads(line))
        except Exception:
            continue
    if not raw_rows:
        return []

    tracker = _EpisodeFeatureTracker()
    states: list[np.ndarray] = [tracker.initial_state()]
    actions: list[np.ndarray] = []
    action_texts: list[str] = []
    texts: list[str] = ["[INIT] empty terminal episode state"]
    deltas: list[float] = []
    step_risks: list[int] = []

    for row in raw_rows:
        a_t = tracker.encode_action(row)
        s_next, p_delta = tracker.step_state(row)
        act_txt = build_action_text(row)
        txt = build_transition_text(row)
        ex = int(row.get("exit_code") or 0)
        surp = bool(row.get("surprise"))
        y_step = 1 if (ex != 0 or surp or p_delta < -1e-6) else 0
        actions.append(a_t)
        action_texts.append(act_txt)
        states.append(s_next)
        texts.append(txt)
        deltas.append(p_delta)
        step_risks.append(y_step)

    episode_id = jsonl_path.stem
    transitions: list[TerminalTransition] = []
    n = len(raw_rows)
    for i, row in enumerate(raw_rows):
        # Forward horizon-k risk: does the next 1..horizon window hit failure/regression/surprise?
        future_window = step_risks[i + 1 : min(n, i + 1 + max(1, horizon))]
        y_fut = 1 if any(future_window) else (step_risks[i] if i == n - 1 else 0)
        transitions.append(
            TerminalTransition(
                task_id=str(row.get("task_id") or "unknown"),
                category=str(row.get("category") or "unknown"),
                episode_id=episode_id,
                source_domain=source_domain,
                step=int(row.get("step") or (i + 1)),
                s_t=states[i],
                a_t=actions[i],
                s_next=states[i + 1],
                text_t=texts[i],
                action_text=action_texts[i],
                text_next=texts[i + 1],
                y_step_risk=step_risks[i],
                y_future_regress=y_fut,
                probe_delta=deltas[i],
                episode_passed=episode_passed,
            )
        )
    return transitions


def load_trajectory_corpus(
    roots: list[tuple[Path, str]],
    *,
    heldout_manifest_path: Path | None = None,
) -> list[TerminalTransition]:
    """Load all trajectory JSONL files under `(dir_path, source_domain)` roots with strict leak guard."""
    all_t: list[TerminalTransition] = []
    for root, dom in roots:
        if not root.exists():
            continue
        for fp in sorted(root.rglob("*.jsonl")):
            all_t.extend(extract_transitions_from_jsonl(fp, source_domain=dom))
    if heldout_manifest_path is not None:
        assert_zero_heldout_overlap({t.task_id for t in all_t}, heldout_manifest_path)
    return all_t


def assert_zero_heldout_overlap(task_ids: set[str], heldout_manifest_path: Path) -> None:
    """Hard Abort Gate: raise RuntimeError if ANY training task_id overlaps frozen heldout manifest."""
    if not heldout_manifest_path.exists():
        raise FileNotFoundError(f"Held-out manifest not found: {heldout_manifest_path}")
    manifest = json.loads(heldout_manifest_path.read_text(encoding="utf-8"))
    heldout_ids = {str(t["task_id"]) for t in (manifest.get("tasks") or []) if t.get("task_id")}
    overlap = sorted(task_ids & heldout_ids)
    if overlap:
        raise RuntimeError(
            f"DATA LEAKAGE ABORT: training corpus contains frozen held-out task_ids: {overlap}"
        )
