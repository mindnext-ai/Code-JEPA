"""V2.7 Unified Multimodal Replayable Trajectory Observer.

Captures aligned, replayable transitions matching the V2.7 schema:
    tau_t = (S_t, A_t, S_{t+1}, E_t, M_t)

Modalities supported (zero Playwright dependency!):
  1. Code:     `diff` text, SHA-256 content hash, Python AST symbol/guard deltas, and
               24-dim zero-truncation diff topology (`spatial_true_jepa`).
  2. Terminal: command, exit code, stdout/stderr snippets, test pass/fail counts, duration.
  3. DOM/Int:  zero-VRAM headless Edge CDP probe (`scripts/v27_cdp_probe.mjs`, Node 24 WebSocket)
               capturing DOM counts, visibility/clipping flags, interaction click deltas,
               `console.error`, and `Runtime.exceptionThrown`.
  4. Visual:   `1280x800` PNG screenshot captured by the exact same CDP session (`--disable-gpu`).
"""

from __future__ import annotations

import ast
import difflib
import functools
import hashlib
import http.server
import json
import re
import socketserver
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .spatial_true_jepa import extract_zero_truncation_diff_topology

REPO_ROOT = Path(__file__).resolve().parents[4]
CDP_PROBE_SCRIPT = REPO_ROOT / "scripts" / "v27_cdp_probe.mjs"

_PASS_COUNT_RE = re.compile(r"Ran\s+(\d+)\s+test")
_FAIL_COUNT_RE = re.compile(r"failures=(\d+)")
_ERR_COUNT_RE = re.compile(r"errors=(\d+)")


@dataclass
class StateSnapshot:
    code_hash: str
    code_summary: dict[str, Any] = field(default_factory=dict)
    dom_summary: dict[str, Any] = field(default_factory=dict)
    interaction_summary: dict[str, Any] = field(default_factory=dict)
    png_path: str | None = None
    term_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ActionRecord:
    kind: str  # "code_edit" | "shell" | "config" | "db_migration" | "noop"
    diff: str = ""
    cmd: str | None = None
    target_files: list[str] = field(default_factory=list)
    reversible: bool = True
    topo_24: list[float] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionEvidence:
    exit_code: int | None = None
    tests_passed: int = 0
    tests_failed: int = 0
    console_errors: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    interaction_ok: bool | None = None
    overflow_clipped: bool | None = None
    elapsed_ms: float = 0.0
    stdout_tail: str = ""
    stderr_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryMeta:
    project_id: str
    domain: str  # "frontend" | "backend" | "fullstack"
    seed: int = 42
    timestamp: str = ""
    is_noop: bool = False
    is_rollback: bool = False
    category: str = ""
    pair_id: str = ""
    arm: str = ""  # "A" | "B" | ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TransitionRecord:
    traj_id: str
    step_idx: int
    S_t: StateSnapshot
    A_t: ActionRecord
    S_t1: StateSnapshot
    E_t: ExecutionEvidence
    M_t: TrajectoryMeta

    def to_dict(self) -> dict[str, Any]:
        return {
            "traj_id": self.traj_id,
            "step_idx": self.step_idx,
            "S_t": self.S_t.to_dict(),
            "A_t": self.A_t.to_dict(),
            "S_t1": self.S_t1.to_dict(),
            "E_t": self.E_t.to_dict(),
            "M_t": self.M_t.to_dict(),
        }


def compute_dir_code_hash(root: Path, exts: tuple[str, ...] = (".py", ".js", ".ts", ".html", ".css", ".sql", ".json")) -> str:
    """Compute a deterministic SHA-256 hash over relevant source files inside `root`."""
    h = hashlib.sha256()
    if not root.exists():
        return ""
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in (".git", "__pycache__", "node_modules", ".pytest_cache") for part in p.parts):
            continue
        if p.suffix.lower() not in exts:
            continue
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:24]


def extract_python_ast_summary(root: Path) -> dict[str, Any]:
    """Deterministic Python AST structural summary (zero external deps)."""
    funcs = classes = asserts = raises = tries = except_pass = returns = 0
    files_parsed = 0
    syntax_errors = 0
    for p in sorted(root.rglob("*.py")):
        if any(part in (".git", "__pycache__") for part in p.parts):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
            files_parsed += 1
        except SyntaxError:
            syntax_errors += 1
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs += 1
            elif isinstance(node, ast.ClassDef):
                classes += 1
            elif isinstance(node, ast.Assert):
                asserts += 1
            elif isinstance(node, ast.Raise):
                raises += 1
            elif isinstance(node, ast.Try):
                tries += 1
            elif isinstance(node, ast.Return):
                returns += 1
            elif isinstance(node, ast.ExceptHandler):
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    except_pass += 1
    return {
        "py_files": files_parsed,
        "syntax_errors": syntax_errors,
        "funcs": funcs,
        "classes": classes,
        "asserts": asserts,
        "raises": raises,
        "tries": tries,
        "silent_except_pass": except_pass,
        "returns": returns,
    }


def extract_dom_vector(dom: dict[str, Any], interaction: dict[str, Any], console_errors: list[str], page_errors: list[str]) -> np.ndarray:
    """Convert CDP DOM + interaction telemetry into a normalized 16-dim float32 state vector."""
    if not dom:
        return np.zeros(16, dtype=np.float32)
    node_c = float(dom.get("node_count") or 0)
    vis_b = float(dom.get("visible_boxes") or 0)
    hid_c = float(dom.get("hidden_count") or 0)
    btn_c = float(dom.get("button_count") or 0)
    inp_c = float(dom.get("input_count") or 0)
    lnk_c = float(dom.get("link_count") or 0)
    svg_c = float(dom.get("svg_canvas_count") or 0)
    scr_c = float(dom.get("script_count") or 0)
    sty_c = float(dom.get("style_count") or 0)
    txt_l = float(dom.get("visible_text_len") or 0)
    scroll_h = float(dom.get("scroll_height") or 800)
    client_h = max(1.0, float(dom.get("client_height") or 800))
    return np.asarray(
        [
            min(1.0, np.log1p(node_c) / 7.0),
            min(1.0, np.log1p(vis_b) / 7.0),
            min(1.0, hid_c / max(1.0, node_c)),
            min(1.0, np.log1p(btn_c) / 4.0),
            min(1.0, np.log1p(inp_c) / 4.0),
            min(1.0, np.log1p(lnk_c) / 4.0),
            min(1.0, np.log1p(svg_c) / 4.0),
            min(1.0, np.log1p(scr_c) / 3.0),
            min(1.0, np.log1p(sty_c) / 3.0),
            min(1.0, np.log1p(txt_l) / 9.0),
            min(1.0, scroll_h / (client_h * 4.0)),
            1.0 if dom.get("overflow_clipped") else 0.0,
            1.0 if interaction.get("dom_text_changed") else 0.0,
            1.0 if interaction.get("probe_state_changed") else 0.0,
            min(1.0, len(console_errors) / 3.0),
            min(1.0, len(page_errors) / 3.0),
        ],
        dtype=np.float32,
    )


def compute_unified_diff(old_text: str, new_text: str, file_name: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{file_name}",
            tofile=f"b/{file_name}",
            n=2,
        )
    )


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def probe_web_dir_with_cdp(
    serve_dir: Path,
    entry_file: str = "index.html",
    out_png: Path | None = None,
    *,
    width: int = 1280,
    height: int = 800,
    timeout_sec: float = 20.0,
    probe_click: bool = True,
) -> dict[str, Any]:
    """Serve `serve_dir` on an ephemeral localhost port and run `scripts/v27_cdp_probe.mjs`."""
    if not CDP_PROBE_SCRIPT.exists():
        raise FileNotFoundError(f"Missing CDP probe script: {CDP_PROBE_SCRIPT}")

    handler = functools.partial(_QuietHandler, directory=str(serve_dir))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/{entry_file.lstrip('/')}"
        cmd = [
            "node",
            str(CDP_PROBE_SCRIPT),
            "--url", url,
            "--width", str(int(width)),
            "--height", str(int(height)),
            "--timeout-ms", str(int(timeout_sec * 1000)),
        ]
        if out_png is not None:
            out_png.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--out-png", str(out_png)])
        if not probe_click:
            cmd.append("--no-click")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec + 10.0)
        line = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else "{}"
        data = json.loads(line)
        data["dom_vector_16"] = extract_dom_vector(
            data.get("dom") or {},
            data.get("interaction") or {},
            data.get("console_errors") or [],
            data.get("page_errors") or [],
        ).tolist()
        return data
    finally:
        httpd.shutdown()
        httpd.server_close()


def run_terminal_command(cwd: Path, cmd: list[str] | str, timeout_sec: float = 20.0) -> ExecutionEvidence:
    """Run a command inside `cwd` and parse unittest pass/fail counts cleanly."""
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        shell=isinstance(cmd, str),
    )
    elapsed_ms = (time.time() - t0) * 1000.0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ran = int(m.group(1)) if (m := _PASS_COUNT_RE.search(combined)) else 0
    fails = int(m.group(1)) if (m := _FAIL_COUNT_RE.search(combined)) else 0
    errs = int(m.group(1)) if (m := _ERR_COUNT_RE.search(combined)) else 0
    tests_failed = fails + errs
    tests_passed = max(0, ran - tests_failed) if ran > 0 else (1 if proc.returncode == 0 else 0)
    return ExecutionEvidence(
        exit_code=int(proc.returncode),
        tests_passed=tests_passed,
        tests_failed=tests_failed,
        elapsed_ms=round(elapsed_ms, 2),
        stdout_tail=(proc.stdout or "")[-600:],
        stderr_tail=(proc.stderr or "")[-600:],
    )


def build_action_record(
    *,
    kind: str,
    diff: str = "",
    cmd: str | None = None,
    target_files: list[str] | None = None,
    reversible: bool = True,
    description: str = "",
) -> ActionRecord:
    topo = extract_zero_truncation_diff_topology(diff).tolist() if diff else [0.0] * 24
    return ActionRecord(
        kind=kind,
        diff=diff,
        cmd=cmd,
        target_files=list(target_files or []),
        reversible=bool(reversible),
        topo_24=[round(float(x), 4) for x in topo],
        description=description,
    )


def append_transition_jsonl(path: Path, record: TransitionRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
