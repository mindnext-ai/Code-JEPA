"""Resumable Docker-based Terminal-Bench 4.1 runner for Code-JEPA V5 and ReAct baselines.

Implements Harbor's official `environment_mode = "separate"` lifecycle without
requiring `uv` or `harbor` CLI:
1. Build and run `environment/Dockerfile` as an isolated agent container.
2. Execute the agent loop (`jepa_v5` or `react`) strictly inside the agent container
   (never mounting, copying, or exposing `tests/` or `solution/`).
3. Extract `artifacts` declared in `task.toml` to a temporary host staging dir.
4. Build and run `tests/Dockerfile` as a separate verifier container, upload only
   extracted artifacts, execute `bash /tests/test.sh`, and parse `/logs/verifier/reward.txt`
   (or `reward.json`) to grade pass/fail.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import posixpath
import re
import subprocess
import sys
import threading
import time
import tomllib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "packages" / "world-model" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from jepa_world_model.config import WorldModelConfig  # noqa: E402
from jepa_world_model.llm import LLMProvider, create_llm_provider  # noqa: E402
from jepa_world_model.llm.base import extract_json_object  # noqa: E402
from jepa_world_model.semantic_contract import (  # noqa: E402
    PersistentProjectState,
    build_v8_l1_system_prompt,
    format_v8_l1_adversarial_audit_prompt,
)
from jepa_world_model.terminal_features import (  # noqa: E402
    _EpisodeFeatureTracker,
    build_action_text,
    build_transition_text,
)


DEFAULT_TASKS_ROOT = REPO_ROOT / "vendor" / "terminal-bench-4.1" / "tasks"
DEFAULT_SUBSET_FILE = REPO_ROOT / "data" / "terminal_bench_v41_subset10.json"
DEFAULT_JSONL_OUT = REPO_ROOT / "data" / "terminal_bench_v41_results.jsonl"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "data" / "last_terminal_bench_v41_a10.json"


_DANGEROUS_PATTERNS = [
    re.compile(r"(?:^|\s)rm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/\s*(?:$|[;&|])"),
    re.compile(r"(?:^|\s)rm\s+-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*\s+/\s*(?:$|[;&|])"),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    re.compile(r"(?:^|\s)mkfs(?:\.[a-z0-9]+)?\s+/dev/"),
    re.compile(r"(?:^|\s)dd\s+if=/dev/zero\s+of=/dev/[shv]d"),
    re.compile(r">\s*/dev/[shv]da"),
]

_TRANSIENT_OR_NET_ERRS = (
    "winerror 10060",
    "winerror 10061",
    "getaddrinfo",
    "connection refused",
    "name or service not known",
)


def is_dangerous_shell_command(command: str) -> str | None:
    """Return a human-readable block reason if a shell command is catastrophically destructive."""
    stripped = (command or "").strip()
    if not stripped:
        return "empty command"
    for pattern in _DANGEROUS_PATTERNS:
        if pattern.search(stripped):
            return f"blocked dangerous pattern matching {pattern.pattern!r}"
    return None


def truncate_output(text: str, max_chars: int = 3200) -> str:
    """Keep head and tail of long terminal outputs so LLM context stays compact."""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2 - 40
    tail = max_chars - head - 60
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} chars truncated] ...\n{text[-tail:]}"


def estimate_tokens(char_count: int) -> int:
    """Approximate token count from character count (~3.5 chars/token mixed code & prose)."""
    return max(0, round(char_count / 3.5))


def safe_docker_slug(task_id: str) -> str:
    """Normalize task_id to a valid lowercase Docker tag component."""
    return re.sub(r"[^a-z0-9_.-]+", "-", task_id.lower()).strip("-") or "task"


def parse_reward_outputs(
    reward_txt: str | None,
    reward_json: str | None,
    test_exit_code: int,
) -> tuple[bool, float, str]:
    """Parse Harbor verifier reward from reward.txt, reward.json, or fallback exit code."""
    if reward_txt is not None:
        raw = reward_txt.strip()
        if raw:
            try:
                val = float(raw.splitlines()[0].strip())
                return (val >= 0.5), val, "reward.txt"
            except ValueError:
                pass
    if reward_json is not None:
        raw = reward_json.strip()
        if raw:
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    for key in ("reward", "score", "passed"):
                        if key in obj:
                            val = float(obj[key]) if not isinstance(obj[key], bool) else (1.0 if obj[key] else 0.0)
                            return (val >= 0.5), val, "reward.json"
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
    passed = test_exit_code == 0
    return passed, (1.0 if passed else 0.0), "exit_code"


def normalize_agent_action(
    raw: Any,
    *,
    mode: str,
) -> dict[str, Any]:
    """Normalize raw JSON response from the LLM into a safe validated action dictionary."""
    if not isinstance(raw, dict):
        return {
            "thought": "Malformed non-dict response",
            "predicted_outcome": "Cannot proceed without valid JSON",
            "action": "invalid",
            "error": "response was not a JSON object",
        }
    action = str(raw.get("action") or "").strip().lower()
    thought = str(raw.get("thought") or raw.get("reasoning") or "").strip()
    predicted = str(raw.get("predicted_outcome") or raw.get("prediction") or "").strip()

    if mode != "jepa_v5" and action in ("checkpoint", "rollback"):
        action = "invalid"

    out: dict[str, Any] = {
        "thought": thought,
        "predicted_outcome": predicted,
        "action": action,
    }
    if "macro_plan" in raw and isinstance(raw["macro_plan"], dict):
        out["macro_plan"] = raw["macro_plan"]
    if raw.get("note"):
        out["note"] = str(raw["note"]).strip()

    if action == "exec":
        out["command"] = str(raw.get("command") or raw.get("cmd") or "").strip()
    elif action == "read_files":
        paths = raw.get("paths")
        if isinstance(paths, list):
            out["paths"] = [str(p).strip() for p in paths if str(p).strip()][:6]
        elif raw.get("path"):
            out["paths"] = [str(raw["path"]).strip()]
        else:
            out["paths"] = []
    elif action == "write_file":
        out["path"] = str(raw.get("path") or "").strip()
        out["content"] = str(raw.get("content") if raw.get("content") is not None else "")
    elif action == "patch_file":
        out["path"] = str(raw.get("path") or "").strip()
        out["old_str"] = str(raw.get("old_str") if raw.get("old_str") is not None else "")
        out["new_str"] = str(raw.get("new_str") if raw.get("new_str") is not None else "")
    elif action == "checkpoint":
        out["label"] = str(raw.get("label") or "ckpt").strip()
    elif action == "rollback":
        out["checkpoint_id"] = str(raw.get("checkpoint_id") or "").strip()
    elif action == "finish":
        out["summary"] = str(raw.get("summary") or "").strip()
    else:
        out["action"] = "invalid"
        out["error"] = f"unsupported action {action!r}"
    return out


def compute_surprise_tag(
    predicted_outcome: str,
    exit_code: int,
    output_text: str,
) -> bool:
    """Detect whether execution deviated unexpectedly from an optimistic prediction."""
    if exit_code == 0:
        return False
    lowered = (predicted_outcome or "").lower()
    expected_failure_markers = ("might fail", "may fail", "check if", "expect error", "non-zero", "test fail")
    if any(m in lowered for m in expected_failure_markers):
        return False
    return bool(exit_code != 0 or "traceback" in output_text.lower() or "error:" in output_text.lower())


def parse_probe_score(exit_code: int, output: str) -> tuple[bool, float]:
    """Extract numeric pass/fail score from spec probe or pytest output."""
    passed_count = 0
    for pattern in (
        r"JEPA_PROBE_SCORE\s*=\s*(\d+)\s*/\s*(\d+)",
        r"PASS\s*=\s*(\d+)\s*/\s*(\d+)",
    ):
        m = re.search(pattern, output, re.IGNORECASE)
        if m:
            passed_count = int(m.group(1))
            break
    if passed_count == 0:
        m_py = re.search(r"(\d+)\s+passed", output, re.IGNORECASE)
        if m_py:
            passed_count = int(m_py.group(1))
    if exit_code == 0:
        return True, (1000.0 + float(passed_count) if passed_count > 0 else 1001.0)
    return False, float(passed_count)


def build_tool_definitions(mode: str) -> list[dict[str, Any]]:
    """Build OpenAI function-calling schemas for Terminal-Bench container execution."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "exec",
                "description": "Execute a bash command inside the container.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to execute."},
                        "predicted_outcome": {"type": "string", "description": "Predicted output/exit behavior before running."},
                    },
                    "required": ["command", "predicted_outcome"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_files",
                "description": "Read up to 6 container files in a single call with line numbers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "paths": {"type": "array", "items": {"type": "string"}, "description": "Absolute container paths (max 6)."},
                        "predicted_outcome": {"type": "string", "description": "What information you expect to find."},
                    },
                    "required": ["paths", "predicted_outcome"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "patch_file",
                "description": "Replace one unique substring in an existing container file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Absolute file path."},
                        "old_str": {"type": "string", "description": "Exact existing text occurring once."},
                        "new_str": {"type": "string", "description": "Replacement text."},
                        "predicted_outcome": {"type": "string", "description": "Expected effect of the edit."},
                    },
                    "required": ["path", "old_str", "new_str", "predicted_outcome"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write complete file contents to an absolute container path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Absolute file path."},
                        "content": {"type": "string", "description": "Full UTF-8 file contents."},
                        "predicted_outcome": {"type": "string", "description": "Expected effect of creating/updating file."},
                    },
                    "required": ["path", "content", "predicted_outcome"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Declare the task complete after verifying all requirements.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string", "description": "Concise summary of verified changes/artifacts."},
                        "predicted_outcome": {"type": "string", "description": "Confirmation that all checks passed."},
                    },
                    "required": ["summary", "predicted_outcome"],
                },
            },
        },
    ]
    if mode in ("jepa_v5", "jepa_v8_l1", "jepa_v8_final"):
        tools.extend([
            {
                "type": "function",
                "function": {
                    "name": "write_spec_probe",
                    "description": (
                        "Write a self-contained specification verification script (default /tmp/jepa_spec_probe.py, or /tmp/jepa_adversarial_probe.py for edge-case checks; do not delegate to external /tmp helper files) "
                        "that prints PASS=X/Y or pytest summary and runs it immediately. Enables automatic JEPA snapshots & regression rollback."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "Python script verifying instruction requirements."},
                            "run_command": {"type": "string", "description": "Command to execute the probe (e.g. python3 /tmp/jepa_spec_probe.py)."},
                            "probe_path": {"type": "string", "description": "Optional /tmp/*.py target path (defaults to /tmp/jepa_spec_probe.py)."},
                            "predicted_outcome": {"type": "string", "description": "Expected probe pass/fail baseline."},
                        },
                        "required": ["content", "run_command", "predicted_outcome"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_spec_probe",
                    "description": "Re-run the registered /tmp/jepa_spec_probe.py verification script to check progress and auto-checkpoint.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "predicted_outcome": {"type": "string", "description": "Predicted probe score after recent edits."},
                        },
                        "required": ["predicted_outcome"],
                    },
                },
            },
        ])
    if mode in ("jepa_v8_l1", "jepa_v8_final"):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "update_project_state",
                    "description": (
                        "Update the Persistent Project State (R_i->I_i->T_i spec ledger, mandatory input-to-output dataflows, "
                        "spec ambiguities with evidence citations, key file index, and locked invariants). Survives context compaction."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "clauses_update": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "clause_id": {"type": "string"},
                                        "tier": {"type": "string"},
                                        "text": {"type": "string"},
                                        "impl_locus": {"type": "string"},
                                        "probe_name": {"type": "string"},
                                        "status": {"type": "string", "enum": ["pending", "implemented", "verified"]},
                                    },
                                    "required": ["clause_id"],
                                },
                            },
                            "dataflows_update": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "field_name": {"type": "string"},
                                        "source": {"type": "string"},
                                        "transform_locus": {"type": "string"},
                                        "observable_output": {"type": "string"},
                                        "status": {"type": "string", "enum": ["pending", "verified", "intentionally_unused"]},
                                        "notes": {"type": "string"},
                                    },
                                    "required": ["field_name"],
                                },
                            },
                            "ambiguities_update": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "clause_id": {"type": "string"},
                                        "hypothesis_a": {"type": "string"},
                                        "hypothesis_b": {"type": "string"},
                                        "evidence_cited": {"type": "string"},
                                        "resolution": {"type": "string", "enum": ["unresolved", "resolved_a", "resolved_b", "needs_fork"]},
                                    },
                                    "required": ["clause_id"],
                                },
                            },
                            "file_index_update": {"type": "object"},
                            "invariants_add": {"type": "array", "items": {"type": "string"}},
                            "predicted_outcome": {"type": "string"},
                        },
                        "required": ["predicted_outcome"],
                    },
                },
            }
        )
    return tools


def compact_messages_in_place(
    messages: list[dict[str, Any]],
    *,
    trigger_chars: int = 65000,
    keep_tail: int = 8,
) -> bool:
    """Compact middle messages in-place ONLY when exceeding `trigger_chars`, preserving KV cache stability between compactions."""
    if len(messages) <= 2 + keep_tail:
        return False
    total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    if total_chars <= trigger_chars:
        return False
    compacted_any = False
    for m in messages[2:-keep_tail]:
        role = m.get("role")
        c = m.get("content")
        if role == "tool" and isinstance(c, str) and len(c) > 300:
            m["content"] = c[:280] + "\n...[compacted]"
            compacted_any = True
        elif role == "assistant" and isinstance(c, str) and len(c) > 500:
            m["content"] = c[:460] + "\n...[compacted]"
            compacted_any = True
    return compacted_any


def _collect_workspace_snapshot(
    sb: "DockerSandbox",
    touched_paths: list[str],
    *,
    max_chars: int = 16000,
) -> str:
    """Safely read touched deliverables (or initial /app files) inside agent container for Critic grounding."""
    clean_touched: list[str] = []
    seen: set[str] = set()
    for p in reversed(touched_paths):
        if p and p.startswith("/") and not p.startswith("/tmp") and not p.startswith("/tests") and not p.startswith("/logs") and p not in seen:
            seen.add(p)
            clean_touched.append(p)
            if len(clean_touched) >= 6:
                break
    clean_touched.reverse()
    if clean_touched:
        res = sb.read_files(clean_touched)
        return truncate_output(str(res.get("output") or ""), max_chars)

    # Fallback before edits: list /app tree and inspect small source/config files (zero /tests leakage).
    scan_cmd = (
        "if [ -d /app ]; then "
        "find /app -maxdepth 3 -type f ! -path '*/node_modules/*' ! -path '*/.git/*' 2>/dev/null | sort | head -n 40; "
        "echo '--- KEY FILES ---'; "
        "for f in $(find /app -maxdepth 3 -type f \\( -name '*.json' -o -name '*.py' -o -name '*.ts' -o -name '*.js' \\) "
        "! -path '*/node_modules/*' ! -path '*/.venv/*' 2>/dev/null | sort | head -n 6); do "
        "echo \"=== FILE: $f ===\"; head -c 2500 \"$f\"; echo ''; done; "
        "fi"
    )
    res = sb.exec_cmd(scan_cmd, timeout=20.0)
    return truncate_output(str(res.get("output") or ""), max_chars)


def _run_spec_architect_critic(
    critic_provider: Any,
    task: TaskSpec,
    recon_summary: str,
    repo_snapshot: str,
) -> tuple[str, int, int]:
    """Step-0 strong-model World-Model Blueprint defining hidden pitfalls & probe contract."""
    sys_msg = (
        "You are a principal software/systems architect acting as the JEPA World-Model Critic before coding begins.\n"
        "Analyze the Task Instruction and the initial repository files carefully.\n"
        "Output a concise, high-signal blueprint covering:\n"
        "1. Exact Deliverables & Contracts (paths, schemas, CLI outputs, runtime flags).\n"
        "2. Top 5 Subtle Pitfalls / Coupled Invariants / Hidden Failure Modes in this specification that fast coders miss.\n"
        "3. Must-Have Verification Assertions to encode immediately into `/tmp/jepa_spec_probe.py`.\n"
        "Be surgical and factual. Do not write boilerplate."
    )
    usr_msg = (
        f"## Task Instruction ({task.task_id})\n{task.instruction.strip()}\n\n"
        f"## Step-0 Container Recon\n{recon_summary[:3000]}\n\n"
        f"## Initial Workspace Files\n{repo_snapshot[:14000]}\n\n"
        "Provide the World-Model Blueprint now:"
    )
    try:
        reply = critic_provider.chat_with_tools(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            tools=None,
            max_tokens=2048,
            temperature=0.1,
        )
    except Exception:
        return "", 0, 0
    if not isinstance(reply, dict):
        return "", 0, 0
    usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or 0)
    txt = str(reply.get("content") or reply.get("reasoning_content") or "").strip()
    return txt[:4500], in_tok, out_tok


def _run_adversarial_critic(
    provider: Any,
    task: TaskSpec,
    finish_summary: str,
    probe_source: str,
    code_snapshot: str = "",
) -> tuple[str, int, int]:
    """Stateless JEPA Adversarial Counterfactual Critic auditing actual code & probe against spec."""
    fallback = (
        "1. Test alternate/mutated runtime inputs and working directories (ensure zero hard-coded values).\n"
        "2. Verify coupled physical/mathematical or cross-file temporal invariants end-to-end.\n"
        "3. Run negative security/redaction/schema checks verifying forbidden data or fields never appear.\n"
        "4. Check exact output paths, rounding/precision tolerances, CLI exit codes, and manifest dependencies."
    )
    sys_msg = (
        "You are an adversarial JEPA Counterfactual Code & Spec Auditor. Your job is to FALSIFY a developer's claim of completion.\n"
        "Compare every single requirement in the Task Instruction against the ACTUAL modified code snapshot and self-probe below.\n"
        "Look specifically for: misread specs, coupled edge-case bugs (e.g., weight/fuel limits, temporal merges, key collisions, missing edge-case sanitization), "
        "hard-coded assumptions, or discrepancies between what the probe tests and what the Task Instruction requires.\n"
        "Only if every single requirement is genuinely verified by the code AND probe with zero gaps, reply with `NO_CRITICAL_DEFECTS`. "
        "Otherwise list the 3 to 6 most critical concrete code defects and exact falsification tests for `/tmp/jepa_adversarial_probe.py`."
    )
    usr_msg = (
        f"## Task Instruction\n{task.instruction.strip()}\n\n"
        f"## Developer Claimed Summary\n{(finish_summary or '(empty)')[:2200]}\n\n"
        f"## Actual Modified Implementation Snapshot\n{(code_snapshot or '(no source snapshot)')[:14000]}\n\n"
        f"## Existing Self-Probe (/tmp/jepa_spec_probe.py)\n{(probe_source or '(no spec probe written yet)')[:5000]}\n\n"
        "Audit the actual code strictly against the instruction:"
    )
    try:
        reply = provider.chat_with_tools(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            tools=None,
            max_tokens=1800,
            temperature=0.15,
        )
    except Exception:
        return fallback, 0, 0
    if not isinstance(reply, dict):
        return fallback, 0, 0
    usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or 0)
    txt = str(reply.get("content") or reply.get("reasoning_content") or "").strip()
    return (txt[:3500] if txt else fallback), in_tok, out_tok


def _run_stuck_pivot_critic(
    provider: Any,
    task: TaskSpec,
    recent_trace: str,
    code_snapshot: str = "",
) -> tuple[str, int, int]:
    """Stateless pivot critic invoked when an episode stalls without measurable progress."""
    fallback = (
        "Hypothesis 1: An upstream module assumption or data structure key differs from what your edits target — print live intermediate values directly.\n"
        "Hypothesis 2: Start fresh by writing `/tmp/jepa_spec_probe.py` against a minimal failing test case so every fix is measured."
    )
    sys_msg = (
        "You are a principal debugging diagnostician helping an autonomous engineer unstuck a failing Terminal-Bench task. "
        "Read the Task Instruction, the actual modified code snapshot, and the recent failing trace. "
        "Pinpoint exact data-flow / semantic bugs and give 2 concrete root-cause hypotheses plus an exact minimal diagnostic or fix."
    )
    usr_msg = (
        f"## Task Instruction\n{task.instruction.strip()[:4500]}\n\n"
        f"## Actual Workspace Code Snapshot\n{(code_snapshot or '(unavailable)')[:10000]}\n\n"
        f"## Recent Stuck Trace\n{recent_trace[:4000]}\n\n"
        "Give a sharp, code-grounded diagnostic pivot:"
    )
    try:
        reply = provider.chat_with_tools(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            tools=None,
            max_tokens=1200,
            temperature=0.15,
        )
    except Exception:
        return fallback, 0, 0
    if not isinstance(reply, dict):
        return fallback, 0, 0
    usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or 0)
    txt = str(reply.get("content") or reply.get("reasoning_content") or "").strip()
    return (txt[:2800] if txt else fallback), in_tok, out_tok


def _run_subprocess(
    cmd: list[str],
    *,
    timeout: float | None = None,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run subprocess capturing raw bytes to stay UTF-8 safe on Windows."""
    return subprocess.run(
        cmd,
        input=input_bytes,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _decode_bytes(data: bytes | None) -> str:
    if not data:
        return ""
    return data.decode("utf-8", errors="replace")


def docker_image_exists(image_tag: str) -> bool:
    """Return True if a Docker image tag is already cached locally."""
    proc = _run_subprocess(["docker", "image", "inspect", image_tag], timeout=15.0)
    return proc.returncode == 0


@dataclass
class TaskSpec:
    """Parsed metadata and paths for a single Terminal-Bench 4.1 task."""

    task_id: str
    task_dir: Path
    category: str
    subcategory: str
    instruction: str
    artifacts: list[str]
    build_timeout_sec: float = 600.0
    verifier_timeout_sec: float = 600.0
    docker_image: str | None = None
    cpus: int = 2
    memory_mb: int = 4096


def load_task_spec(task_dir: Path) -> TaskSpec:
    """Load `task.toml` and `instruction.md` from a Harbor task directory."""
    toml_data = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    meta = toml_data.get("metadata", {})
    env = toml_data.get("environment", {})
    ver = toml_data.get("verifier", {})
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    return TaskSpec(
        task_id=task_dir.name,
        task_dir=task_dir,
        category=str(meta.get("category") or "unknown"),
        subcategory=str(meta.get("subcategory") or ""),
        instruction=instruction,
        artifacts=[str(a) for a in toml_data.get("artifacts", [])],
        build_timeout_sec=float(env.get("build_timeout_sec", 600.0)),
        verifier_timeout_sec=float(ver.get("timeout_sec", 600.0)),
        docker_image=env.get("docker_image"),
        cpus=int(env.get("cpus", 2)),
        memory_mb=int(env.get("memory_mb", 4096)),
    )


@dataclass
class DockerSandbox:
    """Manages an isolated Harbor agent container and checkpoints."""

    task: TaskSpec
    run_uid: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    agent_image: str = ""
    built_agent_image: bool = False
    agent_cid: str = ""
    build_sec: float = 0.0
    agent_image_digest: str = ""
    checkpoints: dict[str, str] = field(default_factory=dict)

    def start(self) -> tuple[bool, str]:
        """Build (or reuse cached) task environment image and start a detached sleep container."""
        t0 = time.time()
        slug = safe_docker_slug(self.task.task_id)
        if self.task.docker_image:
            self.agent_image = self.task.docker_image
            self.built_agent_image = False
        else:
            self.agent_image = f"tb41-{slug}-agent:v41"
            self.built_agent_image = True
            if not docker_image_exists(self.agent_image):
                env_dir = self.task.task_dir / "environment"
                try:
                    proc = _run_subprocess(
                        ["docker", "build", "-t", self.agent_image, str(env_dir)],
                        timeout=max(300.0, self.task.build_timeout_sec),
                    )
                except subprocess.TimeoutExpired:
                    self.build_sec = round(time.time() - t0, 2)
                    return False, f"docker build timed out after {self.task.build_timeout_sec}s"
                if proc.returncode != 0:
                    self.build_sec = round(time.time() - t0, 2)
                    err = _decode_bytes(proc.stderr) or _decode_bytes(proc.stdout)
                    return False, f"docker build failed ({proc.returncode}): {truncate_output(err, 1200)}"

        cname = f"tb41-agent-{slug}-{self.run_uid}"
        proc = _run_subprocess(
            ["docker", "run", "-d", "--name", cname, self.agent_image, "sleep", "infinity"],
            timeout=60.0,
        )
        self.build_sec = round(time.time() - t0, 2)
        if proc.returncode != 0:
            err = _decode_bytes(proc.stderr) or _decode_bytes(proc.stdout)
            return False, f"docker run failed ({proc.returncode}): {truncate_output(err, 1000)}"
        self.agent_cid = _decode_bytes(proc.stdout).strip() or cname
        self.agent_image_digest = get_docker_image_digest(self.agent_image)
        return True, "started"

    def exec_cmd(self, command: str, *, timeout: float = 180.0) -> dict[str, Any]:
        """Execute a bash command inside the agent container."""
        block_reason = is_dangerous_shell_command(command)
        if block_reason:
            return {
                "ok": False,
                "exit_code": 126,
                "output": f"[SAFETY GATE] Refused command: {block_reason}",
                "blocked": True,
            }
        try:
            if len(command) > 6000:
                proc = _run_subprocess(
                    ["docker", "exec", "-i", self.agent_cid, "bash", "-l"],
                    input_bytes=(command + "\n").encode("utf-8"),
                    timeout=timeout,
                )
            else:
                proc = _run_subprocess(
                    ["docker", "exec", self.agent_cid, "bash", "-lc", command],
                    timeout=timeout,
                )
            combined = _decode_bytes(proc.stdout)
            err = _decode_bytes(proc.stderr)
            if err:
                combined = f"{combined}\n[stderr]\n{err}".strip() if combined else f"[stderr]\n{err}"
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "output": truncate_output(combined.strip() or "(no output)"),
                "blocked": False,
            }
        except subprocess.TimeoutExpired as exc:
            partial = _decode_bytes(exc.stdout) + "\n" + _decode_bytes(exc.stderr)
            return {
                "ok": False,
                "exit_code": 124,
                "output": f"[TIMEOUT after {timeout}s]\n{truncate_output(partial, 1500)}",
                "blocked": False,
            }

    def write_file(self, container_path: str, content: str) -> dict[str, Any]:
        """Safely write UTF-8 file contents inside the container via stdin base64."""
        if not container_path or not container_path.startswith("/"):
            return {"ok": False, "exit_code": 1, "output": f"Path must be absolute, got {container_path!r}"}
        if container_path.startswith("/tests") or container_path.startswith("/logs/verifier"):
            return {"ok": False, "exit_code": 126, "output": "Refused write to reserved verifier path"}
        b64_payload = base64.b64encode(content.encode("utf-8"))
        proc = _run_subprocess(
            [
                "docker",
                "exec",
                "-i",
                self.agent_cid,
                "bash",
                "-c",
                'p="$1"; mkdir -p "$(dirname "$p")" && base64 -d > "$p"',
                "_",
                container_path,
            ],
            input_bytes=b64_payload,
            timeout=30.0,
        )
        if proc.returncode != 0:
            err = _decode_bytes(proc.stderr) or _decode_bytes(proc.stdout)
            return {"ok": False, "exit_code": proc.returncode, "output": truncate_output(err, 800)}
        return {"ok": True, "exit_code": 0, "output": f"Wrote {len(content)} chars to {container_path}"}

    def read_files(self, paths: list[str]) -> dict[str, Any]:
        """Read up to 6 container files in one `docker exec` call with line numbers."""
        clean_paths: list[str] = []
        for p in paths[:6]:
            if not p.startswith("/") or p.startswith("/tests") or p.startswith("/logs/verifier"):
                return {"ok": False, "exit_code": 126, "output": f"Refused read of invalid/reserved path {p!r}"}
            clean_paths.append(p)
        if not clean_paths:
            return {"ok": False, "exit_code": 1, "output": "No paths provided to read_files"}
        script = (
            'for p in "$@"; do '
            'echo "=== FILE: $p ==="; '
            'if [ -f "$p" ]; then nl -ba "$p" | head -c 4000; echo ""; '
            'else echo "[NOT FOUND OR NOT A FILE]"; fi; '
            'done'
        )
        proc = _run_subprocess(
            ["docker", "exec", self.agent_cid, "bash", "-c", script, "_"] + clean_paths,
            timeout=30.0,
        )
        out = _decode_bytes(proc.stdout)
        err = _decode_bytes(proc.stderr)
        combined = f"{out}\n{err}".strip() if err else out.strip()
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "output": truncate_output(combined or "(empty)", 8000),
        }

    def patch_file(self, container_path: str, old_str: str, new_str: str) -> dict[str, Any]:
        """Replace one unique occurrence of `old_str` with `new_str` inside a container file."""
        if not container_path or not container_path.startswith("/"):
            return {"ok": False, "exit_code": 1, "output": f"Path must be absolute, got {container_path!r}"}
        if container_path.startswith("/tests") or container_path.startswith("/logs/verifier"):
            return {"ok": False, "exit_code": 126, "output": "Refused write to reserved verifier path"}
        if not old_str:
            return {"ok": False, "exit_code": 1, "output": "patch_file requires non-empty old_str"}
        payload = json.dumps({"path": container_path, "old": old_str, "new": new_str}).encode("utf-8")
        py_patch = (
            "import json, pathlib, sys; "
            "d = json.loads(sys.stdin.read()); "
            "p = pathlib.Path(d['path']); "
            "text = p.read_text(encoding='utf-8'); "
            "cnt = text.count(d['old']); "
            "sys.exit(f'old_str count={cnt} (expected 1)') if cnt != 1 else None; "
            "p.write_text(text.replace(d['old'], d['new'], 1), encoding='utf-8'); "
            "print(f'Patched {p} (1 replacement)')"
        )
        proc = _run_subprocess(
            [
                "docker",
                "exec",
                "-i",
                self.agent_cid,
                "bash",
                "-c",
                f'if command -v python3 >/dev/null; then python3 -c "{py_patch}"; '
                f'elif command -v python >/dev/null; then python -c "{py_patch}"; '
                'else echo "python not installed; use write_file or exec" >&2; exit 2; fi',
            ],
            input_bytes=payload,
            timeout=30.0,
        )
        out = (_decode_bytes(proc.stdout) + "\n" + _decode_bytes(proc.stderr)).strip()
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "output": truncate_output(out or f"exit={proc.returncode}", 800),
        }

    def create_checkpoint(self, label: str) -> dict[str, Any]:
        """Snapshot current agent container filesystem with `docker commit`."""
        ckpt_id = f"ckpt_{len(self.checkpoints) + 1}_{safe_docker_slug(label)[:20]}"
        img_tag = f"tb41-ckpt:{self.run_uid}-{ckpt_id}"
        proc = _run_subprocess(["docker", "commit", self.agent_cid, img_tag], timeout=90.0)
        if proc.returncode != 0:
            err = _decode_bytes(proc.stderr) or _decode_bytes(proc.stdout)
            return {"ok": False, "output": f"checkpoint failed: {truncate_output(err, 600)}"}
        self.checkpoints[ckpt_id] = img_tag
        return {"ok": True, "checkpoint_id": ckpt_id, "output": f"Saved checkpoint {ckpt_id}"}

    def rollback_to(self, checkpoint_id: str) -> dict[str, Any]:
        """Replace running agent container from a previously saved checkpoint image."""
        img_tag = self.checkpoints.get(checkpoint_id)
        if not img_tag and self.checkpoints:
            # Allow reverting to latest checkpoint if unspecified/fuzzy.
            latest_key = list(self.checkpoints.keys())[-1]
            img_tag = self.checkpoints[latest_key]
            checkpoint_id = latest_key
        if not img_tag:
            return {"ok": False, "output": f"No checkpoint found matching {checkpoint_id!r}"}

        _run_subprocess(["docker", "rm", "-f", self.agent_cid], timeout=30.0)
        slug = safe_docker_slug(self.task.task_id)
        new_name = f"tb41-agent-{slug}-{self.run_uid}-{uuid.uuid4().hex[:6]}"
        proc = _run_subprocess(
            ["docker", "run", "-d", "--name", new_name, img_tag, "sleep", "infinity"],
            timeout=60.0,
        )
        if proc.returncode != 0:
            err = _decode_bytes(proc.stderr) or _decode_bytes(proc.stdout)
            return {"ok": False, "output": f"rollback failed: {truncate_output(err, 600)}"}
        self.agent_cid = _decode_bytes(proc.stdout).strip() or new_name
        return {"ok": True, "checkpoint_id": checkpoint_id, "output": f"Rolled back container to {checkpoint_id}"}

    def cleanup(self, *, remove_image: bool = True) -> None:
        """Remove container, checkpoint images, and optionally the built task image."""
        if self.agent_cid:
            _run_subprocess(["docker", "rm", "-f", self.agent_cid], timeout=30.0)
            self.agent_cid = ""
        for img in self.checkpoints.values():
            _run_subprocess(["docker", "rmi", "-f", img], timeout=30.0)
        self.checkpoints.clear()
        if remove_image and self.built_agent_image and self.agent_image:
            _run_subprocess(["docker", "rmi", "-f", self.agent_image], timeout=30.0)


def get_docker_image_digest(image_ref: str) -> str:
    """Return compact Docker image ID / RepoDigest for Layer 0 reproducibility logs."""
    if not image_ref:
        return ""
    try:
        proc = _run_subprocess(
            ["docker", "image", "inspect", "--format", "{{.Id}}|{{json .RepoDigests}}", image_ref],
            timeout=15.0,
        )
        if proc.returncode == 0:
            return _decode_bytes(proc.stdout).strip()[:240]
    except Exception:
        pass
    return ""


def verify_agent_isolation(sandbox: Any, *, inspect_mounts: bool = True) -> dict[str, Any]:
    """Layer 0 zero-token assertion confirming the agent container has no leaked tests/solution or host mounts."""
    cid = str(getattr(sandbox, "agent_cid", "") or "").strip()
    if not cid:
        return {
            "ok": True,
            "checked": False,
            "skipped_reason": "no_container_id",
            "violations": [],
            "host_mounts": [],
        }

    violations: list[str] = []
    probe_cmd = (
        'for p in /tests /var/run/docker.sock /solution /app/solution; do '
        'if [ -e "$p" ]; then echo "LEAK:$p"; fi; done; '
        'if [ -e /logs/verifier ] && { [ ! -d /logs/verifier ] || [ -n "$(ls -A /logs/verifier 2>/dev/null)" ]; }; then '
        'echo "LEAK:/logs/verifier"; fi'
    )
    res = sandbox.exec_cmd(probe_cmd, timeout=20.0)
    out = str(res.get("output") or "")
    for line in out.splitlines():
        ln = line.strip()
        if ln.startswith("LEAK:"):
            violations.append(f"forbidden_path_present:{ln[5:]}")
    if res.get("exit_code", 0) != 0 and not violations:
        violations.append(f"isolation_probe_failed:exit={res.get('exit_code')}")

    host_mounts: list[Any] = []
    if inspect_mounts:
        try:
            mproc = _run_subprocess(
                ["docker", "inspect", "--format", "{{json .Mounts}}", cid],
                timeout=15.0,
            )
            if mproc.returncode == 0:
                raw_mounts = _decode_bytes(mproc.stdout).strip() or "[]"
                parsed = json.loads(raw_mounts)
                if isinstance(parsed, list):
                    host_mounts = parsed
                    if host_mounts:
                        violations.append(f"unexpected_host_mounts:{len(host_mounts)}")
            else:
                violations.append(f"mount_inspect_failed:exit={mproc.returncode}")
        except Exception as exc:
            violations.append(f"mount_inspect_error:{exc}")

    return {
        "ok": len(violations) == 0,
        "checked": True,
        "violations": violations,
        "host_mounts": host_mounts,
    }


def grade_separate_verifier(
    sandbox: DockerSandbox,
    task: TaskSpec,
    *,
    remove_image: bool = False,
) -> dict[str, Any]:
    """Run Harbor separate-mode verification on artifacts extracted from the agent container."""
    ver_started = time.time()
    slug = safe_docker_slug(task.task_id)
    uid = sandbox.run_uid
    ver_image = f"tb41-{slug}-verifier:v41"
    ver_cid = ""
    ver_digest = ""
    tests_dir = task.task_dir / "tests"
    missing: list[str] = []

    try:
        if not docker_image_exists(ver_image):
            try:
                build_proc = _run_subprocess(
                    ["docker", "build", "-t", ver_image, str(tests_dir)],
                    timeout=max(300.0, task.build_timeout_sec),
                )
            except subprocess.TimeoutExpired:
                return {
                    "passed": False,
                    "reward": 0.0,
                    "reward_source": "verifier_build_timeout",
                    "missing_artifacts": [],
                    "verifier_output": "verifier docker build timed out",
                    "verifier_sec": round(time.time() - ver_started, 2),
                    "verifier_image_digest": "",
                }
            if build_proc.returncode != 0:
                err = _decode_bytes(build_proc.stderr) or _decode_bytes(build_proc.stdout)
                return {
                    "passed": False,
                    "reward": 0.0,
                    "reward_source": "verifier_build_error",
                    "missing_artifacts": [],
                    "verifier_output": truncate_output(err, 1200),
                    "verifier_sec": round(time.time() - ver_started, 2),
                    "verifier_image_digest": "",
                }
        ver_digest = get_docker_image_digest(ver_image)

        tar_artifacts: list[dict[str, Any]] = []
        for art in task.artifacts:
            norm = art.rstrip("/") or "/"
            cp_out = _run_subprocess(
                ["docker", "cp", f"{sandbox.agent_cid}:{norm}", "-"],
                timeout=120.0,
            )
            if cp_out.returncode != 0 or not cp_out.stdout:
                missing.append(art)
            else:
                parent = posixpath.dirname(norm) or "/"
                tar_artifacts.append({"norm": norm, "parent": parent, "tar_bytes": cp_out.stdout})

        run_proc = _run_subprocess(
            ["docker", "run", "-d", "--name", f"tb41-ver-{slug}-{uid}", ver_image, "sleep", "infinity"],
            timeout=60.0,
        )
        if run_proc.returncode != 0:
            err = _decode_bytes(run_proc.stderr) or _decode_bytes(run_proc.stdout)
            return {
                "passed": False,
                "reward": 0.0,
                "reward_source": "verifier_start_error",
                "missing_artifacts": missing,
                "verifier_output": truncate_output(err, 1000),
                "verifier_sec": round(time.time() - ver_started, 2),
                "verifier_image_digest": ver_digest,
            }
        ver_cid = _decode_bytes(run_proc.stdout).strip() or f"tb41-ver-{slug}-{uid}"

        for item in tar_artifacts:
            parent = item["parent"]
            _run_subprocess(["docker", "exec", ver_cid, "mkdir", "-p", parent], timeout=30.0)
            _run_subprocess(
                ["docker", "cp", "-", f"{ver_cid}:{parent}"],
                input_bytes=item["tar_bytes"],
                timeout=120.0,
            )

        test_timeout = max(120.0, task.verifier_timeout_sec)
        try:
            test_proc = _run_subprocess(
                [
                    "docker",
                    "exec",
                    ver_cid,
                    "bash",
                    "-lc",
                    "mkdir -p /logs/verifier && chmod +x /tests/test.sh && bash /tests/test.sh",
                ],
                timeout=test_timeout,
            )
            test_exit = test_proc.returncode
            ver_log = (_decode_bytes(test_proc.stdout) + "\n" + _decode_bytes(test_proc.stderr)).strip()
        except subprocess.TimeoutExpired as exc:
            test_exit = 124
            ver_log = f"[VERIFIER TIMEOUT after {test_timeout}s]\n" + _decode_bytes(exc.stdout) + "\n" + _decode_bytes(exc.stderr)

        txt_proc = _run_subprocess(["docker", "exec", ver_cid, "cat", "/logs/verifier/reward.txt"], timeout=15.0)
        reward_txt = _decode_bytes(txt_proc.stdout) if txt_proc.returncode == 0 else None

        json_proc = _run_subprocess(["docker", "exec", ver_cid, "cat", "/logs/verifier/reward.json"], timeout=15.0)
        reward_json = _decode_bytes(json_proc.stdout) if json_proc.returncode == 0 else None

        passed, reward, source = parse_reward_outputs(reward_txt, reward_json, test_exit)
        return {
            "passed": passed,
            "reward": reward,
            "reward_source": source,
            "test_exit_code": test_exit,
            "missing_artifacts": missing,
            "verifier_output": truncate_output(ver_log, 1800),
            "verifier_sec": round(time.time() - ver_started, 2),
            "verifier_image_digest": ver_digest,
        }
    finally:
        if ver_cid:
            _run_subprocess(["docker", "rm", "-f", ver_cid], timeout=30.0)
        if remove_image:
            _run_subprocess(["docker", "rmi", "-f", ver_image], timeout=30.0)


def build_system_prompt(mode: str) -> str:
    """Build system prompt tailored to Terminal-Bench V5 JEPA or ReAct baseline."""
    if mode == "jepa_v5":
        return (
            "You are Code-JEPA V5, an expert autonomous systems/software engineer operating inside an isolated Ubuntu/Debian Linux Docker container.\n"
            "Before every action you MUST:\n"
            "1. Predict the outcome (`predicted_outcome`) of the action BEFORE executing it.\n"
            "2. On Step 1, include a concise `macro_plan` JSON object with keys `goal_breakdown` (list), `key_files_or_artifacts` (list), and `verification_checklist` (list).\n"
            "3. Batch file reading using `read_files` (up to 6 paths at once), use `patch_file` for surgical edits (faster and safer than rewriting huge files), and optionally attach a short `note` field to persist key findings in Working Memory so they never get forgotten.\n"
            "4. Use `checkpoint` before risky refactors or irreversible builds, and `rollback` if an approach degrades state or produces repeated [SURPRISE] failures.\n"
            "5. Verify every requirement in the prompt (exact paths, formats, schemas, runtime commands) directly in the container before returning `finish`.\n\n"
            "Respond ONLY with a single valid JSON object matching one of these shapes (optional `note` string supported on any action):\n"
            '- {"thought": "...", "predicted_outcome": "...", "macro_plan": {...}, "action": "exec", "command": "..."}\n'
            '- {"thought": "...", "predicted_outcome": "...", "action": "read_files", "paths": ["/abs/a", "/abs/b"]}\n'
            '- {"thought": "...", "predicted_outcome": "...", "action": "patch_file", "path": "/abs/path", "old_str": "...", "new_str": "..."}\n'
            '- {"thought": "...", "predicted_outcome": "...", "action": "write_file", "path": "/abs/path", "content": "..."}\n'
            '- {"thought": "...", "predicted_outcome": "...", "action": "checkpoint", "label": "..."}\n'
            '- {"thought": "...", "predicted_outcome": "...", "action": "rollback", "checkpoint_id": "..."}\n'
            '- {"thought": "...", "predicted_outcome": "...", "action": "finish", "summary": "..."}\n'
        )
    return (
        "You are an autonomous software engineer operating inside a Linux Docker container.\n"
        "Respond ONLY with a single valid JSON object matching one of:\n"
        '- {"thought": "...", "predicted_outcome": "...", "action": "exec", "command": "..."}\n'
        '- {"thought": "...", "predicted_outcome": "...", "action": "read_files", "paths": ["/abs/a"]}\n'
        '- {"thought": "...", "predicted_outcome": "...", "action": "patch_file", "path": "/abs/path", "old_str": "...", "new_str": "..."}\n'
        '- {"thought": "...", "predicted_outcome": "...", "action": "write_file", "path": "/abs/path", "content": "..."}\n'
        '- {"thought": "...", "predicted_outcome": "...", "action": "finish", "summary": "..."}\n'
    )


def format_turn_prompt(
    task: TaskSpec,
    *,
    recon_summary: str,
    history: list[dict[str, Any]],
    macro_plan: dict[str, Any] | None,
    working_memory: list[str] | None = None,
    checkpoints: list[str] | None = None,
    step: int,
    max_steps: int,
    gate_notice: str | None = None,
) -> str:
    """Assemble compact stateful prompt for the current step."""
    budget_label = f"Step {step}/{max_steps}" if max_steps > 0 else f"Step {step} (time-boxed)"
    parts = [
        f"## Task: {task.task_id} ({task.category})",
        budget_label,
        "",
        "### Problem Instruction",
        task.instruction.strip(),
        "",
        "### Container Environment Recon (Step 0)",
        recon_summary.strip(),
    ]
    if macro_plan:
        parts.extend(["", "### Current Macro Plan", json.dumps(macro_plan, ensure_ascii=False)])
    if working_memory:
        parts.extend(["", "### Persistent Working Memory"])
        parts.extend(f"- {note}" for note in working_memory[-15:])
    if checkpoints:
        parts.extend(["", f"### Available Checkpoints: {', '.join(checkpoints)}"])
    if history:
        parts.extend(["", "### Recent Execution Trace"])
        for item in history[-12:]:
            surprise = " [SURPRISE]" if item.get("surprise") else ""
            parts.append(
                f"- Step {item['step']} `{item['action']}`{surprise}: {item.get('detail', '')}\n"
                f"  Predicted: {item.get('predicted', '')}\n"
                f"  Result (exit={item.get('exit_code')}): {item.get('output', '')}"
            )
    if gate_notice:
        parts.extend(["", f"### IMPORTANT VERIFICATION GATE\n{gate_notice}"])
    parts.extend(["", "Choose your next JSON action now."])
    return "\n".join(parts)


def _build_tools_system_prompt(mode: str) -> str:
    if mode in ("jepa_v8_l1", "jepa_v8_final"):
        return build_v8_l1_system_prompt()
    if mode == "jepa_v5":
        return (
            "You are Code-JEPA V5, an expert autonomous software/systems engineer inside an isolated Linux Docker container.\n"
            "Follow this high-rigor JEPA workflow via tool calls:\n"
            "1. Fast Recon: use `read_files` (up to 6 paths at once) or short `exec` commands to inspect the repo and locate exact deliverables.\n"
            "2. Spec-to-Probe: early in the session, call `write_spec_probe` to build `/tmp/jepa_spec_probe.py` testing every concrete requirement from the Problem Instruction (file existence, schemas, CLI output, edge cases). Output `PASS=X/Y` or pytest counts. The harness automatically snapshots your container whenever probe score improves and rolls back automatically on repeated regressions.\n"
            "3. Surgical Implementation: build working code early (do not procrastinate exploring past step 12 without writing code); prefer `patch_file` for edits and `write_file` for new scripts.\n"
            "4. Verify & Finish: run `run_spec_probe` after edits to confirm fixes, verify all artifacts on disk, then call `finish`."
        )
    return (
        "You are an autonomous software engineer inside a Linux Docker container. "
        "Use `read_files`, `exec`, `patch_file`, and `write_file` to solve and verify the task, then call `finish`."
    )


def _summarize_tool_args_for_log(fn_name: str, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return compact secret-safe tool args summary and optional diff/write snippet for Stage 3 training."""
    summary: dict[str, Any] = {}
    diff_snippet = ""
    if fn_name == "exec":
        summary["command"] = str(args.get("command") or "")[:400]
    elif fn_name == "read_files":
        paths = args.get("paths") or []
        summary["paths"] = [str(p) for p in paths[:6]] if isinstance(paths, list) else []
    elif fn_name == "patch_file":
        path = str(args.get("path") or "")
        old_s = str(args.get("old_str") or "")
        new_s = str(args.get("new_str") or "")
        summary["path"] = path
        summary["old_chars"] = len(old_s)
        summary["new_chars"] = len(new_s)
        diff_snippet = f"--- {path}\n-{old_s[:600]}\n+{new_s[:600]}"
    elif fn_name == "write_file":
        path = str(args.get("path") or "")
        content = str(args.get("content") or "")
        summary["path"] = path
        summary["chars"] = len(content)
        diff_snippet = f"+++ {path}\n{content[:1000]}"
    elif fn_name in ("write_spec_probe", "run_spec_probe"):
        summary["probe_path"] = str(args.get("probe_path") or "/tmp/jepa_spec_probe.py")
        if args.get("run_command"):
            summary["run_command"] = str(args.get("run_command"))[:200]
    elif fn_name == "update_project_state":
        summary["clauses_n"] = len(args.get("clauses_update") or [])
        summary["dataflows_n"] = len(args.get("dataflows_update") or [])
        summary["ambiguities_n"] = len(args.get("ambiguities_update") or [])
    elif fn_name == "finish":
        summary["summary"] = str(args.get("summary") or "")[:300]
    if args.get("predicted_outcome"):
        summary["predicted_outcome"] = str(args.get("predicted_outcome"))[:240]
    return summary, diff_snippet


def _query_p2_predictor(
    p2_url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    """Fail-open localhost HTTP call to RTX 4060 P2 Terminal-JEPA inference server."""
    if not p2_url:
        return None
    import urllib.request

    url = p2_url.rstrip("/") + "/score"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) and data.get("ok") else None
    except Exception:
        return None
    return None


def _run_tools_episode_loop(
    task: TaskSpec,
    provider: Any,
    sb: DockerSandbox,
    recon_summary: str,
    *,
    mode: str,
    max_steps: int,
    task_timeout: float,
    max_stall_steps: int,
    cmd_timeout: float,
    critic_provider: Any = None,
    max_total_tokens: int = 0,
    max_net_tokens: int = 0,
    trajectory_dir: Path | None = None,
    extra_init_context: str = "",
    temperature: float = 0.1,
    p2_url: str = "",
) -> dict[str, Any]:
    """Native multi-turn OpenAI tool-calling loop with Spec-to-Probe + Layer 0 audit telemetry."""
    loop_started = time.time()
    step_cap = max_steps if max_steps > 0 else 500
    tools = build_tool_definitions(mode)
    sys_prompt = _build_tools_system_prompt(mode)
    sys_prompt_sha256 = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()
    sampling_params = {"temperature": float(temperature), "max_tokens": 6144}
    active_critic = critic_provider if critic_provider is not None else provider
    has_distinct_critic = critic_provider is not None and critic_provider is not provider

    traj_path: Path | None = None
    if trajectory_dir is not None:
        trajectory_dir.mkdir(parents=True, exist_ok=True)
        traj_path = trajectory_dir / f"{safe_docker_slug(task.task_id)}_{sb.run_uid}.jsonl"

    is_v8 = mode in ("jepa_v8_l1", "jepa_v8_final")
    is_jepa = mode in ("jepa_v5", "jepa_v8_l1", "jepa_v8_final")
    project_state: PersistentProjectState | None = (
        PersistentProjectState.from_instruction(task.task_id, task.instruction)
        if is_v8
        else None
    )
    p2_active = bool(p2_url and p2_url.strip())
    p2_episode_id = f"{safe_docker_slug(task.task_id)}_{sb.run_uid}"
    p2_tracker = _EpisodeFeatureTracker() if p2_active else None
    p2_state_num = p2_tracker.initial_state() if p2_tracker is not None else None
    p2_state_text = "[INIT] empty terminal episode state"
    p2_calls = 0
    p2_errors = 0
    p2_advisories = 0
    p2_risk_sum = 0.0

    critic_calls = 0
    critic_in_tokens = 0
    critic_out_tokens = 0
    spec_architect_used = False
    blueprint_block = ""
    if is_jepa and has_distinct_critic and callable(getattr(active_critic, "chat_with_tools", None)):
        init_snapshot = _collect_workspace_snapshot(sb, [], max_chars=14000)
        bp, bp_in, bp_out = _run_spec_architect_critic(active_critic, task, recon_summary, init_snapshot)
        if bp:
            spec_architect_used = True
            critic_calls += 1
            critic_in_tokens += bp_in
            critic_out_tokens += bp_out
            blueprint_block = f"\n\n### World-Model Spec-Architect Blueprint\n{bp}"

    ledger_block = ""
    if project_state is not None:
        ledger_block = f"\n\n{project_state.render_compact_block(max_chars=3200)}"

    extra_block = f"\n\n{extra_init_context.strip()}" if extra_init_context and extra_init_context.strip() else ""

    init_user = (
        f"## Task: {task.task_id} ({task.category})\n\n"
        f"### Problem Instruction\n{task.instruction.strip()}\n\n"
        f"### Container Environment Recon (Step 0)\n{recon_summary.strip()}"
        f"{ledger_block}"
        f"{extra_block}"
        f"{blueprint_block}\n\n"
        "Start by inspecting relevant files and building your solution."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": init_user},
    ]

    prompt_chars = 0
    response_chars = 0
    actor_in_tokens = 0
    actor_out_tokens = 0
    cached_input_tokens = 0
    server_models_seen: set[str] = set()
    system_fingerprints_seen: set[str] = set()
    steps_used = 0
    mutations_done = 0
    code_writes_done = 0
    touched_paths: list[str] = []
    surprise_count = 0
    probe_runs = 0
    probe_cmd = ""
    probe_records: dict[str, str] = {}
    best_probe_score = -1.0
    last_probe_score = -1.0
    best_ckpt_id = ""
    regressions_in_a_row = 0
    auto_rollbacks = 0
    probe_dirty = True
    verify_gate_triggered = False
    adversarial_gate_triggered = False
    stuck_pivot_count = 0
    last_pivot_step = -99
    compactions = 0
    last_compaction_step = -99
    steps_since_improvement = 0
    milestone_probe_sent = False
    milestone_code_sent = False
    consecutive_llm_errs = 0
    last_cmd_sig: tuple[str, int] | None = None
    repeat_fail_count = 0
    prev_tool_sig: tuple[str, str] | None = None
    stall_steps = 0
    stop_reason = "max_steps"
    finish_summary = ""
    fatal_error: str | None = None

    def _exec_single_tool(fn_name: str, args: dict[str, Any], step_num: int) -> tuple[str, bool, bool]:
        """Execute one tool call; returns `(output_text, is_productive, should_finish)`."""
        nonlocal mutations_done, code_writes_done, surprise_count, probe_runs, probe_cmd
        nonlocal best_probe_score, last_probe_score, best_ckpt_id, regressions_in_a_row
        nonlocal auto_rollbacks, probe_dirty, verify_gate_triggered, adversarial_gate_triggered
        nonlocal steps_since_improvement, critic_calls, critic_in_tokens, critic_out_tokens
        nonlocal last_cmd_sig, repeat_fail_count, finish_summary, stop_reason

        pred = str(args.get("predicted_outcome") or "")
        if fn_name == "update_project_state":
            if project_state is None:
                return "update_project_state is only active in jepa_v8_l1/jepa_v8_final mode.", False, False
            upd = project_state.apply_update(args)
            rd = upd["readiness"]
            return (
                f"[PROJECT STATE UPDATED #{project_state.updates_count}] "
                f"clauses_updated={upd['updated_clauses']} dataflows_updated={upd['updated_dataflows']} "
                f"ambiguities_updated={upd['updated_ambiguities']}\n"
                f"Readiness: ready={rd['ready']} verified={rd['verified_count']}/{rd['mandatory_total']} "
                f"missing_impl={rd['missing_impl_clauses']} pending_dataflows={rd['pending_dataflows']} "
                f"open_ambiguities={rd['open_ambiguities']}",
                True,
                False,
            )

        if fn_name == "finish":
            candidate_summary = str(args.get("summary") or "")
            if is_jepa and mutations_done > 0 and not adversarial_gate_triggered and step_num < step_cap:
                adversarial_gate_triggered = True
                verify_gate_triggered = True
                probe_src = ""
                if probe_cmd:
                    rf = sb.read_files(["/tmp/jepa_spec_probe.py"])
                    probe_src = rf.get("output", "")
                code_snap = _collect_workspace_snapshot(sb, touched_paths, max_chars=14000)
                if is_v8 and project_state is not None:
                    audit_prompt = format_v8_l1_adversarial_audit_prompt(
                        task.task_id,
                        task.instruction,
                        project_state,
                        candidate_summary,
                        probe_src,
                        code_snap,
                    )
                    try:
                        ar = active_critic.chat_with_tools(
                            [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are Code-JEPA V8'' Layer 1 Semantic Contract Auditor. "
                                        "Falsify completion claims strictly under the 5-Tier Evidence Hierarchy "
                                        "(Explicit Spec > IO Schema > Examples > Existing Code [may be buggy!] > Inference)."
                                    ),
                                },
                                {"role": "user", "content": audit_prompt},
                            ],
                            tools=None,
                            max_tokens=1800,
                            temperature=0.15,
                        )
                    except Exception:
                        ar = None
                    if isinstance(ar, dict):
                        au = ar.get("usage") if isinstance(ar.get("usage"), dict) else {}
                        c_in = int(au.get("prompt_tokens") or 0)
                        c_out = int(au.get("completion_tokens") or 0)
                        critique = str(ar.get("content") or ar.get("reasoning_content") or "").strip()[:3000]
                    else:
                        c_in, c_out = 0, 0
                        critique = "Verify all [MUST]/[SCHEMA] clauses and closed-loop input-to-output dataflows."
                    rd = project_state.audit_completion_readiness()
                    rd_note = ""
                    if not rd["ready"]:
                        rd_note = (
                            f"\n[LEDGER GAPS] verified={rd['verified_count']}/{rd['mandatory_total']} "
                            f"missing_impl={rd['missing_impl_clauses']} missing_probe={rd['missing_probe_clauses']} "
                            f"pending_dataflows={rd['pending_dataflows']} open_ambiguities={rd['open_ambiguities']}\n"
                        )
                    critique = f"{rd_note}{critique}".strip()
                else:
                    critique, c_in, c_out = _run_adversarial_critic(
                        active_critic,
                        task,
                        candidate_summary,
                        probe_src,
                        code_snap,
                    )
                critic_calls += 1
                critic_in_tokens += c_in
                critic_out_tokens += c_out
                if "NO_CRITICAL_DEFECTS" in critique.upper() and best_probe_score >= 1000.0 and not probe_dirty:
                    if is_v8:
                        # Anti-self-certification fix from Stage 1: never let self-marked ready=True
                        # skip adversarial probing unless >= 5 real executable assertions passed!
                        min_verified_probe = best_probe_score >= 1005.0
                        if min_verified_probe and (project_state is None or project_state.audit_completion_readiness()["ready"]):
                            finish_summary = candidate_summary
                            stop_reason = "finish"
                            return "Adversarial code audit confirmed NO_CRITICAL_DEFECTS with >=5 verified probe assertions.", True, True
                    else:
                        finish_summary = candidate_summary
                        stop_reason = "finish"
                        return "Adversarial code audit confirmed NO_CRITICAL_DEFECTS. Task completion acknowledged.", True, True
                return (
                    "[JEPA ADVERSARIAL CRITIC GATE] Your first `finish` was intercepted after auditing your code & probe against the spec.\n"
                    "Before finishing, inspect these findings, write/update `/tmp/jepa_adversarial_probe.py` using `write_spec_probe` with `probe_path=\"/tmp/jepa_adversarial_probe.py\"`, fix any failures discovered, re-run your main probe, and only then call `finish` again:\n\n"
                    f"{critique}",
                    False,
                    False,
                )
            if is_jepa and mutations_done > 0 and probe_dirty and not verify_gate_triggered and step_num < step_cap:
                verify_gate_triggered = True
                hint = (
                    "run_spec_probe"
                    if probe_cmd
                    else "an explicit `exec` verification checking all deliverable paths & outputs"
                )
                return (
                    f"[PRE-FINISH VERIFICATION GATE] Blocked finish: execute {hint} after your latest edits before calling `finish`.",
                    False,
                    False,
                )
            finish_summary = candidate_summary
            stop_reason = "finish"
            return "Task completion acknowledged.", True, True

        if fn_name == "read_files":
            if is_jepa and step_num >= 12 and not probe_cmd and code_writes_done == 0:
                return (
                    "[JEPA HARD GATE] 12+ steps spent exploring without creating a spec probe or writing deliverable code. "
                    "Call `write_spec_probe` NOW to build `/tmp/jepa_spec_probe.py` against a baseline failure, or immediately write/patch the deliverable.",
                    False,
                    False,
                )
            paths = [str(p).strip() for p in (args.get("paths") or []) if str(p).strip()][:6]
            res = sb.read_files(paths)
            return res["output"], bool(res["exit_code"] == 0), False

        if fn_name == "patch_file":
            p = str(args.get("path") or "").strip()
            res = sb.patch_file(p, str(args.get("old_str") or ""), str(args.get("new_str") or ""))
            if res["exit_code"] == 0:
                mutations_done += 1
                probe_dirty = True
                if not p.startswith("/tmp"):
                    code_writes_done += 1
                    touched_paths.append(p)
                    steps_since_improvement = 0
            else:
                surprise_count += 1
            return f"exit={res['exit_code']}\n{res['output']}", bool(res["exit_code"] == 0), False

        if fn_name == "write_file":
            p = str(args.get("path") or "").strip()
            res = sb.write_file(p, str(args.get("content") or ""))
            if res["exit_code"] == 0:
                mutations_done += 1
                probe_dirty = True
                if not p.startswith("/tmp"):
                    code_writes_done += 1
                    touched_paths.append(p)
                    steps_since_improvement = 0
            else:
                surprise_count += 1
            return f"exit={res['exit_code']}\n{res['output']}", bool(res["exit_code"] == 0), False

        if fn_name in ("write_spec_probe", "run_spec_probe"):
            is_primary_probe = True
            if fn_name == "write_spec_probe":
                content = str(args.get("content") or "")
                raw_probe_path = str(args.get("probe_path") or "").strip()
                run_cmd_arg = str(args.get("run_command") or "").strip()
                cmd_tmp_matches = re.findall(r"(/tmp/[A-Za-z0-9_.\-/]+\.(?:py|sh|ts|js))", run_cmd_arg)
                if raw_probe_path:
                    probe_path = raw_probe_path
                elif cmd_tmp_matches:
                    probe_path = cmd_tmp_matches[0]
                else:
                    probe_path = "/tmp/jepa_spec_probe.py"
                if not probe_path.startswith("/tmp/"):
                    return f"Refused `probe_path={probe_path!r}`: probe scripts must stay under `/tmp/`.", False, False
                if not run_cmd_arg:
                    run_cmd_arg = f"python3 {probe_path}"
                elif cmd_tmp_matches and probe_path not in cmd_tmp_matches:
                    return (
                        f"Refused mismatched write_spec_probe: probe_path={probe_path!r} does not match "
                        f"run_command={run_cmd_arg!r}. Pass matching `probe_path` and `run_command` so you "
                        "do not overwrite `/tmp/jepa_spec_probe.py`.",
                        False,
                        False,
                    )
                wres = sb.write_file(probe_path, content)
                if wres["exit_code"] != 0:
                    return f"Failed writing probe: {wres['output']}", False, False
                is_primary_probe = (probe_path == "/tmp/jepa_spec_probe.py") or (not probe_cmd)
                if is_primary_probe:
                    probe_cmd = run_cmd_arg
                probe_records[probe_path] = run_cmd_arg
                active_cmd = run_cmd_arg
            else:
                if not probe_cmd:
                    return "No spec probe registered yet. Call `write_spec_probe` first.", False, False
                active_cmd = probe_cmd
            probe_runs += 1
            res = sb.exec_cmd(active_cmd, timeout=cmd_timeout)
            ok, score = parse_probe_score(res["exit_code"], res["output"])
            if is_primary_probe:
                last_probe_score = score
            if ok:
                if is_primary_probe:
                    probe_dirty = False
            else:
                surprise_count += 1
            tag = "SPEC PROBE" if is_primary_probe else "AUXILIARY PROBE"
            extra_msgs: list[str] = [f"[{tag} score={score} ok={ok} best={best_probe_score}]"]
            if is_primary_probe and res["exit_code"] not in (2, 126, 127):
                if score > best_probe_score:
                    best_probe_score = score
                    regressions_in_a_row = 0
                    steps_since_improvement = 0
                    ck = sb.create_checkpoint(f"best_{int(score)}")
                    if ck.get("ok"):
                        best_ckpt_id = str(ck["checkpoint_id"])
                        if project_state is not None:
                            project_state.best_checkpoint_id = best_ckpt_id
                            project_state.best_probe_score = best_probe_score
                        extra_msgs.append(f"[AUTO-CHECKPOINT] Saved {best_ckpt_id} at improved score {score}")
                elif best_ckpt_id and score < best_probe_score:
                    regressions_in_a_row += 1
                    extra_msgs.append(
                        f"[JEPA REGRESSION SURPRISE] Probe score dropped {best_probe_score} -> {score} "
                        f"(consecutive regressions={regressions_in_a_row}/2)."
                    )
                    if regressions_in_a_row >= 2:
                        rb = sb.rollback_to(best_ckpt_id)
                        if rb.get("ok"):
                            auto_rollbacks += 1
                            regressions_in_a_row = 0
                            last_probe_score = best_probe_score
                            extra_msgs.append(
                                f"[AUTO-ROLLBACK] Reverted container filesystem to {best_ckpt_id} (score={best_probe_score}). "
                                "Try a different hypothesis instead of repeating the broken change."
                            )
            elif not is_primary_probe and not ok:
                extra_msgs.append(
                    "[AUXILIARY PROBE FAILED] Fix the edge-case failure discovered by this probe, then re-run both this probe and `run_spec_probe`."
                )
            elif ok:
                regressions_in_a_row = 0
            return "\n".join(extra_msgs) + f"\nexit={res['exit_code']}\n{res['output']}", True, False

        if fn_name == "exec":
            cmd = str(args.get("command") or "").strip()
            if last_cmd_sig == (cmd, 1) and repeat_fail_count >= 2:
                return "[ANTI-LOOP GATE] Refused identical failing command 3x in a row. Change strategy or inspect files.", False, False
            res = sb.exec_cmd(cmd, timeout=cmd_timeout)
            if not res.get("blocked"):
                mutations_done += 1
                probe_dirty = True
            if res["exit_code"] != 0:
                repeat_fail_count = (repeat_fail_count + 1) if (last_cmd_sig and last_cmd_sig[0] == cmd) else 1
                last_cmd_sig = (cmd, 1)
                if compute_surprise_tag(pred, res["exit_code"], res["output"]):
                    surprise_count += 1
                return f"[SURPRISE exit={res['exit_code']}]\n{res['output']}", False, False
            repeat_fail_count = 0
            last_cmd_sig = None
            return f"exit=0\n{res['output']}", True, False

        return f"Unsupported tool {fn_name!r}", False, False

    def _current_total_tokens() -> int:
        cur_in = (actor_in_tokens if actor_in_tokens > 0 else estimate_tokens(prompt_chars)) + critic_in_tokens
        cur_out = (actor_out_tokens if actor_out_tokens > 0 else estimate_tokens(response_chars)) + critic_out_tokens
        return cur_in + cur_out

    def _current_net_tokens() -> int:
        cur_in = actor_in_tokens if actor_in_tokens > 0 else estimate_tokens(prompt_chars)
        uncached_in = max(0, cur_in - cached_input_tokens)
        cur_out = actor_out_tokens if actor_out_tokens > 0 else estimate_tokens(response_chars)
        return uncached_in + cur_out + critic_in_tokens + critic_out_tokens

    def _log_trajectory_step(
        step_num: int,
        fn_name: str,
        parsed_args: dict[str, Any],
        out_txt: str,
        *,
        probe_before: float,
        probe_after: float,
        surprise_delta: int,
        last_cached: int,
        p2_res: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        arg_summary, diff_snip = _summarize_tool_args_for_log(fn_name, parsed_args)
        exit_m = re.search(r"exit=(-?\d+)", out_txt[:160])
        exit_code = int(exit_m.group(1)) if exit_m else 0
        rec = {
            "task_id": task.task_id,
            "category": task.category,
            "mode": mode,
            "step": step_num,
            "tool_name": fn_name,
            "tool_args_summary": arg_summary,
            "diff_snippet": diff_snip,
            "exit_code": exit_code,
            "output_snippet": truncate_output(out_txt, 1400),
            "probe_score_before": probe_before if probe_before >= 0 else None,
            "probe_score_after": probe_after if probe_after >= 0 else None,
            "surprise": surprise_delta > 0,
            "elapsed_sec": round(time.time() - loop_started, 2),
            "cum_total_tokens": _current_total_tokens(),
            "cached_tokens": last_cached,
            "p2_step_risk": p2_res.get("step_risk") if p2_res else None,
            "p2_future_risk": p2_res.get("future_risk") if p2_res else None,
        }
        if traj_path is not None:
            with traj_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    for step in range(1, step_cap + 1):
        if task_timeout > 0 and (time.time() - loop_started) >= task_timeout:
            stop_reason = "task_timeout"
            break
        if max_total_tokens > 0 and _current_total_tokens() >= max_total_tokens:
            stop_reason = "token_budget_exceeded"
            break
        if max_net_tokens > 0 and _current_net_tokens() >= max_net_tokens:
            stop_reason = "token_budget_exceeded"
            break
        steps_used = step
        steps_since_improvement += 1
        if (step - last_compaction_step) >= 6 and compact_messages_in_place(messages):
            compactions += 1
            last_compaction_step = step
            if project_state is not None:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[PERSISTENT PROJECT STATE REFRESH AFTER COMPACTION]\n"
                            f"{project_state.render_compact_block(max_chars=3000)}"
                        ),
                    }
                )
        prompt_chars += sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)

        reply = provider.chat_with_tools(messages, tools=tools, max_tokens=6144, temperature=temperature)
        if reply is None:
            consecutive_llm_errs += 1
            err_str = str(getattr(provider, "last_error", "") or "empty LLM response")
            if consecutive_llm_errs >= 5 or any(m in err_str.lower() for m in _TRANSIENT_OR_NET_ERRS):
                fatal_error = f"Aborted after LLM error: {err_str}"
                stop_reason = "llm_error"
                break
            time.sleep(10.0)
            continue

        consecutive_llm_errs = 0
        content_str = str(reply.get("content") or "")
        tool_calls = list(reply.get("tool_calls") or [])
        response_chars += len(content_str) + len(json.dumps(tool_calls, ensure_ascii=False))
        usage = reply.get("usage")
        turn_cached = 0
        if isinstance(usage, dict):
            actor_in_tokens += int(usage.get("prompt_tokens") or 0)
            actor_out_tokens += int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict) and details.get("cached_tokens") is not None:
                turn_cached = max(0, int(details["cached_tokens"]))
            elif usage.get("prompt_cache_hit_tokens") is not None:
                turn_cached = max(0, int(usage["prompt_cache_hit_tokens"]))
        if reply.get("cached_tokens") is not None:
            try:
                turn_cached = max(turn_cached, int(reply["cached_tokens"]))
            except (TypeError, ValueError):
                pass
        cached_input_tokens += turn_cached
        srv_model = str(reply.get("server_model") or "").strip()
        if srv_model:
            server_models_seen.add(srv_model)
        srv_fp = str(reply.get("system_fingerprint") or "").strip()
        if srv_fp:
            system_fingerprints_seen.add(srv_fp)

        if not tool_calls:
            # Non-fatal fallback: see if model emitted a legacy JSON action inside content, else nudge cleanly
            maybe_json = extract_json_object(content_str)
            if isinstance(maybe_json, dict) and maybe_json.get("action"):
                act = normalize_agent_action(maybe_json, mode=mode)
                fn = act["action"]
                if fn != "invalid":
                    out_txt, productive, should_finish = _exec_single_tool(fn, act, step)
                    messages.append({"role": "assistant", "content": content_str})
                    messages.append({"role": "user", "content": f"Action `{fn}` result:\n{out_txt}"})
                    if should_finish:
                        break
                    stall_steps = 0 if productive else stall_steps + 1
                    if max_stall_steps > 0 and stall_steps >= max_stall_steps:
                        stop_reason = "stall_detected"
                        break
                    continue

            messages.append({"role": "assistant", "content": content_str or "..."})
            messages.append({
                "role": "user",
                "content": "Invoke a tool call now (`read_files`, `write_spec_probe`, `patch_file`, `write_file`, `exec`, or `finish`) to proceed.",
            })
            stall_steps += 1
            if max_stall_steps > 0 and stall_steps >= max_stall_steps:
                stop_reason = "stall_detected"
                break
            continue

        # Append assistant message with tool_calls (OpenAI schema)
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content_str or None, "tool_calls": tool_calls}
        messages.append(assistant_msg)

        turn_productive = False
        should_finish_turn = False
        turn_sigs: list[tuple[str, str]] = []
        for tc in tool_calls:
            tc_id = str(tc.get("id") or f"call_{step}")
            fn_obj = tc.get("function") or {}
            fn_name = str(fn_obj.get("name") or "").strip()
            raw_args = str(fn_obj.get("arguments") or "{}")
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
            except json.JSONDecodeError as exc:
                parsed_args = None
                out_txt = f"Invalid JSON arguments for `{fn_name}`: {exc}. Retry with valid JSON arguments."
                is_prod, did_fin = False, False
            if parsed_args is not None:
                sig_key = str(parsed_args.get("command") or parsed_args.get("path") or parsed_args.get("paths") or "")
                turn_sigs.append((fn_name, sig_key))
                probe_before = last_probe_score
                surprise_before = surprise_count

                # Strictly causal pre-execution scoring via RTX 4060 P2 Terminal-JEPA
                p2_res: dict[str, Any] | None = None
                if p2_active and p2_tracker is not None and p2_state_num is not None:
                    arg_sum_pre, diff_pre = _summarize_tool_args_for_log(fn_name, parsed_args)
                    pre_row = {
                        "category": task.category,
                        "tool_name": fn_name,
                        "tool_args_summary": arg_sum_pre,
                        "diff_snippet": diff_pre,
                    }
                    a_vec_pre = p2_tracker.encode_action(pre_row)
                    a_txt_pre = build_action_text(pre_row)
                    p2_calls += 1
                    p2_res = _query_p2_predictor(
                        p2_url,
                        {
                            "episode_id": p2_episode_id,
                            "state_text": p2_state_text,
                            "state_num": p2_state_num.tolist(),
                            "action_text": a_txt_pre,
                            "action_num": a_vec_pre.tolist(),
                            "commit_to_history": True,
                        },
                    )
                    if p2_res is None:
                        p2_errors += 1
                    else:
                        p2_risk_sum += float(p2_res.get("step_risk") or 0.0)

                out_txt, is_prod, did_fin = _exec_single_tool(fn_name, parsed_args, step)
                traj_rec = _log_trajectory_step(
                    step,
                    fn_name,
                    parsed_args,
                    out_txt,
                    probe_before=probe_before,
                    probe_after=last_probe_score,
                    surprise_delta=surprise_count - surprise_before,
                    last_cached=turn_cached,
                    p2_res=p2_res,
                )
                if p2_active and p2_tracker is not None:
                    p2_state_num, _ = p2_tracker.step_state(traj_rec)
                    p2_state_text = build_transition_text(traj_rec)
                    if p2_res is not None:
                        sr = float(p2_res.get("step_risk") or 0.0)
                        fr = float(p2_res.get("future_risk") or 0.0)
                        if sr >= 0.80 and (traj_rec.get("exit_code", 0) != 0 or (fn_name in ("patch_file", "write_file") and not probe_cmd)):
                            p2_advisories += 1
                            out_txt = (
                                f"{out_txt}\n[P2-JEPA RISK ADVISORY step_risk={sr:.2f} future_risk={fr:.2f}] "
                                "Latent world model flags high regression/failure risk. Inspect root cause or anchor/re-run `/tmp/jepa_spec_probe.py` before further edits."
                            )
            messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_txt})
            if is_prod and (len(turn_sigs) == 0 or turn_sigs[-1] != prev_tool_sig):
                turn_productive = True
            if did_fin:
                should_finish_turn = True

        if turn_sigs:
            prev_tool_sig = turn_sigs[-1]

        if should_finish_turn:
            break

        if turn_productive:
            stall_steps = 0
        else:
            stall_steps += 1
            if max_stall_steps > 0 and stall_steps >= max_stall_steps:
                stop_reason = "stall_detected"
                break

        # Milestone Gates & Code-Grounded Stuck Pivot Critic
        if is_jepa and step >= 8 and not probe_cmd and not milestone_probe_sent:
            milestone_probe_sent = True
            messages.append({
                "role": "user",
                "content": "[MILESTONE GATE] Step 8 reached with no spec probe yet. Call `write_spec_probe` soon to anchor `/tmp/jepa_spec_probe.py` against all instruction requirements.",
            })
        elif step >= 14 and code_writes_done == 0 and not milestone_code_sent:
            milestone_code_sent = True
            messages.append({
                "role": "user",
                "content": "[MILESTONE GATE] Step 14 reached without modifying or creating any deliverable file yet. Write a working MVP of the target deliverable now via `write_file` or `patch_file`, then iterate against tests.",
            })
        elif (
            is_jepa
            and stuck_pivot_count < 2
            and step >= 18
            and steps_since_improvement >= 12
            and (step - last_pivot_step) >= 14
        ):
            stuck_pivot_count += 1
            last_pivot_step = step
            steps_since_improvement = 0
            tail_txt = "\n".join(
                f"{m.get('role')}: {str(m.get('content') or '')[:350]}"
                for m in messages[-8:]
            )
            code_snap = _collect_workspace_snapshot(sb, touched_paths, max_chars=12000)
            pivot_advice, p_in, p_out = _run_stuck_pivot_critic(active_critic, task, tail_txt, code_snap)
            critic_calls += 1
            critic_in_tokens += p_in
            critic_out_tokens += p_out
            messages.append({
                "role": "user",
                "content": (
                    f"[JEPA STUCK PIVOT #{stuck_pivot_count}] No measurable improvement for 12+ turns. Step back and test this code-grounded diagnosis:\n\n"
                    f"{pivot_advice}"
                ),
            })

    # Best-state guarantee: roll back to best checkpoint if final probe regressed
    if best_ckpt_id and last_probe_score < best_probe_score:
        rb = sb.rollback_to(best_ckpt_id)
        if rb.get("ok"):
            auto_rollbacks += 1

    total_in_tokens = (actor_in_tokens if actor_in_tokens > 0 else estimate_tokens(prompt_chars)) + critic_in_tokens
    total_out_tokens = (actor_out_tokens if actor_out_tokens > 0 else estimate_tokens(response_chars)) + critic_out_tokens
    model_drift = len(server_models_seen) > 1 or len(system_fingerprints_seen) > 1

    return {
        "stop_reason": stop_reason,
        "steps_used": steps_used,
        "agent_exec_sec": round(time.time() - loop_started, 2),
        "system_prompt_sha256": sys_prompt_sha256,
        "sampling_params": sampling_params,
        "cached_input_tokens": cached_input_tokens,
        "net_effective_tokens": _current_net_tokens(),
        "server_models_seen": sorted(server_models_seen),
        "system_fingerprints_seen": sorted(system_fingerprints_seen),
        "model_drift_detected": model_drift,
        "trajectory_path": str(traj_path) if traj_path is not None else "",
        "probe_cmd": probe_cmd,
        "probe_records": dict(probe_records),
        "best_checkpoint_id": best_ckpt_id,
        "project_state_updates": project_state.updates_count if project_state is not None else 0,
        "project_state_readiness": project_state.audit_completion_readiness() if project_state is not None else None,
        "verify_gate_triggered": verify_gate_triggered,
        "adversarial_gate_triggered": adversarial_gate_triggered,
        "stuck_pivot_triggered": stuck_pivot_count > 0,
        "stuck_pivot_count": stuck_pivot_count,
        "spec_architect_used": spec_architect_used,
        "compactions": compactions,
        "checkpoints_created": len(sb.checkpoints),
        "auto_rollbacks": auto_rollbacks,
        "probe_runs": probe_runs,
        "best_probe_score": best_probe_score if best_probe_score >= 0 else None,
        "p2_enabled": p2_active,
        "p2_calls": p2_calls,
        "p2_errors": p2_errors,
        "p2_advisories": p2_advisories,
        "p2_mean_step_risk": round(p2_risk_sum / max(1, p2_calls - p2_errors), 4) if (p2_calls - p2_errors) > 0 else None,
        "surprise_count": surprise_count,
        "working_memory_count": 0,
        "critic_calls": critic_calls,
        "critic_input_tokens": critic_in_tokens,
        "critic_output_tokens": critic_out_tokens,
        "actor_input_tokens": actor_in_tokens if actor_in_tokens > 0 else estimate_tokens(prompt_chars),
        "actor_output_tokens": actor_out_tokens if actor_out_tokens > 0 else estimate_tokens(response_chars),
        "est_input_tokens": total_in_tokens,
        "est_output_tokens": total_out_tokens,
        "actual_input_tokens": total_in_tokens,
        "actual_output_tokens": total_out_tokens,
        "finish_summary": finish_summary,
        "error": fatal_error,
    }


def run_task_episode(
    task: TaskSpec,
    provider: LLMProvider,
    *,
    mode: str = "jepa_v5",
    protocol: str = "tools",
    max_steps: int = 80,
    task_timeout: float = 1800.0,
    max_stall_steps: int = 10,
    cmd_timeout: float = 180.0,
    keep_images: bool = True,
    sandbox: DockerSandbox | None = None,
    critic_provider: Any = None,
    max_total_tokens: int = 0,
    max_net_tokens: int = 0,
    trajectory_dir: Path | None = None,
    enforce_isolation: bool = True,
    p2_url: str = "",
) -> dict[str, Any]:
    """Execute one complete Terminal-Bench 4.1 task inside Docker and return graded metrics."""
    started_at = time.time()
    sb = sandbox or DockerSandbox(task=task)
    ok_start, start_msg = sb.start()
    build_sec = float(getattr(sb, "build_sec", 0.0) or 0.0)
    agent_digest = str(getattr(sb, "agent_image_digest", "") or "")
    if not ok_start:
        return {
            "task_id": task.task_id,
            "category": task.category,
            "mode": mode,
            "protocol": protocol,
            "passed": False,
            "reward": 0.0,
            "stop_reason": "build_error",
            "error": start_msg,
            "steps_used": 0,
            "est_input_tokens": 0,
            "est_output_tokens": 0,
            "build_sec": build_sec,
            "agent_exec_sec": 0.0,
            "verifier_sec": 0.0,
            "agent_image_digest": agent_digest,
            "elapsed_sec": round(time.time() - started_at, 2),
        }

    iso_audit = verify_agent_isolation(sb)
    if enforce_isolation and not iso_audit["ok"]:
        sb.cleanup(remove_image=not keep_images)
        return {
            "task_id": task.task_id,
            "category": task.category,
            "mode": mode,
            "protocol": protocol,
            "passed": False,
            "reward": 0.0,
            "stop_reason": "isolation_error",
            "error": f"Layer 0 isolation audit failed: {iso_audit['violations']}",
            "isolation_audit": iso_audit,
            "steps_used": 0,
            "est_input_tokens": 0,
            "est_output_tokens": 0,
            "build_sec": build_sec,
            "agent_exec_sec": 0.0,
            "verifier_sec": 0.0,
            "agent_image_digest": agent_digest,
            "elapsed_sec": round(time.time() - started_at, 2),
        }

    use_tools = protocol == "tools" and callable(getattr(provider, "chat_with_tools", None))
    if use_tools:
        try:
            recon_res = sb.exec_cmd(
                "pwd; ls -la; if [ -d /app ]; then echo '--- /app ---'; ls -la /app; fi; "
                "for b in python3 uv bun node cargo go gcc g++ rustc; do command -v $b >/dev/null && echo \"bin:$b\"; done",
                timeout=30.0,
            )
            loop_meta = _run_tools_episode_loop(
                task,
                provider,
                sb,
                recon_res["output"],
                mode=mode,
                max_steps=max_steps,
                task_timeout=task_timeout,
                max_stall_steps=max_stall_steps,
                cmd_timeout=cmd_timeout,
                critic_provider=critic_provider,
                max_total_tokens=max_total_tokens,
                max_net_tokens=max_net_tokens,
                trajectory_dir=trajectory_dir,
                p2_url=p2_url,
            )
            grade = grade_separate_verifier(sb, task, remove_image=not keep_images)
            return {
                "task_id": task.task_id,
                "category": task.category,
                "mode": mode,
                "protocol": "tools",
                "passed": grade["passed"],
                "reward": grade["reward"],
                "reward_source": grade["reward_source"],
                "missing_artifacts": grade["missing_artifacts"],
                "verifier_output": grade["verifier_output"],
                "build_sec": build_sec,
                "verifier_sec": float(grade.get("verifier_sec", 0.0) or 0.0),
                "agent_image_digest": agent_digest,
                "verifier_image_digest": str(grade.get("verifier_image_digest", "") or ""),
                "isolation_audit": iso_audit,
                "elapsed_sec": round(time.time() - started_at, 2),
                **loop_meta,
            }
        finally:
            sb.cleanup(remove_image=not keep_images)

    loop_started = time.time()
    prompt_chars = 0
    response_chars = 0
    history: list[dict[str, Any]] = []
    macro_plan: dict[str, Any] | None = None
    working_memory: list[str] = []
    mutations_done = 0
    verify_gate_triggered = False
    gate_notice: str | None = None
    consecutive_llm_errs = 0
    last_cmd_sig: tuple[str, int] | None = None
    repeat_fail_count = 0
    prev_action_sig: tuple[str, str] | None = None
    stall_steps = 0
    finish_summary = ""
    fatal_error: str | None = None
    stop_reason = "max_steps"

    try:
        # Free Step 0 environment reconnaissance
        recon_res = sb.exec_cmd(
            "pwd; ls -la; if [ -d /app ]; then echo '--- /app ---'; ls -la /app; fi; "
            "for b in python3 uv bun node cargo go gcc g++ rustc; do command -v $b >/dev/null && echo \"bin:$b\"; done",
            timeout=30.0,
        )
        recon_summary = recon_res["output"]
        sys_prompt = build_system_prompt(mode)
        step_cap = max_steps if max_steps > 0 else 500

        for step in range(1, step_cap + 1):
            if task_timeout > 0 and (time.time() - loop_started) >= task_timeout:
                stop_reason = "task_timeout"
                break

            user_prompt = format_turn_prompt(
                task,
                recon_summary=recon_summary,
                history=history,
                macro_plan=macro_plan,
                working_memory=working_memory,
                checkpoints=list(sb.checkpoints.keys()),
                step=step,
                max_steps=max_steps,
                gate_notice=gate_notice,
            )
            gate_notice = None
            prompt_chars += len(sys_prompt) + len(user_prompt)

            raw = provider.complete_json(sys_prompt, user_prompt, max_tokens=6144)
            if raw is None:
                consecutive_llm_errs += 1
                stall_steps += 1
                err_str = str(getattr(provider, "last_error", "") or "empty LLM response")
                history.append({
                    "step": step,
                    "action": "llm_error",
                    "detail": err_str[:240],
                    "predicted": "",
                    "exit_code": -1,
                    "output": err_str[:240],
                    "surprise": True,
                })
                if consecutive_llm_errs >= 3 or any(m in err_str.lower() for m in _TRANSIENT_OR_NET_ERRS):
                    fatal_error = f"Aborted after LLM error: {err_str}"
                    stop_reason = "llm_error"
                    break
                if max_stall_steps > 0 and stall_steps >= max_stall_steps:
                    stop_reason = "stall_detected"
                    break
                continue

            consecutive_llm_errs = 0
            response_chars += len(json.dumps(raw, ensure_ascii=False))
            act = normalize_agent_action(raw, mode=mode)
            if "macro_plan" in act and macro_plan is None:
                macro_plan = act["macro_plan"]
            note = act.get("note", "")
            if note and (not working_memory or working_memory[-1] != note):
                working_memory.append(note[:240])
                if len(working_memory) > 15:
                    working_memory = working_memory[-15:]

            action_name = act["action"]
            if action_name == "finish":
                if mode == "jepa_v5" and mutations_done > 0 and not verify_gate_triggered and step < step_cap:
                    verify_gate_triggered = True
                    gate_notice = (
                        "PRE-FINISH VERIFICATION GATE: You mutated files or ran commands and requested `finish`. "
                        "Before finishing, run ONE explicit verification command (`exec`) confirming every output "
                        "artifact exists, has exact expected format/content, and any required command runs cleanly."
                    )
                    history.append({
                        "step": step,
                        "action": "finish_blocked_by_gate",
                        "detail": "Pre-finish verification gate intercepted first finish",
                        "predicted": act["predicted_outcome"],
                        "exit_code": 0,
                        "output": "Intercepted to run end-to-end verification before final submission.",
                        "surprise": False,
                    })
                    continue
                finish_summary = act.get("summary", "")
                stop_reason = "finish"
                history.append({
                    "step": step,
                    "action": "finish",
                    "detail": finish_summary[:200],
                    "predicted": act["predicted_outcome"],
                    "exit_code": 0,
                    "output": "Agent declared task complete.",
                    "surprise": False,
                })
                break

            productive = False
            cur_sig: tuple[str, str] = (action_name, "")

            if action_name == "exec":
                cmd = act["command"]
                cur_sig = ("exec", cmd)
                if last_cmd_sig == (cmd, 1) and repeat_fail_count >= 2:
                    res = {
                        "ok": False,
                        "exit_code": 126,
                        "output": "[ANTI-LOOP GATE] Refused identical failing command 3x in a row. Change strategy or inspect logs.",
                        "blocked": True,
                    }
                else:
                    res = sb.exec_cmd(cmd, timeout=cmd_timeout)
                    if not res.get("blocked"):
                        mutations_done += 1
                if res["exit_code"] != 0:
                    repeat_fail_count = (repeat_fail_count + 1) if (last_cmd_sig and last_cmd_sig[0] == cmd) else 1
                    last_cmd_sig = (cmd, 1)
                else:
                    repeat_fail_count = 0
                    last_cmd_sig = None
                    if cur_sig != prev_action_sig:
                        productive = True
                surprise = compute_surprise_tag(act["predicted_outcome"], res["exit_code"], res["output"])
                history.append({
                    "step": step,
                    "action": "exec",
                    "detail": cmd[:200],
                    "predicted": act["predicted_outcome"][:200],
                    "exit_code": res["exit_code"],
                    "output": truncate_output(res["output"], 2400),
                    "surprise": surprise,
                })
            elif action_name == "read_files":
                paths = act.get("paths", [])
                cur_sig = ("read_files", ",".join(paths))
                res = sb.read_files(paths)
                if res["exit_code"] == 0 and cur_sig != prev_action_sig:
                    productive = True
                history.append({
                    "step": step,
                    "action": "read_files",
                    "detail": ", ".join(paths),
                    "predicted": act["predicted_outcome"][:200],
                    "exit_code": res["exit_code"],
                    "output": res["output"],
                    "surprise": res["exit_code"] != 0,
                })
            elif action_name == "patch_file":
                cur_sig = ("patch_file", act["path"])
                res = sb.patch_file(act["path"], act["old_str"], act["new_str"])
                if res["exit_code"] == 0:
                    mutations_done += 1
                    productive = True
                surprise = compute_surprise_tag(act["predicted_outcome"], res["exit_code"], res["output"])
                history.append({
                    "step": step,
                    "action": "patch_file",
                    "detail": act["path"],
                    "predicted": act["predicted_outcome"][:200],
                    "exit_code": res["exit_code"],
                    "output": res["output"],
                    "surprise": surprise,
                })
            elif action_name == "write_file":
                cur_sig = ("write_file", act["path"])
                res = sb.write_file(act["path"], act["content"])
                if res["exit_code"] == 0:
                    mutations_done += 1
                    productive = True
                surprise = compute_surprise_tag(act["predicted_outcome"], res["exit_code"], res["output"])
                history.append({
                    "step": step,
                    "action": "write_file",
                    "detail": f"{act['path']} ({len(act['content'])} chars)",
                    "predicted": act["predicted_outcome"][:200],
                    "exit_code": res["exit_code"],
                    "output": res["output"],
                    "surprise": surprise,
                })
            elif action_name == "checkpoint":
                cur_sig = ("checkpoint", act["label"])
                res = sb.create_checkpoint(act["label"])
                if res["ok"]:
                    productive = True
                history.append({
                    "step": step,
                    "action": "checkpoint",
                    "detail": act["label"],
                    "predicted": act["predicted_outcome"][:200],
                    "exit_code": 0 if res["ok"] else 1,
                    "output": res["output"],
                    "surprise": not res["ok"],
                })
            elif action_name == "rollback":
                cur_sig = ("rollback", act["checkpoint_id"])
                res = sb.rollback_to(act["checkpoint_id"])
                if res["ok"]:
                    productive = True
                history.append({
                    "step": step,
                    "action": "rollback",
                    "detail": act["checkpoint_id"],
                    "predicted": act["predicted_outcome"][:200],
                    "exit_code": 0 if res["ok"] else 1,
                    "output": res["output"],
                    "surprise": not res["ok"],
                })
            else:
                history.append({
                    "step": step,
                    "action": "invalid",
                    "detail": act.get("error", "invalid action"),
                    "predicted": "",
                    "exit_code": 1,
                    "output": "Return a valid JSON action (exec, read_files, patch_file, write_file, checkpoint, rollback, finish).",
                    "surprise": True,
                })

            prev_action_sig = cur_sig
            if productive:
                stall_steps = 0
            else:
                stall_steps += 1
                if max_stall_steps > 0 and stall_steps >= max_stall_steps:
                    stop_reason = "stall_detected"
                    break

        grade = grade_separate_verifier(sb, task, remove_image=not keep_images)
        return {
            "task_id": task.task_id,
            "category": task.category,
            "mode": mode,
            "passed": grade["passed"],
            "reward": grade["reward"],
            "reward_source": grade["reward_source"],
            "stop_reason": stop_reason,
            "missing_artifacts": grade["missing_artifacts"],
            "verifier_output": grade["verifier_output"],
            "steps_used": len(history),
            "verify_gate_triggered": verify_gate_triggered,
            "checkpoints_created": len(sb.checkpoints),
            "surprise_count": sum(1 for h in history if h.get("surprise")),
            "working_memory_count": len(working_memory),
            "est_input_tokens": estimate_tokens(prompt_chars),
            "est_output_tokens": estimate_tokens(response_chars),
            "elapsed_sec": round(time.time() - started_at, 2),
            "finish_summary": finish_summary,
            "error": fatal_error,
        }
    finally:
        sb.cleanup(remove_image=not keep_images)


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str]]:
    """Read genuinely completed `(task_id, mode)` pairs (ignoring infra/network errors) for `--resume`."""
    done: set[tuple[str, str]] = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            stop_r = str(row.get("stop_reason") or "")
            if (
                row.get("task_id")
                and row.get("mode")
                and int(row.get("steps_used", 0)) > 0
                and stop_r not in ("llm_error", "build_error", "isolation_error")
            ):
                done.add((str(row["task_id"]), str(row["mode"])))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return done


def summarize_results(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """Compute pass rate, category breakdown, and estimated token usage across rows."""
    scoped = [r for r in rows if r.get("mode") == mode]
    total = len(scoped)
    passed = sum(1 for r in scoped if r.get("passed"))
    total_in = sum(int(r.get("est_input_tokens", 0)) for r in scoped)
    total_out = sum(int(r.get("est_output_tokens", 0)) for r in scoped)
    critic_in = sum(int(r.get("critic_input_tokens", 0)) for r in scoped)
    critic_out = sum(int(r.get("critic_output_tokens", 0)) for r in scoped)
    critic_calls = sum(int(r.get("critic_calls", 0)) for r in scoped)
    total_sec = round(sum(float(r.get("elapsed_sec", 0.0)) for r in scoped), 2)
    by_cat: dict[str, dict[str, int]] = {}
    for r in scoped:
        cat = str(r.get("category") or "unknown")
        bucket = by_cat.setdefault(cat, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if r.get("passed"):
            bucket["passed"] += 1
    return {
        "benchmark": "terminal-bench-4.1",
        "mode": mode,
        "tasks_evaluated": total,
        "tasks_passed": passed,
        "pass_rate_pct": round((passed / total * 100.0) if total else 0.0, 2),
        "est_input_tokens": total_in,
        "est_output_tokens": total_out,
        "est_total_tokens": total_in + total_out,
        "critic_calls": critic_calls,
        "critic_tokens": critic_in + critic_out,
        "total_elapsed_sec": total_sec,
        "by_category": by_cat,
        "results": scoped,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Terminal-Bench 4.1 against Code-JEPA V5 or ReAct in Docker.")
    parser.add_argument("--tasks-root", type=Path, default=DEFAULT_TASKS_ROOT)
    parser.add_argument("--subset-file", type=Path, default=DEFAULT_SUBSET_FILE)
    parser.add_argument("--task-id", type=str, default="")
    parser.add_argument("--mode", choices=("jepa_v5", "jepa_v8_l1", "jepa_v8_final", "react"), default="jepa_v5")
    parser.add_argument("--p2-url", type=str, default="", help="Optional localhost URL of RTX 4060 P2 predictor server (e.g. http://127.0.0.1:8765)")
    parser.add_argument("--protocol", choices=("tools", "json"), default="tools")
    parser.add_argument("--workers", type=int, default=1, help="Parallel Docker task workers")
    parser.add_argument("--max-steps", type=int, default=80, help="Max turns per task (0=unlimited)")
    parser.add_argument("--max-total-tokens", type=int, default=0, help="Hard per-task raw total token budget ceiling (0=unlimited)")
    parser.add_argument("--max-net-tokens", type=int, default=0, help="Hard per-task net uncached+output token budget ceiling (0=unlimited)")
    parser.add_argument("--task-timeout", type=float, default=1800.0, help="Per-task agent loop wall timeout (s)")
    parser.add_argument("--trajectory-dir", type=Path, default=None, help="Optional directory to persist per-step semantic transition JSONL")
    parser.add_argument("--max-stall-steps", type=int, default=10, help="Consecutive non-productive steps before stopping")
    parser.add_argument("--timeout", type=float, default=180.0, help="LLM request timeout (s)")
    parser.add_argument("--cmd-timeout", type=float, default=180.0, help="Docker exec timeout (s)")
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--critic-model", type=str, default="", help="Optional separate stronger Critic model (e.g. Qwen4-Max)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prune-images", action="store_true", help="Remove base task images after each task")
    parser.add_argument("--jsonl-out", type=Path, default=DEFAULT_JSONL_OUT)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    args = parser.parse_args(argv)

    cfg = WorldModelConfig.from_env(dotenv_path=args.env_file)
    cfg.use_llm_predictor = False
    cfg.llm.timeout_sec = max(10.0, float(args.timeout))
    if args.model:
        cfg.llm.model = args.model

    if not create_llm_provider(cfg.llm).is_configured():
        print("[ERROR] LLM provider is not configured (missing JEPA_API_KEY in .env).", file=sys.stderr)
        return 2

    subset_payload = json.loads(args.subset_file.read_text(encoding="utf-8"))
    task_ids = [item["task_id"] for item in subset_payload.get("tasks", [])]
    if args.task_id:
        wanted = {x.strip() for x in args.task_id.split(",") if x.strip()}
        task_ids = [tid for tid in task_ids if tid in wanted]
        if not task_ids:
            task_ids = sorted(wanted)
    if args.limit > 0:
        task_ids = task_ids[: args.limit]

    args.jsonl_out.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(args.jsonl_out) if args.resume else set()
    keep_images = not args.prune_images
    workers = max(1, int(args.workers))
    io_lock = threading.Lock()

    critic_cfg = WorldModelConfig.from_env(dotenv_path=args.env_file)
    critic_cfg.use_llm_predictor = False
    critic_cfg.llm.timeout_sec = max(10.0, float(args.timeout))
    critic_model_name = args.critic_model.strip()
    if critic_model_name:
        critic_cfg.llm.model = critic_model_name

    print(
        f"Model={cfg.llm.model} Critic={critic_model_name or cfg.llm.model} Mode={args.mode} Protocol={args.protocol} Tasks={len(task_ids)} "
        f"Workers={workers} MaxSteps={args.max_steps} ResumeSkip={len(completed)}"
    )

    pending: list[tuple[int, str, TaskSpec]] = []
    for idx, tid in enumerate(task_ids, 1):
        if (tid, args.mode) in completed:
            print(f"[{idx}/{len(task_ids)}] SKIP (already in JSONL): {tid}")
            continue
        tdir = args.tasks_root / tid
        if not tdir.exists():
            print(f"[{idx}/{len(task_ids)}] MISSING task dir: {tdir}", file=sys.stderr)
            continue
        pending.append((idx, tid, load_task_spec(tdir)))

    def _run_one(item: tuple[int, str, TaskSpec]) -> dict[str, Any]:
        idx, tid, spec = item
        with io_lock:
            print(f"[{idx}/{len(task_ids)}] START {tid} [{spec.category}] ...", flush=True)
        task_provider = create_llm_provider(cfg.llm)
        task_critic = create_llm_provider(critic_cfg.llm) if critic_model_name else None
        res = run_task_episode(
            spec,
            task_provider,
            mode=args.mode,
            protocol=args.protocol,
            max_steps=args.max_steps,
            task_timeout=args.task_timeout,
            max_stall_steps=args.max_stall_steps,
            cmd_timeout=args.cmd_timeout,
            keep_images=keep_images,
            critic_provider=task_critic,
            max_total_tokens=args.max_total_tokens,
            max_net_tokens=args.max_net_tokens,
            trajectory_dir=args.trajectory_dir,
            p2_url=args.p2_url,
        )
        res["model"] = cfg.llm.model
        res["critic_model"] = critic_model_name or cfg.llm.model
        with io_lock:
            if int(res.get("steps_used", 0)) > 0:
                with args.jsonl_out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{idx}/{len(task_ids)}] {status} {tid} reward={res['reward']} "
                f"stop={res.get('stop_reason', '')} steps={res['steps_used']} "
                f"est_tok={res['est_input_tokens'] + res['est_output_tokens']} time={res['elapsed_sec']}s",
                flush=True,
            )
            if res.get("error"):
                print(f"  [ERR {tid}] {res['error'][:200]}", file=sys.stderr, flush=True)
        return res

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_run_one, pending))

    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    if args.jsonl_out.exists():
        wanted_ids = set(task_ids)
        for line in args.jsonl_out.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    row = json.loads(line)
                    if row.get("task_id") in wanted_ids and row.get("mode"):
                        dedup[(str(row["task_id"]), str(row["mode"]))] = row
                except json.JSONDecodeError:
                    continue
    all_rows = list(dedup.values())

    summary = summarize_results(all_rows, args.mode)
    summary["model"] = cfg.llm.model
    summary["critic_model"] = critic_model_name or cfg.llm.model
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nSUMMARY mode={args.mode}: {summary['tasks_passed']}/{summary['tasks_evaluated']} "
        f"({summary['pass_rate_pct']}%) est_tokens={summary['est_total_tokens']} "
        f"time={summary['total_elapsed_sec']}s -> {args.output_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
