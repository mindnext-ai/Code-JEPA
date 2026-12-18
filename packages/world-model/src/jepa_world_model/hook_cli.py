"""Hook CLI bridge compatible with @deepseek-ai/dsh-hooks-claude-code (hooks.json)."""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from typing import Any

from .config import WorldModelConfig
from .engine import JEPAWorldModelEngine
from .models import ActualOutcome


def _try_remote(server_url: str, path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _parse_outcome_from_hook(payload: dict[str, Any]) -> ActualOutcome:
    tool_name = str(payload.get("tool_name") or "unknown")
    tool_response = str(payload.get("tool_response") or "")
    lower = tool_response.lower()
    is_error = any(marker in lower for marker in ("traceback", "error:", "failed", "exit code 1", "permission denied"))
    return ActualOutcome(
        tool_name=tool_name,
        is_error=is_error,
        exit_code=1 if is_error else 0,
        output_summary=tool_response[:300],
    )


def handle_hook_payload(
    payload: dict[str, Any],
    engine: JEPAWorldModelEngine | None = None,
    server_url: str | None = None,
) -> dict[str, Any]:
    """Process one Claude-Code/dsh hook stdin payload and return hook JSON output."""
    event = str(payload.get("hook_event_name") or "")
    session_id = str(payload.get("session_id") or "default")
    cwd = str(payload.get("cwd") or os.getcwd())
    remote = server_url if server_url is not None else os.environ.get("JEPA_SERVER_URL", "").strip()
    local_engine = engine or JEPAWorldModelEngine(
        config=WorldModelConfig.from_env(),
        persist_sessions=True,
    )

    if event == "SessionStart":
        data = _try_remote(remote, "/encode", {"session_id": session_id, "repo_root": cwd}) if remote else None
        if data is None:
            ws = local_engine.encode(session_id=session_id, repo_root=cwd)
            summary = ws.to_compact_summary()
        else:
            summary = str(data.get("summary") or "")
        return {
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": summary,
            }
        }

    if event == "PreToolUse":
        req_body = {
            "session_id": session_id,
            "repo_root": cwd,
            "action": {
                "action_id": str(payload.get("tool_use_id") or "act-1"),
                "tool_name": str(payload.get("tool_name") or "unknown"),
                "raw_arguments": payload.get("tool_input") or {},
            },
        }
        data = _try_remote(remote, "/predict", req_body) if remote else None
        if data is None:
            _, _, dec = local_engine.predict_and_gate(
                session_id=session_id,
                raw_action=req_body["action"],
                repo_root=cwd,
            )
            decision_dict = dec.to_dict()
        else:
            decision_dict = data.get("decision", {})

        gate = decision_dict.get("decision", "allow")
        reason = str(decision_dict.get("reason") or "")
        if gate in ("deny", "probe"):
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }
        if gate == "ask":
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "ask",
                    "permissionDecisionReason": reason,
                }
            }
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
            }
        }

    if event == "PostToolUse":
        action_id = str(payload.get("tool_use_id") or "act-1")
        outcome = _parse_outcome_from_hook(payload)
        req_body = {
            "session_id": session_id,
            "repo_root": cwd,
            "action_id": action_id,
            "outcome": outcome.to_dict(),
        }
        data = _try_remote(remote, "/calibrate", req_body) if remote else None
        if data is None:
            report, _, _ = local_engine.calibrate(
                session_id=session_id,
                action_id=action_id,
                outcome_raw=outcome,
                repo_root=cwd,
            )
            surprise = report.to_dict()
        else:
            surprise = data.get("surprise", {})

        rec = surprise.get("recommended_action", "continue")
        score = float(surprise.get("surprise_score", 0.0))
        lesson = surprise.get("lesson_learned") or "; ".join(surprise.get("discrepancies", []))
        if rec == "rollback":
            return {
                "decision": "block",
                "reason": f"[JEPA Surprise={score:.2f} | ROLLBACK RECOMMENDED] {lesson}",
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": f"JEPA calibration detected severe surprise ({score:.2f}). Revert or verify affected callers before proceeding.",
                },
            }
        if rec == "replan":
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": f"[JEPA Surprise={score:.2f} | REPLAN] {lesson}",
                }
            }
        return {}

    if event == "Stop":
        last = local_engine.get_last_surprise(session_id=session_id, repo_root=cwd)
        if last is not None and last.recommended_action == "rollback":
            return {
                "decision": "block",
                "reason": (
                    f"JEPA World Model recorded an unresolved rollback-level surprise "
                    f"(score={last.surprise_score:.2f}, type={last.surprise_type}). "
                    f"Please run verification tests or revert before stopping."
                ),
            }
        return {}

    return {}


def main() -> None:
    raw = sys.stdin.read()
    if not raw.strip():
        print("{}")
        return
    payload = json.loads(raw)
    result = handle_hook_payload(payload)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
