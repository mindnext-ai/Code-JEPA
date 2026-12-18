"""Tests for Claude Code / DeepSeek Harness stdin/stdout hook_cli bridge."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jepa_world_model.config import GateConfig, LLMConfig, WorldModelConfig
from jepa_world_model.engine import JEPAWorldModelEngine
from jepa_world_model.hook_cli import handle_hook_payload


class TestHookCLI(unittest.TestCase):
    def test_hook_lifecycle_session_start_pre_post_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "auth.py").write_text("def login(): return True\n", encoding="utf-8")
            (root / "caller.py").write_text("from auth import login\n", encoding="utf-8")

            cfg = WorldModelConfig(llm=LLMConfig(provider="heuristic"), gate=GateConfig())
            engine = JEPAWorldModelEngine(config=cfg, persist_sessions=True)

            # 1. SessionStart injects compact RepoWorldState
            start_out = handle_hook_payload(
                {"hook_event_name": "SessionStart", "session_id": "hk-1", "cwd": str(root)},
                engine=engine,
                server_url="",
            )
            self.assertEqual(start_out["hookSpecificOutput"]["hookEventName"], "SessionStart")
            self.assertIn("JEPA World State", start_out["hookSpecificOutput"]["additionalContext"])

            # 2. PreToolUse on uninspected auth.py -> denies via Probe Gate
            pre_probe = handle_hook_payload(
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": "hk-1",
                    "cwd": str(root),
                    "tool_name": "edit_file",
                    "tool_use_id": "call-1",
                    "tool_input": {"path": "auth.py"},
                },
                engine=engine,
                server_url="",
            )
            self.assertEqual(pre_probe["hookSpecificOutput"]["permissionDecision"], "deny")

            # 3. Read callers -> System 1 fast path allows
            for idx, fname in enumerate(("auth.py", "caller.py"), start=2):
                read_out = handle_hook_payload(
                    {
                        "hook_event_name": "PreToolUse",
                        "session_id": "hk-1",
                        "cwd": str(root),
                        "tool_name": "read_file",
                        "tool_use_id": f"call-{idx}",
                        "tool_input": {"path": fname},
                    },
                    engine=engine,
                    server_url="",
                )
                self.assertEqual(read_out["hookSpecificOutput"]["permissionDecision"], "allow")

            # 4. Now editing auth.py is allowed
            pre_allow = handle_hook_payload(
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": "hk-1",
                    "cwd": str(root),
                    "tool_name": "edit_file",
                    "tool_use_id": "call-4",
                    "tool_input": {"path": "auth.py"},
                },
                engine=engine,
                server_url="",
            )
            self.assertEqual(pre_allow["hookSpecificOutput"]["permissionDecision"], "allow")

            # 5. PostToolUse with error + traceback triggers Surprise replan/rollback
            post_out = handle_hook_payload(
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": "hk-1",
                    "cwd": str(root),
                    "tool_name": "edit_file",
                    "tool_use_id": "call-4",
                    "tool_response": "Error: Traceback module not found",
                },
                engine=engine,
                server_url="",
            )
            self.assertIn("additionalContext", post_out.get("hookSpecificOutput", {}))


if __name__ == "__main__":
    unittest.main()
