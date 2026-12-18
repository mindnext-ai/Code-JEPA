"""Tests for local HTTP World Model Server."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any

from jepa_world_model.config import GateConfig, LLMConfig, WorldModelConfig
from jepa_world_model.engine import JEPAWorldModelEngine
from jepa_world_model.server import create_http_server


def _get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TestHTTPServer(unittest.TestCase):
    def test_full_http_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mod.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
            (root / "app.py").write_text("from mod import foo\n", encoding="utf-8")

            engine = JEPAWorldModelEngine(
                config=WorldModelConfig(llm=LLMConfig(provider="heuristic"), gate=GateConfig())
            )
            server, _ = create_http_server(host="127.0.0.1", port=0, engine=engine)
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                health = _get_json(f"{base}/health")
                self.assertEqual(health["status"], "ok")
                models_resp = _get_json(f"{base}/models")
                self.assertEqual(models_resp["provider"], "heuristic")
                self.assertEqual(models_resp["models"], [])

                enc = _post_json(
                    f"{base}/encode",
                    {"session_id": "s1", "repo_root": str(root), "goal": "Update foo"},
                )
                self.assertIn("mod.py", enc["world_state"]["repo_map"])

                _post_json(
                    f"{base}/inspect",
                    {"session_id": "s1", "repo_root": str(root), "files": ["mod.py", "app.py"]},
                )

                fork = _post_json(
                    f"{base}/plan-fork",
                    {
                        "session_id": "s1",
                        "repo_root": str(root),
                        "actions": [
                            {"action_id": "b", "tool_name": "edit_file", "kind": "write", "summary": "breaking signature change", "target_files": ["mod.py"]},
                            {"action_id": "c", "tool_name": "edit_file", "kind": "write", "summary": "optional default arg compatible", "target_files": ["mod.py"]},
                        ],
                    },
                )
                self.assertEqual(fork["selected_action"]["action_id"], "c")

                cal = _post_json(
                    f"{base}/calibrate",
                    {
                        "session_id": "s1",
                        "repo_root": str(root),
                        "action_id": "c",
                        "outcome": {
                            "tool_name": "edit_file",
                            "is_error": True,
                            "exit_code": 1,
                            "changed_files": ["mod.py"],
                            "broken_files": ["hidden.py"],
                            "test_results": {"test_mod.py": "fail"},
                            "output_summary": "hidden.py failed",
                        },
                    },
                )
                self.assertEqual(cal["surprise"]["recommended_action"], "rollback")

                mem = _get_json(f"{base}/memory?repo_root={root}")
                self.assertEqual(len(mem["memories"]), 1)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
