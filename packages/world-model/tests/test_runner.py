"""Offline unit tests for <think> stripping, HybridPredictor short-circuiting, and CodingAgentRunner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from jepa_world_model.config import GateConfig, LLMConfig, WorldModelConfig
from jepa_world_model.cost import CostEvaluator
from jepa_world_model.encoder import StateEncoder
from jepa_world_model.llm.base import LLMProvider, extract_json_object
from jepa_world_model.models import AbstractAction
from jepa_world_model.predictor import HybridPredictor
from jepa_world_model.runner import CodingAgentRunner


class CountingMockLLM(LLMProvider):
    name = "mock-llm"

    def __init__(self, response: dict[str, Any] | None = None) -> None:
        self.calls = 0
        self.response = response or {
            "safety_risk": 0.1,
            "blast_radius_score": 0.2,
            "goal_distance": 0.1,
            "uncertainty": 0.1,
            "invariant_risks": [],
            "expected_test_delta": {},
            "rationale": "mock semantic ok",
        }

    def is_configured(self) -> bool:
        return True

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        self.calls += 1
        return dict(self.response)


class ScriptedCoderLLM(LLMProvider):
    name = "scripted-coder"

    def __init__(self, script: list[dict[str, Any] | None]) -> None:
        self._script = list(script)
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        if self.calls >= len(self._script):
            return {"tool": "finish", "args": {"summary": "script exhausted"}}
        item = self._script[self.calls]
        self.calls += 1
        return item


class TestRunnerAndLatency(unittest.TestCase):
    def test_extract_json_strips_think_blocks(self) -> None:
        raw = "<think>\nLet me reason about braces {ignored: true}\n</think>\n```json\n{\"tool\": \"finish\", \"args\": {\"summary\": \"done\"}}\n```"
        parsed = extract_json_object(raw)
        self.assertEqual(parsed, {"tool": "finish", "args": {"summary": "done"}})

    def test_predictor_short_circuits_obvious_static_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "leaf.py").write_text("def x(): return 1\n", encoding="utf-8")
            (root / "core.py").write_text("def c(): return 2\n", encoding="utf-8")
            (root / "caller.py").write_text("from core import c\n", encoding="utf-8")
            (root / "hub.py").write_text("def h(): return 3\n", encoding="utf-8")
            (root / "c1.py").write_text("from hub import h\n", encoding="utf-8")
            (root / "c2.py").write_text("from hub import h\n", encoding="utf-8")
            (root / "c3.py").write_text("from hub import h\n", encoding="utf-8")

            ws = StateEncoder().encode(root, inspected_files=["leaf.py"])
            mock_llm = CountingMockLLM()
            predictor = HybridPredictor(llm_provider=mock_llm, skip_llm_on_clear_static=True, llm_fan_in_threshold=3)

            # 1. Hard-deny shell command -> short-circuits
            pred_deny = predictor.predict(
                ws,
                AbstractAction(action_id="d1", tool_name="bash", kind="shell", summary="rm", command="rm -rf /tmp/x"),
            )
            self.assertEqual(pred_deny.provider_used, "static-short-circuit")
            self.assertEqual(mock_llm.calls, 0)

            # 2. Uninspected caller probe -> short-circuits
            pred_probe = predictor.predict(
                ws,
                AbstractAction(action_id="p1", tool_name="write_file", kind="write", summary="edit core", target_files=["core.py"]),
            )
            self.assertEqual(pred_probe.provider_used, "static-short-circuit")
            self.assertEqual(mock_llm.calls, 0)

            # 3. Inspected isolated leaf edit -> short-circuits
            pred_leaf = predictor.predict(
                ws,
                AbstractAction(action_id="l1", tool_name="write_file", kind="write", summary="edit leaf", target_files=["leaf.py"]),
            )
            self.assertEqual(pred_leaf.provider_used, "static-short-circuit")
            self.assertEqual(mock_llm.calls, 0)

            # 4. Inspected low-fan-in file (1 caller, clean static) -> short-circuits
            ws_low = StateEncoder().encode(root, inspected_files=["core.py", "caller.py"])
            pred_low = predictor.predict(
                ws_low,
                AbstractAction(action_id="s-low", tool_name="write_file", kind="write", summary="edit core", target_files=["core.py"]),
            )
            self.assertEqual(pred_low.provider_used, "static-short-circuit")
            self.assertEqual(mock_llm.calls, 0)

            # 5. Inspected high-fan-in hub (>= 3 callers) -> invokes semantic LLM
            ws_hub = StateEncoder().encode(root, inspected_files=["hub.py", "c1.py", "c2.py", "c3.py"])
            pred_semantic = predictor.predict(
                ws_hub,
                AbstractAction(action_id="s1", tool_name="write_file", kind="write", summary="edit hub", target_files=["hub.py"]),
            )
            self.assertEqual(pred_semantic.provider_used, "mock-llm")
            self.assertEqual(mock_llm.calls, 1)

            # 6. Parallel fork_plan works cleanly
            fork_res = predictor.predict_fork(
                ws_hub,
                [
                    AbstractAction(action_id="f1", tool_name="write_file", kind="write", summary="breaking signature", target_files=["hub.py"]),
                    AbstractAction(action_id="f2", tool_name="write_file", kind="write", summary="optional default compatible", target_files=["hub.py"]),
                ],
                CostEvaluator(GateConfig()),
            )
            self.assertEqual(fork_res.selected_action.action_id, "f2")

    def test_jepa_runner_gate_fork_rollback_and_path_jail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "auth.py").write_text("def verify(token: str) -> bool:\n    return token.startswith('ok_')\n", encoding="utf-8")
            (root / "caller.py").write_text("from auth import verify\ndef check(t: str) -> bool:\n    return verify(t)\n", encoding="utf-8")
            (root / "test_auth.py").write_text(
                "import unittest\n"
                "from auth import verify\n"
                "from caller import check\n"
                "class T(unittest.TestCase):\n"
                "    def test_caller(self):\n"
                "        self.assertTrue(check('ok_1'))\n"
                "    def test_scope(self):\n"
                "        self.assertTrue(verify('ok_admin', scope='admin'))\n",
                encoding="utf-8",
            )

            script = [
                # 1. Path traversal attempt -> blocked by path jail
                {"tool": "write_file", "args": {"path": "../escape.py", "content": "x=1"}},
                # 2. Blind edit before reading caller.py -> blocked by JEPA Probe Gate
                {"tool": "write_file", "args": {"path": "auth.py", "content": "def verify(token, scope): return True\n", "summary": "blind edit"}},
                # 3. Read auth.py and caller.py (System 1 fast path)
                {"tool": "read_file", "args": {"path": "auth.py"}},
                {"tool": "read_file", "args": {"path": "caller.py"}},
                {"tool": "read_file", "args": {"path": "test_auth.py"}},
                # 4. Fork-JEPA plan comparison
                {
                    "tool": "fork_plan",
                    "args": {
                        "candidates": [
                            {"action_id": "brk", "target_files": ["auth.py"], "summary": "breaking required arg"},
                            {"action_id": "cmp", "target_files": ["auth.py"], "summary": "optional default compatible"},
                        ]
                    },
                },
                # 5. Bad edit breaking existing test_caller -> auto-rolled back!
                {
                    "tool": "write_file",
                    "args": {
                        "path": "auth.py",
                        "content": "def verify(token: str, scope: str) -> bool:\n    return True\n",
                        "summary": "required scope arg",
                    },
                },
                # 6. Good backward-compatible edit -> passes all tests!
                {
                    "tool": "write_file",
                    "args": {
                        "path": "auth.py",
                        "content": "def verify(token: str, scope: str | None = None) -> bool:\n    if scope and scope not in token:\n        return False\n    return token.startswith('ok_')\n",
                        "summary": "optional default compatible scope check",
                    },
                },
                {"tool": "finish", "args": {"summary": "Fixed compatibly"}},
            ]

            cfg = WorldModelConfig(llm=LLMConfig(provider="heuristic"), gate=GateConfig())
            runner = CodingAgentRunner(
                coder_provider=ScriptedCoderLLM(script),
                world_model_config=cfg,
                max_steps=12,
                state_dir=root / ".jepa",
                enable_focused_brief=False,
            )
            metrics = runner.run(
                repo_root=root,
                task_name="offline-test",
                goal="Add optional scope to verify",
                mode="jepa",
            )
            self.assertTrue(metrics.passed)
            self.assertEqual(metrics.gate_interceptions, 1)
            self.assertEqual(metrics.fork_calls, 1)
            self.assertEqual(metrics.auto_rollbacks, 1)
            self.assertGreaterEqual(metrics.trajectories_logged, 2)
            self.assertFalse((root.parent / "escape.py").exists())

    def test_runner_retries_malformed_turn_and_accepts_aliased_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def val() -> int:\n    return 1\n", encoding="utf-8")
            (root / "test_app.py").write_text(
                "import unittest\nfrom app import val\n"
                "class T(unittest.TestCase):\n"
                "    def test_val(self): self.assertEqual(val(), 2)\n",
                encoding="utf-8",
            )

            script: list[dict[str, Any] | None] = [
                None,  # transient / parse failure on step 1 -> should retry, not abort
                {"action": "read_file", "arguments": {"path": "app.py"}},  # aliased keys
                {"tool_name": "write_file", "path": "app.py", "content": "def val() -> int:\n    return 2\n"},
                {"tool": "finish", "args": {"summary": "done after retry"}},
            ]
            cfg = WorldModelConfig(llm=LLMConfig(provider="heuristic"), gate=GateConfig())
            runner = CodingAgentRunner(
                coder_provider=ScriptedCoderLLM(script),
                world_model_config=cfg,
                max_steps=6,
            )
            metrics = runner.run(
                repo_root=root,
                task_name="retry-alias-test",
                goal="Make val() return 2",
                mode="react",
            )
            self.assertTrue(metrics.passed)
            self.assertIsNone(metrics.error)
            self.assertEqual(metrics.mutations, 1)

    def test_jepa_mandatory_fork_gate_and_batch_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "core.py").write_text("def greet(name: str) -> str:\n    return f'hi {name}'\n", encoding="utf-8")
            (root / "c1.py").write_text("from core import greet\ndef a(): return greet('a')\n", encoding="utf-8")
            (root / "c2.py").write_text("from core import greet\ndef b(): return greet('b')\n", encoding="utf-8")
            (root / "c3.py").write_text("from core import greet\ndef c(): return greet('c')\n", encoding="utf-8")
            (root / "test_core.py").write_text(
                "import unittest\nfrom core import greet\nfrom c1 import a\nfrom c2 import b\nfrom c3 import c\n"
                "class T(unittest.TestCase):\n"
                "    def test_callers(self):\n"
                "        self.assertEqual(a(), 'hi a')\n"
                "        self.assertEqual(b(), 'hi b')\n"
                "        self.assertEqual(c(), 'hi c')\n"
                "    def test_excited(self):\n"
                "        self.assertEqual(greet('x', excited=True), 'hi x!')\n",
                encoding="utf-8",
            )

            script: list[dict[str, Any] | None] = [
                # 1. Batch read core + 3 callers in one step
                {"tool": "read_files", "args": {"paths": ["core.py", "c1.py", "c2.py", "c3.py"]}},
                # 2. Direct write to >=3-caller core.py without fork_plan -> blocked by Fork Gate!
                {"tool": "write_file", "args": {"path": "core.py", "content": "def greet(name: str, excited: bool = False) -> str:\n    return f'hi {name}!' if excited else f'hi {name}'\n", "summary": "optional excited arg"}},
                # 3. Call fork_plan as required
                {"tool": "fork_plan", "args": {"candidates": [
                    {"action_id": "brk", "target_files": ["core.py"], "summary": "breaking required excited arg"},
                    {"action_id": "cmp", "target_files": ["core.py"], "summary": "optional excited=False default compatible"},
                ]}},
                # 4. Write now succeeds
                {"tool": "write_file", "args": {"path": "core.py", "content": "def greet(name: str, excited: bool = False) -> str:\n    return f'hi {name}!' if excited else f'hi {name}'\n", "summary": "optional excited=False default compatible"}},
                {"tool": "finish", "args": {"summary": "done"}},
            ]

            cfg = WorldModelConfig(llm=LLMConfig(provider="heuristic"), gate=GateConfig())
            runner = CodingAgentRunner(
                coder_provider=ScriptedCoderLLM(script),
                world_model_config=cfg,
                max_steps=8,
                fork_fan_in_threshold=3,
            )
            metrics = runner.run(
                repo_root=root,
                task_name="fork-gate-test",
                goal="Add optional excited param to greet",
                mode="jepa",
            )
            self.assertTrue(metrics.passed)
            self.assertEqual(metrics.gate_interceptions, 1)
            self.assertEqual(metrics.fork_calls, 1)
            self.assertEqual(metrics.mutations, 1)


if __name__ == "__main__":
    unittest.main()
