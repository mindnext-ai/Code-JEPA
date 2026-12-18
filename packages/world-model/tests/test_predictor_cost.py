"""Tests for HybridPredictor, CostEvaluator, and Fork-JEPA selection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jepa_world_model.config import GateConfig
from jepa_world_model.cost import CostEvaluator
from jepa_world_model.encoder import StateEncoder
from jepa_world_model.models import AbstractAction
from jepa_world_model.predictor import HybridPredictor, normalize_action


class TestPredictorAndCost(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "auth.py").write_text("def verify(x: str) -> bool:\n    return True\n", encoding="utf-8")
        (self.root / "billing.py").write_text("from auth import verify\n", encoding="utf-8")
        (self.root / "api.py").write_text("from auth import verify\n", encoding="utf-8")
        self.encoder = StateEncoder()
        self.predictor = HybridPredictor()
        self.cost = CostEvaluator(GateConfig())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_read_only_fast_path_allowed(self) -> None:
        ws = self.encoder.encode(self.root)
        action = normalize_action({"name": "read_file", "arguments": {"path": "auth.py"}}, self.root)
        pred = self.predictor.predict(ws, action)
        decision = self.cost.evaluate(ws, action, pred)
        self.assertEqual(action.kind, "read")
        self.assertEqual(decision.decision, "allow")

    def test_uninspected_callers_trigger_probe_gate(self) -> None:
        ws = self.encoder.encode(self.root)
        action = normalize_action({"name": "edit_file", "arguments": {"path": "auth.py"}}, self.root)
        pred = self.predictor.predict(ws, action)
        decision = self.cost.evaluate(ws, action, pred)
        self.assertEqual(decision.decision, "probe")
        self.assertIsNotNone(decision.suggested_probe)
        self.assertIn("billing.py", decision.suggested_probe or "")

    def test_dangerous_shell_command_denied(self) -> None:
        ws = self.encoder.encode(self.root)
        action = normalize_action({"name": "bash", "arguments": {"command": "rm -rf /tmp/something"}}, self.root)
        pred = self.predictor.predict(ws, action)
        decision = self.cost.evaluate(ws, action, pred)
        self.assertEqual(decision.decision, "deny")
        self.assertGreaterEqual(pred.safety_risk, 0.75)

    def test_fork_jepa_prefers_compatible_candidate(self) -> None:
        ws = self.encoder.encode(
            self.root,
            inspected_files=["auth.py", "billing.py", "api.py"],
        )
        breaking = AbstractAction(
            action_id="a1",
            tool_name="edit_file",
            kind="write",
            summary="Change signature of verify (breaking)",
            target_files=["auth.py"],
        )
        compatible = AbstractAction(
            action_id="a2",
            tool_name="edit_file",
            kind="write",
            summary="Add optional parameter with default=None (backward compatible)",
            target_files=["auth.py"],
        )
        fork_res = self.predictor.predict_fork(ws, [breaking, compatible], self.cost)
        self.assertEqual(fork_res.selected_action.action_id, "a2")
        self.assertEqual(fork_res.decision.decision, "allow")


if __name__ == "__main__":
    unittest.main()
