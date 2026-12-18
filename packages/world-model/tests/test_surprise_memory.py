"""Tests for SurpriseDetector and WorldModelMemory recall."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jepa_world_model.encoder import StateEncoder
from jepa_world_model.memory import WorldModelMemory
from jepa_world_model.models import AbstractAction, ActualOutcome
from jepa_world_model.predictor import HybridPredictor
from jepa_world_model.surprise import SurpriseDetector


class TestSurpriseAndMemory(unittest.TestCase):
    def test_surprise_distills_and_recalls_causal_lesson(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "auth.py").write_text("def verify(t: str) -> bool: return True\n", encoding="utf-8")
            ws = StateEncoder().encode(root, inspected_files=["auth.py"])
            memory = WorldModelMemory(root / ".jepa")
            predictor = HybridPredictor(memory=memory)
            detector = SurpriseDetector()

            action = AbstractAction(
                action_id="act-1",
                tool_name="edit_file",
                kind="write",
                summary="Edit verify token logic",
                target_files=["auth.py"],
                target_symbols=["verify"],
            )
            pred = predictor.predict(ws, action)
            outcome = ActualOutcome(
                tool_name="edit_file",
                is_error=True,
                exit_code=1,
                changed_files=["auth.py"],
                broken_files=["legacy_cron.py"],
                test_results={"test_auth.py": "fail"},
                output_summary="legacy_cron.py import failed",
            )
            report, mem_entry = detector.compare(ws, action, pred, outcome)
            self.assertEqual(report.surprise_type, "UNMODELED_DEPENDENCY")
            self.assertEqual(report.recommended_action, "rollback")
            self.assertIsNotNone(mem_entry)
            assert mem_entry is not None
            memory.record_lesson(mem_entry)

            # Second prediction on auth.py must recall the distilled lesson
            pred2 = predictor.predict(ws, action)
            self.assertTrue(len(pred2.recalled_memories) >= 1)
            self.assertGreater(pred2.safety_risk, pred.safety_risk)


if __name__ == "__main__":
    unittest.main()
