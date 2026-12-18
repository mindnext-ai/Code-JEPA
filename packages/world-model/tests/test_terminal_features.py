"""Unit tests for Stage 3 Terminal Project-State Feature Extractor & Zero-Leakage Guard."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from jepa_world_model.terminal_features import (
    TERMINAL_ACTION_DIM,
    TERMINAL_STATE_DIM,
    assert_zero_heldout_overlap,
    extract_transitions_from_jsonl,
)


class TestTerminalFeatures(unittest.TestCase):
    def test_extract_transitions_shapes_finite_and_horizon_labels(self) -> None:
        rows = [
            {
                "task_id": "demo-task",
                "category": "Software",
                "mode": "jepa_v8_l1",
                "step": 1,
                "tool_name": "read_files",
                "tool_args_summary": "{'paths': ['/app/main.py']}",
                "diff_snippet": "",
                "exit_code": 0,
                "output_snippet": "exit=0\nprint('ok')",
                "probe_score_before": None,
                "probe_score_after": None,
                "surprise": False,
                "elapsed_sec": 3.2,
                "cum_total_tokens": 5000,
                "cached_tokens": 0,
            },
            {
                "task_id": "demo-task",
                "category": "Software",
                "mode": "jepa_v8_l1",
                "step": 2,
                "tool_name": "patch_file",
                "tool_args_summary": "{'path': '/app/main.py', 'predicted_outcome': 'fix calc'}",
                "diff_snippet": "- return a - b\n+ return a + b\n",
                "exit_code": 0,
                "output_snippet": "exit=0\npatched /app/main.py",
                "probe_score_before": 10.0,
                "probe_score_after": 10.0,
                "surprise": False,
                "elapsed_sec": 9.1,
                "cum_total_tokens": 18000,
                "cached_tokens": 11000,
            },
            {
                "task_id": "demo-task",
                "category": "Software",
                "mode": "jepa_v8_l1",
                "step": 3,
                "tool_name": "run_spec_probe",
                "tool_args_summary": "{'predicted_outcome': 'pass 5/5'}",
                "diff_snippet": "",
                "exit_code": 1,
                "output_snippet": "exit=1\nAssertionError: mismatch\nPASS=3/5",
                "probe_score_before": 10.0,
                "probe_score_after": 3.0,
                "surprise": True,
                "elapsed_sec": 14.5,
                "cum_total_tokens": 30000,
                "cached_tokens": 22000,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "demo_ep.jsonl"
            fp.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            trs = extract_transitions_from_jsonl(fp, source_domain="tb41_real", horizon=2)

        self.assertEqual(len(trs), 3)
        for tr in trs:
            self.assertEqual(tr.s_t.shape, (TERMINAL_STATE_DIM,))
            self.assertEqual(tr.s_next.shape, (TERMINAL_STATE_DIM,))
            self.assertEqual(tr.a_t.shape, (TERMINAL_ACTION_DIM,))
            self.assertTrue(np.all(np.isfinite(tr.s_t)))
            self.assertTrue(np.all(np.isfinite(tr.a_t)))
            self.assertTrue(np.all(np.isfinite(tr.s_next)))

        # Step 1 & 2 succeed immediately, but both foresee step 3 regression within horizon=2
        self.assertEqual(trs[0].y_step_risk, 0)
        self.assertEqual(trs[0].y_future_regress, 1)
        self.assertEqual(trs[1].y_step_risk, 0)
        self.assertEqual(trs[1].y_future_regress, 1)
        self.assertEqual(trs[2].y_step_risk, 1)
        self.assertAlmostEqual(trs[2].probe_delta, -7.0, places=5)
        # Group B assertion error flag should fire on step 3
        self.assertEqual(trs[2].s_next[14], 1.0)
        # Group A pass ratio 3/5 = 0.6
        self.assertAlmostEqual(float(trs[2].s_next[6]), 0.6, places=4)
        # Strictly causal action_text MUST NEVER leak post-execution output/exit_code
        self.assertNotIn("AssertionError", trs[2].action_text)
        self.assertNotIn("PASS=3/5", trs[2].action_text)
        self.assertIn("[TOOL:run_spec_probe]", trs[2].action_text)

    def test_zero_heldout_overlap_guard_blocks_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mf = Path(td) / "heldout.json"
            mf.write_text(json.dumps({"tasks": [{"task_id": "secret-heldout-1"}]}), encoding="utf-8")
            assert_zero_heldout_overlap({"fast-task-1", "fast-task-2"}, mf)
            with self.assertRaises(RuntimeError):
                assert_zero_heldout_overlap({"fast-task-1", "secret-heldout-1"}, mf)


if __name__ == "__main__":
    unittest.main()
