"""Unit tests for V2.7 M0/M1: Preregistration integrity & Unified Multimodal Observer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


class TestV27M1Observer(unittest.TestCase):
    def test_preregistration_and_sealed_manifest_exist(self) -> None:
        pre = REPO_ROOT / "docs" / "v27" / "preregistration.yaml"
        man = REPO_ROOT / "docs" / "v27" / "sealed_manifest.json"
        self.assertTrue(pre.is_file())
        self.assertTrue(man.is_file())
        pre_txt = pre.read_text(encoding="utf-8")
        self.assertIn("v2.6b-baseline", pre_txt)
        self.assertIn("falsification_criteria", pre_txt)
        md = json.loads(man.read_text(encoding="utf-8"))
        self.assertEqual(md["sprint_v27_1_local_counterfactual_suites"]["total_pairs"], 120)
        self.assertTrue(md["sprint_v27_1_local_counterfactual_suites"]["zero_overlap_verified"])

    def test_ast_summary_dom_vector_and_jsonl_schema(self) -> None:
        from jepa_world_model.v27_observer import (
            ExecutionEvidence,
            StateSnapshot,
            TrajectoryMeta,
            TransitionRecord,
            append_transition_jsonl,
            build_action_record,
            compute_dir_code_hash,
            compute_unified_diff,
            extract_dom_vector,
            extract_python_ast_summary,
        )

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f = d / "svc.py"
            f.write_text(
                "def handler(x):\n    try:\n        assert x > 0\n        return x\n    except Exception:\n        pass\n",
                encoding="utf-8",
            )
            h1 = compute_dir_code_hash(d)
            ast_s = extract_python_ast_summary(d)
            self.assertEqual(ast_s["py_files"], 1)
            self.assertEqual(ast_s["funcs"], 1)
            self.assertEqual(ast_s["asserts"], 1)
            self.assertEqual(ast_s["silent_except_pass"], 1)

            old_s = f.read_text(encoding="utf-8")
            new_s = old_s.replace("pass", "raise")
            f.write_text(new_s, encoding="utf-8")
            h2 = compute_dir_code_hash(d)
            self.assertNotEqual(h1, h2)

            diff = compute_unified_diff(old_s, new_s, "svc.py")
            act = build_action_record(kind="code_edit", diff=diff, target_files=["svc.py"])
            self.assertEqual(len(act.topo_24), 24)

            dom_vec = extract_dom_vector(
                {"node_count": 20, "visible_boxes": 12, "hidden_count": 2, "button_count": 2, "overflow_clipped": True},
                {"dom_text_changed": True, "probe_state_changed": False},
                ["err1"],
                [],
            )
            self.assertEqual(dom_vec.shape, (16,))
            self.assertEqual(float(dom_vec[11]), 1.0)  # overflow_clipped
            self.assertEqual(float(dom_vec[12]), 1.0)  # dom_text_changed
            self.assertEqual(float(dom_vec[13]), 0.0)  # probe_state_changed
            self.assertGreater(float(dom_vec[14]), 0.0)  # console_errors

            out_j = d / "traj.jsonl"
            rec = TransitionRecord(
                traj_id="t0", step_idx=0,
                S_t=StateSnapshot(code_hash=h1, code_summary=ast_s),
                A_t=act,
                S_t1=StateSnapshot(code_hash=h2),
                E_t=ExecutionEvidence(exit_code=0, tests_passed=1),
                M_t=TrajectoryMeta(project_id="p0", domain="backend", seed=42),
            )
            append_transition_jsonl(out_j, rec)
            parsed = json.loads(out_j.read_text(encoding="utf-8").strip())
            self.assertEqual(set(parsed.keys()), {"traj_id", "step_idx", "S_t", "A_t", "S_t1", "E_t", "M_t"})


if __name__ == "__main__":
    unittest.main()
