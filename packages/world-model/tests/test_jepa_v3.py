"""Offline unit tests for Code-JEPA V3 (Features, Counterfactual Probes, Shadow CF Energy, Tree Search)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

from jepa_world_model import (
    ACTION_FEATURE_DIM,
    STATE_FEATURE_DIM,
    CodingAgentRunner,
    CounterfactualProbeSynthesizer,
    ShadowCandidate,
    ShadowForkEvaluator,
    StateEncoder,
    WorldModelConfig,
    extract_action_features,
    extract_state_features,
)
from jepa_world_model.counterfactual import CF_PROBE_DIR
from jepa_world_model.llm.base import LLMProvider


def _make_mirage_repo(root: Path) -> None:
    """Tiny repo where a naive patch passes public tests (Public Mirage) but fails edge-case invariants."""
    (root / "core").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "core" / "__init__.py").write_text("", encoding="utf-8")
    (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (root / "core" / "calc.py").write_text(
        "def safe_div(a: float, b: float) -> float | None:\n"
        "    # Initially broken even for simple case\n"
        "    return a - b\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_calc.py").write_text(
        "import unittest\n"
        "from core.calc import safe_div\n\n"
        "class TestCalc(unittest.TestCase):\n"
        "    def test_basic_div(self) -> None:\n"
        "        self.assertEqual(safe_div(10, 2), 5.0)\n",
        encoding="utf-8",
    )


class _ScriptedV3Provider(LLMProvider):
    """Deterministic mock LLM covering MacroPlanner, CounterfactualSynthesizer, and multi-round forks."""

    name = "scripted-v3"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def is_configured(self) -> bool:
        return True

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        if "H-JEPA Macro Planner" in system_prompt:
            self.calls.append("planner")
            return {
                "target_files": ["core/calc.py"],
                "root_causes": ["safe_div subtracts instead of dividing and ignores b == 0"],
                "contract_checklist": [
                    "Return a / b for non-zero b",
                    "Return None cleanly when b == 0 without raising ZeroDivisionError",
                ],
                "milestones": [
                    {"milestone_id": "m1", "description": "Fix safe_div", "files": ["core/calc.py"], "invariants": []}
                ],
            }
        if "Counterfactual World Probe" in system_prompt:
            self.calls.append("cf_synth")
            return {
                "test_code": (
                    "import unittest\n"
                    "from core.calc import safe_div\n\n"
                    "class TestCFProbes(unittest.TestCase):\n"
                    "    def test_cf_zero_divisor_returns_none(self) -> None:\n"
                    "        self.assertIsNone(safe_div(10, 0))\n\n"
                    "    def test_cf_negative_division(self) -> None:\n"
                    "        self.assertEqual(safe_div(-9, 3), -3.0)\n"
                )
            }

        payload = json.loads(user_prompt)
        round_idx = int(payload.get("round", 1))
        is_angle_a = "Angle A" in system_prompt
        self.calls.append(f"r{round_idx}-{'a' if is_angle_a else 'b'}")

        if round_idx == 1:
            if is_angle_a:
                # Public Mirage: passes test_basic_div, fails test_cf_zero_divisor_returns_none!
                return {
                    "summary": "Naive division fix (Public Mirage)",
                    "edits": {
                        "core/calc.py": (
                            "def safe_div(a: float, b: float) -> float | None:\n"
                            "    return a / b\n"
                        )
                    },
                }
            # Broken syntax candidate -> creates informative (pos, neg) paired fork!
            return {
                "summary": "Broken syntax candidate",
                "edits": {
                    "core/calc.py": "def safe_div(a, b):\n    return (\n"
                },
            }

        # Round 2: sees counterfactual feedback about test_cf_zero_divisor_returns_none
        if is_angle_a:
            # Regressing candidate (returns wrong value) -> verifies ranking & paired forks
            return {
                "summary": "Regressing candidate",
                "edits": {
                    "core/calc.py": (
                        "def safe_div(a: float, b: float) -> float | None:\n"
                        "    return 0.0\n"
                    )
                },
            }
        # Solid candidate passing BOTH public & counterfactual probes!
        return {
            "summary": "Full guarded safe_div fix",
            "edits": {
                "core/calc.py": (
                    "def safe_div(a: float, b: float) -> float | None:\n"
                    "    if b == 0:\n"
                    "        return None\n"
                    "    return a / b\n"
                )
            },
        }


class TestJepaV3(unittest.TestCase):
    def test_state_and_action_feature_vectors_fixed_dim_and_finite(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_mirage_repo(root)
            ws = StateEncoder().encode(root, goal="fix safe_div")
            s_vec = extract_state_features(
                root, ws, pub_results={"test_basic_div": "fail"}, cf_results={"test_cf_1": "fail"}, focus_files=["core/calc.py"]
            )
            self.assertEqual(len(s_vec), STATE_FEATURE_DIM)
            self.assertTrue(all(math.isfinite(x) for x in s_vec))

            a_vec_good = extract_action_features(
                root,
                ws,
                {"core/calc.py": "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n"},
            )
            a_vec_bad = extract_action_features(root, ws, {"core/calc.py": "def safe_div(:\n"})
            self.assertEqual(len(a_vec_good), ACTION_FEATURE_DIM)
            self.assertEqual(len(a_vec_bad), ACTION_FEATURE_DIM)
            self.assertEqual(a_vec_good[6], 1.0)  # syntax_ok
            self.assertEqual(a_vec_bad[6], 0.0)   # syntax invalid
            self.assertGreater(a_vec_good[9], 0.0)  # added if branch delta > 0

    def test_shadow_evaluator_kills_public_mirage_with_counterfactual_probes(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_mirage_repo(root)
            cf_files = {
                f"{CF_PROBE_DIR}/__init__.py": "",
                f"{CF_PROBE_DIR}/test_cf_probes.py": (
                    "import unittest\n"
                    "from core.calc import safe_div\n\n"
                    "class TestCF(unittest.TestCase):\n"
                    "    def test_zero(self) -> None:\n"
                    "        self.assertIsNone(safe_div(10, 0))\n"
                ),
            }
            c_naive = ShadowCandidate(
                candidate_id="naive",
                summary="passes public only",
                file_edits={"core/calc.py": "def safe_div(a, b):\n    return a / b\n"},
            )
            c_solid = ShadowCandidate(
                candidate_id="solid",
                summary="passes public and cf",
                file_edits={"core/calc.py": "def safe_div(a, b):\n    return None if b == 0 else a / b\n"},
            )
            ev = ShadowForkEvaluator()
            res = ev.evaluate_candidates(
                repo_root=root,
                candidates=[c_naive, c_solid],
                baseline_tests={"test_basic_div": "fail"},
                auto_apply=True,
                counterfactual_files=cf_files,
                baseline_cf_tests={"test_zero": "fail"},
            )
            self.assertEqual(res.winner_id, "solid")
            self.assertTrue(res.applied)
            by_id = {o.candidate_id: o for o in res.outcomes}
            self.assertTrue(by_id["naive"].all_passed)
            self.assertFalse(by_id["naive"].cf_all_passed)
            self.assertTrue(by_id["solid"].all_passed)
            self.assertTrue(by_id["solid"].cf_all_passed)
            self.assertLess(by_id["solid"].energy, by_id["naive"].energy)
            # Counterfactual probe directory must NEVER pollute real repo_root!
            self.assertFalse((root / CF_PROBE_DIR).exists())

    def test_counterfactual_synthesizer_prunes_invalid_api_probe_methods(self) -> None:
        class _HallucinatingProbeLLM(LLMProvider):
            name = "hallucinating-probe"

            def is_configured(self) -> bool:
                return True

            def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
                return {
                    "test_code": (
                        "import unittest\n"
                        "from core.calc import safe_div\n\n"
                        "class TestMixedProbes(unittest.TestCase):\n"
                        "    def test_valid_zero_check(self) -> None:\n"
                        "        self.assertIsNone(safe_div(5, 0))\n\n"
                        "    def test_hallucinated_name(self) -> None:\n"
                        "        self.assertEqual(nonexistent_fn(1, 2), 3)\n\n"
                        "    def test_hallucinated_kwarg(self) -> None:\n"
                        "        self.assertEqual(safe_div(5, 2, rounding='up'), 3)\n"
                    )
                }

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_mirage_repo(root)
            synth = CounterfactualProbeSynthesizer(_HallucinatingProbeLLM())
            suite = synth.synthesize(
                repo_root=root,
                goal="Fix safe_div",
                invariants=[],
                focused_brief="",
                full_target_files={"core/calc.py": (root / "core" / "calc.py").read_text(encoding="utf-8")},
                public_test_files={"tests/test_calc.py": (root / "tests" / "test_calc.py").read_text(encoding="utf-8")},
            )
            self.assertTrue(suite.is_valid)
            self.assertEqual(suite.method_names, ["test_valid_zero_check"])
            self.assertEqual(sorted(suite.pruned_methods), ["test_hallucinated_kwarg", "test_hallucinated_name"])
            self.assertFalse((root / CF_PROBE_DIR).exists())

    def test_jepa_v3_tree_search_mirage_refinement_and_paired_forks(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "repo"
            state_dir = Path(tmp) / "state"
            _make_mirage_repo(root)

            provider = _ScriptedV3Provider()
            runner = CodingAgentRunner(
                coder_provider=provider,
                world_model_config=WorldModelConfig(use_llm_predictor=False),
                state_dir=state_dir,
                v3_max_rounds=3,
                v3_fork_width=2,
            )
            metrics = runner.run(
                repo_root=root,
                task_name="mirage-calc",
                goal="Fix safe_div in core/calc.py",
                mode="jepa_v3",
                invariants=["safe_div must return None on zero divisor"],
                session_id="test-v3-mirage",
            )
            self.assertEqual(metrics.mode, "jepa_v3")
            self.assertTrue(metrics.passed)
            self.assertEqual(metrics.fork_calls, 2)  # Round 1 caught Mirage -> Round 2 converged!
            self.assertIn("cf=2/2", metrics.final_summary)
            self.assertFalse((root / CF_PROBE_DIR).exists())

            # Verify final code actually fixes the hidden zero-division bug
            final_code = (root / "core" / "calc.py").read_text(encoding="utf-8")
            self.assertIn("if b == 0:", final_code)

            # Verify paired_forks.jsonl recorded real numerical (pos, neg) training pairs for R3/V4!
            pf_path = state_dir / "paired_forks.jsonl"
            self.assertTrue(pf_path.is_file())
            lines = [json.loads(ln) for ln in pf_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), 2)
            self.assertEqual(len(lines[0]["state_features"]), STATE_FEATURE_DIM)
            self.assertEqual(len(lines[0]["action_pos_features"]), ACTION_FEATURE_DIM)
            self.assertEqual(len(lines[0]["action_neg_features"]), ACTION_FEATURE_DIM)
            self.assertLess(lines[0]["energy_pos"], lines[0]["energy_neg"])


if __name__ == "__main__":
    unittest.main()
