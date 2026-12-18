"""Offline unit tests for Code-JEPA V8'' Layer 1 Semantic Contract & Persistent Project State."""

from __future__ import annotations

import unittest

from jepa_world_model.semantic_contract import (
    EVIDENCE_HIERARCHY,
    PersistentProjectState,
    build_v8_l1_system_prompt,
    detect_grounded_metamorphic_hooks,
    extract_spec_clauses,
)


class TestSemanticContractLayer1(unittest.TestCase):
    SAMPLE_SPEC = (
        "# Flight Dispatch\n"
        "- The script MUST write `/app/dispatch_report.json` with keys `total_time_min` and `fuel_kg`.\n"
        "- Turnaround time must always be included in `total_time_min` and takeoff weight must never exceed max_tow.\n"
        "- Output CSV columns: `flight_id`, `status`, `fuel_kg`.\n"
        "- For example, a two-leg flight might have 30 min turnaround.\n"
        "- Results must be deterministic regardless of input row order.\n"
    )

    def test_extract_spec_clauses_tiers_and_metamorphic_grounding(self) -> None:
        clauses = extract_spec_clauses(self.SAMPLE_SPEC)
        self.assertGreaterEqual(len(clauses), 4)
        tiers = {c.tier for c in clauses}
        self.assertIn("MUST", tiers)
        self.assertIn("SCHEMA", tiers)
        self.assertIn("EXAMPLE", tiers)
        self.assertEqual(clauses[0].tier, "MUST")

        hooks = detect_grounded_metamorphic_hooks(clauses)
        prop_names = {h["property"] for h in hooks}
        self.assertIn("order_invariance", prop_names)
        self.assertIn("idempotency_or_determinism", prop_names)
        self.assertIn("conservation_or_bounds", prop_names)
        # Unmentioned metamorphic property must NOT be fabricated
        self.assertNotIn("path_or_cwd_independence", prop_names)

    def test_persistent_project_state_updates_and_readiness_audit(self) -> None:
        state = PersistentProjectState.from_instruction("cargo-demo", self.SAMPLE_SPEC)
        init_rd = state.audit_completion_readiness()
        self.assertFalse(init_rd["ready"])
        self.assertGreater(init_rd["mandatory_total"], 0)

        # Add a pending mandatory dataflow -> still not ready
        state.apply_update(
            {
                "dataflows_update": [
                    {
                        "field_name": "turnaround_min",
                        "source": "schedule.json",
                        "transform_locus": "/app/dispatch.py:compute_leg",
                        "observable_output": "total_time_min",
                        "status": "pending",
                    }
                ],
                "file_index_update": {"/app/dispatch.py": "Main planner"},
                "invariants_add": ["TOW <= max_tow for every leg"],
            }
        )
        self.assertIn("turnaround_min", state.audit_completion_readiness()["pending_dataflows"])

        # Mark all mandatory clauses verified & dataflow verified -> ready becomes True
        mandatory_ids = [c.clause_id for c in state.clauses if c.tier in ("MUST", "SCHEMA")]
        state.apply_update(
            {
                "clauses_update": [
                    {
                        "clause_id": cid,
                        "impl_locus": "/app/dispatch.py:L10-L80",
                        "probe_name": f"test_{cid.lower()}",
                        "status": "verified",
                    }
                    for cid in mandatory_ids
                ],
                "dataflows_update": [{"field_name": "turnaround_min", "status": "verified"}],
            }
        )
        final_rd = state.audit_completion_readiness()
        self.assertTrue(final_rd["ready"])
        self.assertEqual(final_rd["verified_ratio"], 1.0)
        rendered = state.render_compact_block()
        self.assertIn("Persistent Project State (`cargo-demo`", rendered)
        self.assertIn("turnaround_min", rendered)
        self.assertIn("TOW <= max_tow", rendered)

    def test_v8_l1_system_prompt_contains_5_tier_hierarchy(self) -> None:
        prompt = build_v8_l1_system_prompt()
        self.assertEqual(len(EVIDENCE_HIERARCHY), 5)
        self.assertIn("Tier 1:", prompt)
        self.assertIn("Tier 4:", prompt)
        self.assertIn("NEVER let Tier 4 override Tiers 1-3", prompt)


if __name__ == "__main__":
    unittest.main()
