"""Unit tests for Phase 3: Persistent PUCT-MCTS & Unified Omni-H-JEPA."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch


class TestPhase3PUCTAndOmniHJEPA(unittest.TestCase):
    def test_puct_backtracks_out_of_deceptive_trap_and_rejects_rubber_stamp_probe(self) -> None:
        from jepa_world_model.puct_mcts import (
            LeafEvalResult,
            MCTSNode,
            PersistentPUCTSearcher,
            ProposedAction,
            validate_cross_world_probe,
        )

        good_probe = validate_cross_world_probe(
            probe_id="p_ok", author_world="W_win", clause_id="C1",
            public_contract_target="cli_json", scope="public_cli",
            probe_path="probes/ok.py", run_command="pytest probes/ok.py",
            probe_source="def test_c():\n    out = run_cli(['--json'])\n    assert out.returncode == 0 and 'ok' in out.stdout\n",
            baseline_exit_code=1, author_exit_code=0, peer_exit_code=1,
        )
        self.assertTrue(good_probe.mutation_kill_passed)

        bad_probe = validate_cross_world_probe(
            probe_id="p_bad", author_world="W_trap", clause_id="C1",
            public_contract_target="cli_json", scope="public_cli",
            probe_path="probes/bad.py", run_command="pytest probes/bad.py",
            probe_source="def test_bad():\n    assert True\n",
            baseline_exit_code=0, author_exit_code=0, peer_exit_code=0,
        )
        self.assertFalse(bad_probe.mutation_kill_passed)

        tree_acts = {
            "ROOT": [
                ProposedAction("trap1", "public mirage", jepa_energy=0.2, td_value=0.3),
                ProposedAction("win1", "spec fix step 1", jepa_energy=-0.3, td_value=0.8),
            ],
            "ROOT->trap1": [
                ProposedAction("trap2", "rubber stamp", jepa_energy=0.4, td_value=0.1),
            ],
            "ROOT->win1": [
                ProposedAction("win2", "verified fix", jepa_energy=-0.4, td_value=0.95),
            ],
        }
        evals = {
            "ROOT": LeafEvalResult(value=0.1, passed=False, state_hash="ROOT"),
            "ROOT->trap1": LeafEvalResult(value=0.7, passed=False, state_hash="ROOT->trap1"),
            "ROOT->trap1->trap2": LeafEvalResult(value=0.99, passed=True, is_terminal=True, probe_record=bad_probe),
            "ROOT->win1": LeafEvalResult(value=0.4, passed=False, state_hash="ROOT->win1"),
            "ROOT->win1->win2": LeafEvalResult(value=1.0, passed=True, is_terminal=True, probe_record=good_probe),
        }

        mcts = PersistentPUCTSearcher(c_puct=1.35, max_depth=3, use_uniform_prior=False)
        res = mcts.search(
            root_state_hash="ROOT",
            root_snapshot={"a.py": "v0"},
            propose_fn=lambda n: tree_acts.get(n.state_hash, []),
            evaluate_fn=lambda n, _a: evals.get(n.state_hash, LeafEvalResult(value=0.0, passed=False, is_terminal=True)),
            budget_verifications=8,
        )
        self.assertTrue(res["found_pass"])
        self.assertEqual(res["best_action_path"], ["win1", "win2"])
        self.assertLessEqual(res["verifications_used"], 5)
        self.assertTrue(isinstance(res["tree"], list) and len(res["tree"]) >= 3)

    def test_omni_h_jepa_missing_modalities_td_loss_and_checkpoint(self) -> None:
        from jepa_world_model.omni_h_jepa import OmniHJEPA, OmniHJEPAConfig

        cfg = OmniHJEPAConfig(
            code_dim=24, term_dim=16, vis_dim=20, action_dim=24,
            d_model=32, n_heads=4, n_fusion_layers=2, n_pred_layers=1,
        )
        m = OmniHJEPA(cfg)
        c0, c1 = torch.randn(6, 24), torch.randn(6, 24)
        t0, t1 = torch.randn(6, 16), torch.randn(6, 16)
        v0, v1 = torch.randn(6, 20), torch.randn(6, 20)
        act = torch.randn(6, 24)
        rew = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        done = torch.zeros(6)

        # Full 3-modality + macro slow step
        out = m.compute_loss(
            code_0=c0, term_0=t0, vis_0=v0,
            code_1=c1, term_1=t1, vis_1=v1,
            act_0=act, reward_0=rew, done_0=done,
            macro_act=act, vis_macro=v1,
        )
        self.assertTrue(bool(torch.isfinite(out["loss"])))
        self.assertGreater(out["slow_loss"], 0.0)
        self.assertGreater(out["td_loss"], 0.0)
        tau = m.update_ema(0.5)
        self.assertGreater(tau, 0.99)

        # Missing-modality subsets all produce finite latent states of identical shape
        for cm, tm, vm in [(c0, None, None), (None, t0, None), (None, None, v0), (c0, None, v0)]:
            z = m.encode(cm, tm, vm)
            self.assertEqual(tuple(z.shape), (6, 32))
            self.assertTrue(bool(torch.isfinite(z).all()))
            v = m.predict_value(z)
            self.assertEqual(tuple(v.shape), (6,))

        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "omni.pt"
            m.save_checkpoint(ck)
            m2, _ = OmniHJEPA.load_checkpoint(ck)
            z1 = m.eval().encode(c0, t0, v0)
            z2 = m2.eval().encode(c0, t0, v0)
            self.assertTrue(torch.allclose(z1, z2, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
