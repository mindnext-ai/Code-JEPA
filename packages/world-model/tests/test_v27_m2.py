"""Unit tests for V2.7 M2: Uncertainty, ECE/AURC Calibration, and Safety Verification Policy."""

from __future__ import annotations

import unittest

import numpy as np
import torch


class TestV27M2Uncertainty(unittest.TestCase):
    def test_ece_aurc_and_ood_auroc(self) -> None:
        from jepa_world_model.uncertainty import (
            LinearErrorCalibrator,
            compute_aurc,
            compute_ece,
            compute_ood_uncertainty_auroc,
        )

        # Perfectly calibrated predictions yield low ECE
        conf = np.array([0.1, 0.1, 0.9, 0.9])
        corr = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertLess(compute_ece(conf, corr, n_bins=5), 0.15)

        id_u = np.array([0.1, 0.15, 0.2, 0.18])
        ood_u = np.array([0.7, 0.85, 0.9, 0.8])
        self.assertAlmostEqual(compute_ood_uncertainty_auroc(id_u, ood_u), 1.0)

        errs = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertLess(compute_aurc(np.array([0.1, 0.2, 0.8, 0.9]), errs), compute_aurc(np.array([0.9, 0.8, 0.2, 0.1]), errs))

        cal = LinearErrorCalibrator()
        cal.fit(np.linspace(0.0, 1.0, 40), np.linspace(0.0, 1.0, 40))
        probs = cal.predict_failure_prob(np.array([0.05, 0.95]))
        self.assertGreater(float(probs[1]), float(probs[0]))

    def test_ensemble_forward_and_irreversible_safety_gate(self) -> None:
        from jepa_world_model.uncertainty import LightweightEnsembleUncertainty, decide_verification

        ens = LightweightEnsembleUncertainty(state_dim=16, action_dim=12, hidden=32, n_members=3)
        out = ens.forward_ensemble(torch.randn(5, 16), torch.randn(5, 12))
        self.assertEqual(tuple(out["mean_pred"].shape), (5, 16))
        self.assertEqual(tuple(out["epi_std"].shape), (5,))
        self.assertTrue(bool((out["epi_std"] >= 0).all()))
        self.assertTrue(bool((out["pred_err"] >= 0).all()))

        # Safety invariant: irreversible action ALWAYS escalates even with 0 uncertainty!
        dec = decide_verification(uncertainty=0.0, risk_score=0.0, is_irreversible=True)
        self.assertEqual(dec.action, "REQUIRE_HARNESS_APPROVAL")

        dec_hi = decide_verification(uncertainty=0.8, risk_score=0.1, is_irreversible=False, policy="calibrated_threshold", threshold=0.5)
        self.assertEqual(dec_hi.action, "REQUEST_REAL_VERIFY")


if __name__ == "__main__":
    unittest.main()
