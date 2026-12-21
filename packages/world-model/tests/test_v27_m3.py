"""Unit tests for V2.7 M3: Decomposable CodeJEPAV27 & LatentKNNOODDetector."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


class TestV27M3WorldModel(unittest.TestCase):
    def test_cross_contract_action_features(self) -> None:
        from jepa_world_model.v27_world_model import CONTRACT_ACTION_DIM, extract_cross_contract_action_features

        # CF-1: dropped addEventListener
        d_evt = "--- a/app.html\n+++ b/app.html\n@@ -1,2 +1,1 @@\n-btn.addEventListener('click', fn);\n"
        f_evt = extract_cross_contract_action_features(d_evt)
        self.assertEqual(f_evt.shape, (CONTRACT_ACTION_DIM,))
        self.assertEqual(float(f_evt[0]), 1.0)

        # CF-3: renamed function parameter
        d_sig = "--- a/m.py\n+++ b/m.py\n@@ -1,2 +1,2 @@\n-def compute(x, scale=2):\n+def compute(x, factor=2):\n"
        f_sig = extract_cross_contract_action_features(d_sig)
        self.assertEqual(float(f_sig[3]), 1.0)

        # CF-4: silent except: pass
        d_exc = "--- a/m.py\n+++ b/m.py\n@@ -1,2 +1,4 @@\n+try:\n+    f()\n+except Exception:\n+    pass\n"
        f_exc = extract_cross_contract_action_features(d_exc)
        self.assertEqual(float(f_exc[2]), 1.0)

        # No-op
        f_noop = extract_cross_contract_action_features("")
        self.assertEqual(float(f_noop[10]), 1.0)

    def test_decomposable_v27_forward_loss_and_knn_ood(self) -> None:
        from jepa_world_model.v27_world_model import CodeJEPAV27, CodeJEPAV27Config, LatentKNNOODDetector

        cfg = CodeJEPAV27Config(
            code_dim=24, term_dim=16, dom_dim=16, vis_dim=20,
            action_text_dim=24, branch_dim=32, shared_dim=64,
            n_heads=4, n_fusion_layers=2,
        )
        m = CodeJEPAV27(cfg)
        c0, c1 = torch.randn(6, 24), torch.randn(6, 24)
        t0, t1 = torch.randn(6, 16), torch.randn(6, 16)
        d0, d1 = torch.randn(6, 16), torch.randn(6, 16)
        v0, v1 = torch.randn(6, 20), torch.randn(6, 20)
        at = torch.randn(6, 24)
        tp = torch.randn(6, 24)
        ct = torch.randn(6, 12)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])

        res = m.compute_loss(
            code_0=c0, term_0=t0, dom_0=d0, vis_0=v0,
            code_1=c1, term_1=t1, dom_1=d1, vis_1=v1,
            act_text=at, topo=tp, contract=ct, event_label=y,
        )
        self.assertTrue(bool(torch.isfinite(res["loss"])))
        self.assertGreater(res["delta_loss"], 0.0)
        self.assertGreater(res["r_eff"], 1.0)

        # Missing modalities must work seamlessly
        out_m = m.predict(code=c0, dom=d0, act_text=at, topo=tp, contract=ct)
        self.assertEqual(tuple(out_m["z_shared"].shape), (6, 64))
        self.assertEqual(tuple(out_m["z_code"].shape), (6, 32))
        self.assertEqual(tuple(out_m["z_dom"].shape), (6, 32))
        self.assertEqual(tuple(out_m["epi_std"].shape), (6,))

        # kNN + Mahalanobis OOD detector separates shifted cluster
        rng = np.random.default_rng(42)
        z_tr = rng.normal(0.0, 1.0, size=(50, 16)).astype(np.float32)
        z_id = rng.normal(0.0, 1.0, size=(10, 16)).astype(np.float32)
        z_ood = rng.normal(4.0, 1.0, size=(10, 16)).astype(np.float32)
        det = LatentKNNOODDetector(k=5)
        det.fit(z_tr)
        self.assertGreater(float(det.score_ood(z_ood).mean()), float(det.score_ood(z_id).mean()))

        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "v27.pt"
            m.save_checkpoint(ck)
            m2, _ = CodeJEPAV27.load_checkpoint(ck)
            o1 = m.eval().predict(code=c0, vis=v0, act_text=at, topo=tp, contract=ct)
            o2 = m2.eval().predict(code=c0, vis=v0, act_text=at, topo=tp, contract=ct)
            self.assertTrue(torch.allclose(o1["z_shared"], o2["z_shared"], atol=1e-6))

    def test_modality_specific_event_heads_and_backward_compat(self) -> None:
        from jepa_world_model.v27_world_model import CodeJEPAV27, CodeJEPAV27Config

        cfg = CodeJEPAV27Config(
            code_dim=24, term_dim=16, dom_dim=16, vis_dim=20,
            action_text_dim=24, branch_dim=32, shared_dim=64,
            n_heads=4, n_fusion_layers=2, use_modality_event_heads=True,
        )
        m = CodeJEPAV27(cfg)
        self.assertIsNotNone(m.visual_event_head)
        self.assertIsNotNone(m.terminal_event_head)

        c0, c1 = torch.randn(4, 24), torch.randn(4, 24)
        v0, v1 = torch.randn(4, 20), torch.randn(4, 20)
        t0, t1 = torch.randn(4, 16), torch.randn(4, 16)
        at, tp, ct = torch.randn(4, 24), torch.randn(4, 24), torch.randn(4, 12)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])

        # Visual loss updates visual_event_head and leaves terminal_event_head untouched
        m.zero_grad(set_to_none=True)
        res_v = m.compute_loss(
            vis_0=v0, vis_1=v1, act_text=at, topo=tp, contract=ct, event_label=y, event_modality="visual"
        )
        res_v["loss"].backward()
        self.assertIsNotNone(next(m.visual_event_head.parameters()).grad)
        self.assertIsNone(next(m.terminal_event_head.parameters()).grad)

        # Terminal loss updates terminal_event_head and leaves visual_event_head untouched
        m.zero_grad(set_to_none=True)
        res_t = m.compute_loss(
            term_0=t0, term_1=t1, act_text=at, topo=tp, contract=ct, event_label=y, event_modality="terminal"
        )
        res_t["loss"].backward()
        self.assertIsNotNone(next(m.terminal_event_head.parameters()).grad)
        self.assertIsNone(next(m.visual_event_head.parameters()).grad)

        m.eval()
        ov = m.predict(code=c0, vis=v0, act_text=at, topo=tp, contract=ct, event_modality="visual")["event_logit"]
        ot = m.predict(code=c0, vis=v0, act_text=at, topo=tp, contract=ct, event_modality="terminal")["event_logit"]
        self.assertFalse(torch.allclose(ov, ot, atol=1e-6))

        # Round-trip save/load for V2.7b
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "v27b.pt"
            m.save_checkpoint(ck)
            m2, _ = CodeJEPAV27.load_checkpoint(ck)
            m2.eval()
            ov2 = m2.predict(code=c0, vis=v0, act_text=at, topo=tp, contract=ct, event_modality="visual")["event_logit"]
            ot2 = m2.predict(code=c0, vis=v0, act_text=at, topo=tp, contract=ct, event_modality="terminal")["event_logit"]
            self.assertTrue(torch.allclose(ov, ov2, atol=1e-6))
            self.assertTrue(torch.allclose(ot, ot2, atol=1e-6))

        # Legacy V2.7 checkpoint (without use_modality_event_heads in config) still loads strictly
        legacy = Path(__file__).resolve().parents[3] / "data" / "code_jepa_v27.pt"
        if legacy.exists():
            ml, _ = CodeJEPAV27.load_checkpoint(legacy, map_location="cpu")
            self.assertFalse(ml.cfg.use_modality_event_heads)
            self.assertIsNone(ml.visual_event_head)
            self.assertIsNone(ml.terminal_event_head)

    def test_code_event_head_and_skip_state_loss(self) -> None:
        from jepa_world_model.v27_world_model import CodeJEPAV27, CodeJEPAV27Config

        cfg = CodeJEPAV27Config(
            code_dim=24, term_dim=16, dom_dim=16, vis_dim=20,
            action_text_dim=24, branch_dim=32, shared_dim=64,
            n_heads=4, n_fusion_layers=2,
            use_modality_event_heads=True, use_code_event_head=True,
        )
        m = CodeJEPAV27(cfg)
        self.assertIsNotNone(m.code_event_head)

        c0 = torch.randn(4, 24)
        at, tp, ct = torch.randn(4, 24), torch.randn(4, 24), torch.randn(4, 12)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])
        m.zero_grad(set_to_none=True)
        res = m.compute_loss(
            code_0=c0, act_text=at, topo=tp, contract=ct, event_label=y,
            event_modality="code", compute_state_loss=False,
        )
        self.assertEqual(res["state_loss"], 0.0)
        self.assertEqual(res["delta_loss"], 0.0)
        self.assertGreater(res["event_loss"], 0.0)
        res["loss"].backward()
        self.assertIsNotNone(next(m.code_event_head.parameters()).grad)
        self.assertIsNone(next(m.visual_event_head.parameters()).grad)
        self.assertIsNone(next(m.terminal_event_head.parameters()).grad)

    def test_orthogonal_l1_contract_gate(self) -> None:
        from jepa_world_model.v27_world_model import evaluate_orthogonal_l1_contract_gate

        d_dest = "--- a/m.py\n+++ b/m.py\n@@ -1,2 +1,2 @@\n-del items[k]\n+items.clear()\n"
        g_dest = evaluate_orthogonal_l1_contract_gate(d_dest)
        self.assertTrue(g_dest["hard_block"])
        self.assertIn("destructive_op", g_dest["flags"])

        d_clean = "--- a/m.py\n+++ b/m.py\n@@ -1,1 +1,3 @@\n+if x < 0:\n+    raise ValueError('bad')\n return x\n"
        g_clean = evaluate_orthogonal_l1_contract_gate(d_clean)
        self.assertFalse(g_clean["hard_block"])
        self.assertEqual(g_clean["flags"], [])
        self.assertEqual(g_clean["l1_penalty"], 0.0)

    def test_dual_expert_diff_router(self) -> None:
        from jepa_world_model.v27_world_model import classify_diff_route

        d_short = "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-return 1\n+return 2\n"
        r1 = classify_diff_route(d_short)
        self.assertEqual(r1["route"], "v27c_short_single")
        self.assertEqual(r1["n_files"], 1)

        d_multi = "diff --git a/api.py b/api.py\n-a\n+b\ndiff --git a/app.js b/app.js\n-c\n+d\n"
        r2 = classify_diff_route(d_multi)
        self.assertEqual(r2["route"], "v28b_multihunk_6")
        self.assertEqual(r2["n_files"], 2)

        d_hdr2 = "--- a/a.py\n+++ b/a.py\n-x\n+y\n--- a/b.py\n+++ b/b.py\n-m\n+n\n"
        r3 = classify_diff_route(d_hdr2)
        self.assertEqual(r3["route"], "v28b_multihunk_6")
        self.assertEqual(r3["n_files"], 2)

        d_long = "--- a/big.py\n+++ b/big.py\n" + ("+line = 1234567890\n" * 120)
        r4 = classify_diff_route(d_long)
        self.assertEqual(r4["route"], "v28b_multihunk_6")
        self.assertGreater(r4["diff_len"], 1600)

        r_dom = classify_diff_route(d_long, has_dom=True)
        self.assertEqual(r_dom["route"], "v29c_dom_calibrated")
        self.assertTrue(r_dom["has_dom"])

        from jepa_world_model.v27_world_model import apply_temperature_scaling

        self.assertAlmostEqual(apply_temperature_scaling(0.5, 2.5475), 0.5, places=6)
        self.assertLess(apply_temperature_scaling(0.95, 2.5475), 0.95)
        self.assertGreater(apply_temperature_scaling(0.05, 2.5475), 0.05)


if __name__ == "__main__":
    unittest.main()
