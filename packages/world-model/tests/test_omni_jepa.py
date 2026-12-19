"""Unit tests for Omni-JEPA V4 (5-Head Code/Infra World Model) & Visual-UI JEPA."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from PIL import Image, ImageDraw

from jepa_world_model.omni_code_jepa import (
    OMNI_HEAD_NAMES,
    OMNI_NUM_DIM,
    OmniCodeJEPAConfig,
    OmniCodeJEPAV4,
    compute_omni_numeric_features,
)
from jepa_world_model.visual_ui_jepa import (
    VISUAL_PIXEL_DIM,
    VisualUIJEPAConfig,
    VisualUIQualityHead,
    extract_pixel_geometry_features,
)


class TestOmniJEPA(unittest.TestCase):
    def test_omni_code_jepa_v4_forward_and_loss(self) -> None:
        cfg = OmniCodeJEPAConfig(sem_dim=64, num_dim=OMNI_NUM_DIM, d_model=64, d_latent=32, n_blocks=1)
        model = OmniCodeJEPAV4(cfg)
        sem = torch.randn(16, 64)
        num = torch.randn(16, OMNI_NUM_DIM)
        y = torch.randint(0, 2, (16, len(OMNI_HEAD_NAMES))).float()
        m = torch.ones_like(y)
        out = model.compute_loss(sem, num, y, m)
        self.assertEqual(tuple(out["logits"].shape), (16, 5))
        self.assertTrue(bool(torch.isfinite(out["loss"])))
        self.assertGreater(out["r_eff"], 1.0)

    def test_omni_numeric_features_detect_security_and_infra(self) -> None:
        diff_sec = "--- a/auth.py\n+++ b/auth.py\n@@ -1,3 +1,1 @@\n-if not verify_jwt_signature(token): raise PermissionError()\n return ok()\n"
        f_sec = compute_omni_numeric_features([0.0] * 16, diff_sec, ["auth.py"], False)
        self.assertEqual(f_sec.shape, (OMNI_NUM_DIM,))
        self.assertEqual(f_sec[17], 0.0)
        self.assertGreater(f_sec[18], 0.0)

        diff_infra = "--- a/Dockerfile\n+++ b/Dockerfile\n@@ -1,2 +1,1 @@\n-USER nonroot\n CMD [\"app\"]\n"
        f_inf = compute_omni_numeric_features([0.0] * 16, diff_infra, ["Dockerfile"], False)
        self.assertEqual(f_inf[17], 1.0)

    def test_visual_ui_pixel_telemetry_and_quality_head(self) -> None:
        blank = Image.new("RGB", (400, 300), (255, 255, 255))
        v_blank, info_blank = extract_pixel_geometry_features(blank)
        self.assertEqual(v_blank.shape, (VISUAL_PIXEL_DIM,))
        self.assertLess(info_blank["fg_coverage"], 0.01)

        rich = Image.new("RGB", (400, 300), (240, 248, 255))
        draw = ImageDraw.Draw(rich)
        draw.rectangle([80, 60, 320, 240], fill=(56, 189, 248))
        draw.ellipse([130, 90, 270, 210], fill=(249, 115, 22))
        v_rich, info_rich = extract_pixel_geometry_features(rich)
        self.assertGreater(info_rich["fg_coverage"], 0.25)
        self.assertGreater(info_rich["color_entropy"], info_blank["color_entropy"])

        head = VisualUIQualityHead(VisualUIJEPAConfig(clip_dim=32, d_hidden=32, d_latent=16))
        c = torch.randn(8, 32)
        p = torch.tensor(np.stack([v_blank, v_rich] * 4), dtype=torch.float32)
        y = torch.tensor([[0.0, 0.0], [1.0, 1.0]] * 4, dtype=torch.float32)
        res = head.compute_loss(c, p, y)
        self.assertTrue(bool(torch.isfinite(res["loss"])))
        self.assertGreater(res["r_eff"], 1.0)

    def test_true_latent_jepa_pure_selfsup_rollout_and_ema(self) -> None:
        from jepa_world_model.true_jepa import TrueJEPAConfig, TrueLatentJEPA

        cfg = TrueJEPAConfig(state_dim=32, action_dim=48, d_latent=24, d_hidden=32, n_pred_layers=1)
        m = TrueLatentJEPA(cfg)
        s0 = torch.randn(12, 32)
        acts = torch.randn(12, 3, 48)
        tgts = torch.randn(12, 3, 32)
        out = m.compute_self_supervised_loss(s0, acts, tgts)
        self.assertTrue(bool(torch.isfinite(out["loss"])))
        self.assertGreater(out["r_eff"], 1.0)
        tau = m.update_ema(0.5)
        self.assertGreater(tau, 0.98)
        im = m.imagine_next(s0, acts[:, 0, :])
        self.assertEqual(tuple(im["s_hat"].shape), (12, 32))

    def test_spatial_hunk_true_jepa_v2(self) -> None:
        from jepa_world_model.spatial_true_jepa import (
            SpatialHunkJEPAConfig,
            SpatialHunkTrueJEPAV2,
            TOPO_DIM,
            extract_zero_truncation_diff_topology,
            split_diff_into_multi_hunks,
        )

        # Build a >20 KB inline <style> deletion diff spanning >400 CSS lines
        removed_css = "".join(f"-.card-{i} {{ color: #38bdf8; border: 1px solid #1e293b; }}\n" for i in range(420))
        big_diff = f"--- a/app.html\n+++ b/app.html\n@@ -7,422 +7,2 @@\n-<style>\n{removed_css}-</style>\n"
        self.assertGreater(len(big_diff), 20000)

        topo = extract_zero_truncation_diff_topology(big_diff)
        self.assertEqual(topo.shape, (TOPO_DIM,))
        self.assertGreater(topo[7], 0.0)   # <style> removed flag
        self.assertGreater(topo[21], 0.5)  # heavy deletion shock
        self.assertGreater(topo[22], 0.5)  # stylesheet/<style> strip shock

        hunks = split_diff_into_multi_hunks(big_diff, max_hunks=12, chunk_chars=700)
        self.assertGreaterEqual(len(hunks), 8)
        self.assertLessEqual(len(hunks), 12)
        self.assertIn(".card-0", hunks[0])
        self.assertIn(".card-41", hunks[-1])

        cfg = SpatialHunkJEPAConfig(
            patch_dim=32, global_dim=16, n_patches=50, hunk_dim=24,
            max_hunks=6, d_model=32, n_heads=4, n_layers=2,
        )
        v2 = SpatialHunkTrueJEPAV2(cfg)
        p0 = torch.randn(8, 50, 32)
        s0 = torch.randn(8, 16)
        hk = torch.randn(8, 6, 24)
        hm = torch.ones(8, 6, dtype=torch.bool)
        tp = torch.randn(8, TOPO_DIM)
        pt = torch.randn(8, 50, 32)
        st = torch.randn(8, 16)
        loss_out = v2.compute_self_supervised_loss(p0, s0, hk, hm, tp, pt, st)
        self.assertTrue(bool(torch.isfinite(loss_out["loss"])))
        self.assertGreater(loss_out["r_eff"], 1.0)
        tau = v2.update_ema(0.5)
        self.assertGreater(tau, 0.98)
        im = v2.imagine_next(p0, s0, hk, hm, tp)
        self.assertEqual(tuple(im["s_hat_global"].shape), (8, 16))
        self.assertEqual(tuple(im["patch_delta_7x7"].shape), (8, 7, 7))

    def test_spatial_hunk_v25_rollout_and_mpc(self) -> None:
        from jepa_world_model.spatial_true_jepa import (
            SpatialHunkJEPAConfig,
            SpatialHunkTrueJEPAV2,
            SpatialLatentMPCPlanner,
            TOPO_DIM,
        )

        cfg = SpatialHunkJEPAConfig(
            patch_dim=32, global_dim=16, n_patches=50, hunk_dim=24,
            max_hunks=4, d_model=32, n_heads=4, n_layers=2,
        )
        m = SpatialHunkTrueJEPAV2(cfg)
        p0 = torch.randn(6, 50, 32)
        s0 = torch.randn(6, 16)
        hk_seq = torch.randn(6, 3, 4, 24)
        hm_seq = torch.ones(6, 3, 4, dtype=torch.bool)
        tp_seq = torch.randn(6, 3, TOPO_DIM)
        p_tgts = torch.randn(6, 3, 50, 32)
        s_tgts = torch.randn(6, 3, 16)

        ro = m.rollout_latent(p0, s0, hk_seq, hm_seq, tp_seq)
        self.assertEqual(tuple(ro["z_preds"].shape), (6, 3, 50, 32))
        self.assertEqual(tuple(ro["s_preds"].shape), (6, 3, 16))
        self.assertEqual(tuple(ro["patch_deltas_7x7"].shape), (6, 3, 7, 7))

        rl = m.compute_rollout_loss(p0, s0, hk_seq, hm_seq, tp_seq, p_tgts, s_tgts)
        self.assertTrue(bool(torch.isfinite(rl["loss"])))
        self.assertGreater(rl["r_eff"], 1.0)

        planner = SpatialLatentMPCPlanner(m)
        cands = [
            {"name": f"cand_{i}", "hunks": np.random.randn(4, 24).astype(np.float32), "hunk_mask": np.ones(4, dtype=bool), "topo": np.random.randn(TOPO_DIM).astype(np.float32)}
            for i in range(4)
        ]
        gv = np.random.randn(16).astype(np.float32)
        dv = np.random.randn(16).astype(np.float32)
        plans = planner.plan_beam(p0[0], s0[0], cands, gv, dv, horizon=2, beam_width=3, top_k=2)
        self.assertEqual(len(plans), 2)
        self.assertEqual(len(plans[0]["actions"]), 2)
        self.assertLessEqual(plans[0]["total_cost"], plans[1]["total_cost"])

    def test_phase1_style_topology_gating_and_hunk_tags(self) -> None:
        from jepa_world_model.spatial_true_jepa import (
            compute_style_bytes_removed_ratio,
            extract_zero_truncation_diff_topology,
            split_diff_into_multi_hunks,
        )

        # Bulk <style> deletion containing multiple overflow:hidden/height rules MUST NOT fire topo[23]
        css_lines = "\n".join(
            [f"-.card-{i} {{ overflow: hidden; height: {40 + i}px; color: #22d3ee; background: #0f172a; padding: 12px; border-radius: 8px; }}" for i in range(45)]
        )
        strip_diff = f"--- a/app.html\n+++ b/app.html\n@@ -1,50 +1,2 @@\n-<style>\n{css_lines}\n-</style>\n"
        topo_strip = extract_zero_truncation_diff_topology(strip_diff)
        self.assertEqual(float(topo_strip[22]), 1.0)
        self.assertEqual(float(topo_strip[23]), 0.0)
        self.assertGreater(compute_style_bytes_removed_ratio(strip_diff), 0.95)

        hunks = split_diff_into_multi_hunks(strip_diff, max_hunks=12, chunk_chars=700)
        self.assertGreater(len(hunks), 2)
        self.assertTrue(any("[-<style> deleted]" in h for h in hunks[1:]))

        # Genuine clip/hide repair (no <style> deletion) MUST still fire topo[23]
        repair_diff = (
            "--- a/app.html\n+++ b/app.html\n@@ -5,6 +5,3 @@\n"
            "-html { overflow: hidden; height: 100px; }\n"
            "-body { overflow: hidden; max-height: 120px; }\n"
            "-.box { opacity: 0; }\n"
        )
        topo_rep = extract_zero_truncation_diff_topology(repair_diff)
        self.assertEqual(float(topo_rep[22]), 0.0)
        self.assertGreater(float(topo_rep[23]), 0.5)

    def test_phase1_server_full_file_write_diff(self) -> None:
        import sys
        import tempfile
        from pathlib import Path

        scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from rtx4060_jepa_guard_server import _extract_diff_from_raw_action

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "index.html"
            fp.write_text("<html><style>body{color:red}</style></html>\n", encoding="utf-8")
            diff_existing = _extract_diff_from_raw_action(
                {
                    "target_files": ["index.html"],
                    "raw_arguments": {"path": "index.html", "content": "<html><body>bare</body></html>\n"},
                },
                repo_root=td,
            )
            self.assertIn("-<html><style>body{color:red}</style></html>", diff_existing)
            self.assertIn("+<html><body>bare</body></html>", diff_existing)

            diff_new = _extract_diff_from_raw_action(
                {
                    "target_files": ["brand_new.html"],
                    "raw_arguments": {"path": "brand_new.html", "content": "<html>new</html>\n"},
                },
                repo_root=td,
            )
            self.assertIn("--- /dev/null", diff_new)
            self.assertIn("+<html>new</html>", diff_new)

    def test_phase2_v26_topk_step_emb_pushforward_warm_start(self) -> None:
        import tempfile
        from pathlib import Path
        from jepa_world_model.spatial_true_jepa import (
            SpatialHunkJEPAConfig,
            SpatialHunkTrueJEPAV2,
            SpatialLatentMPCPlanner,
            TOPO_DIM,
        )

        v2_cfg = SpatialHunkJEPAConfig(
            patch_dim=32, global_dim=16, n_patches=50, hunk_dim=24,
            max_hunks=4, d_model=32, n_heads=4, n_layers=2,
        )
        m_v2 = SpatialHunkTrueJEPAV2(v2_cfg)
        v26_cfg = SpatialHunkJEPAConfig(
            patch_dim=32, global_dim=16, n_patches=50, hunk_dim=24,
            max_hunks=4, d_model=32, n_heads=4, n_layers=2,
            use_topk_max_pool=True, topk_patches=8,
            use_step_emb=True, max_rollout_steps=4,
            centered_patch_sigreg=True, delta_sigreg_weight=0.08,
            hard_patch_weight=0.08, pushforward_prob=0.5,
        )
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "v2.pt"
            m_v2.save_checkpoint(ck)
            m_v26 = SpatialHunkTrueJEPAV2.warm_start_v26_from_v2(ck, v26_cfg)

        p0 = torch.randn(4, 50, 32)
        s0 = torch.randn(4, 16)
        hk = torch.randn(4, 2, 4, 24)
        hm = torch.ones(4, 2, 4, dtype=torch.bool)
        tp = torch.randn(4, 2, TOPO_DIM)
        pt = torch.randn(4, 2, 50, 32)
        st = torch.randn(4, 2, 16)

        m_v26.train()
        rl = m_v26.compute_rollout_loss(p0, s0, hk, hm, tp, pt, st, horizon_weights=(0.0, 1.0))
        self.assertTrue(bool(torch.isfinite(rl["loss"])))
        self.assertGreater(rl["hard_patch_loss"], 0.0)
        self.assertGreater(rl["delta_sigreg_loss"], 0.0)

        m_v26.eval()
        # Epoch-0 warm-start check: z_hat_next is bit-exact with V2 (step_emb=0); global LayerNorm spans 6D vs 4D
        im_v2 = m_v2.eval().imagine_next(p0, s0, hk[:, 0], hm[:, 0], tp[:, 0])
        im_v26 = m_v26.imagine_next(p0, s0, hk[:, 0], hm[:, 0], tp[:, 0])
        self.assertTrue(torch.allclose(im_v2["z_hat_next"], im_v26["z_hat_next"], atol=1e-5))
        g_cos = torch.nn.functional.cosine_similarity(im_v2["s_hat_global"], im_v26["s_hat_global"], dim=-1).mean().item()
        self.assertGreater(g_cos, 0.90)

        planner = SpatialLatentMPCPlanner(m_v26)
        cands = [
            {"name": f"c_{i}", "hunks": np.random.randn(4, 24).astype(np.float32), "hunk_mask": np.ones(4, dtype=bool), "topo": np.random.randn(TOPO_DIM).astype(np.float32)}
            for i in range(3)
        ]
        plans = planner.plan_beam(p0[0], s0[0], cands, np.random.randn(16).astype(np.float32), np.random.randn(16).astype(np.float32), horizon=2, beam_width=3, top_k=2)
        self.assertEqual(len(plans), 2)


if __name__ == "__main__":
    unittest.main()
