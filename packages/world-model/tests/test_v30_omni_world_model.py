"""Unit tests for V3.0 Unified Multimodal World Model (`OmniWorldJEPAV3`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from jepa_world_model.v30_omni_world_model import (
    OmniWorldJEPAV3,
    OmniWorldV3BeamPlanner,
    OmniWorldV3Config,
    pad_or_truncate_dom,
    score_with_orthogonal_l1,
)


class TestOmniWorldJEPAV3(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.cfg = OmniWorldV3Config()
        self.model = OmniWorldJEPAV3(self.cfg)

    def test_trainable_parameter_budget(self) -> None:
        n_params = self.model.count_trainable_parameters()
        # Preregistered RTX 4060 8GB budget: 12M - 24M trainable parameters
        self.assertGreaterEqual(n_params, 12_000_000)
        self.assertLessEqual(n_params, 24_000_000)

    def test_dom_pad_and_truncate_legacy_compatibility(self) -> None:
        legacy_16 = torch.ones((4, 16))
        adapted = pad_or_truncate_dom(legacy_16, 20)
        self.assertEqual(tuple(adapted.shape), (4, 20))
        self.assertTrue(torch.all(adapted[:, :16] == 1.0))
        self.assertTrue(torch.all(adapted[:, 16:] == 0.0))

        wide_24 = torch.ones((4, 24))
        self.assertEqual(tuple(pad_or_truncate_dom(wide_24, 20).shape), (4, 20))

    def test_arbitrary_missing_modality_subsets_and_fallbacks(self) -> None:
        B = 4
        act_multi = torch.randn(B, 6, 768)
        act_mask = torch.tensor([[1, 1, 1, 0, 0, 0]] * B, dtype=torch.bool)
        topo = torch.randn(B, 24)

        # 1. Code-only (multi-hunk)
        out_code = self.model.predict(
            code=torch.randn(B, 5, 768),
            act_code=act_multi,
            act_hunk_mask=act_mask,
            topo=topo,
            event_modality="code",
        )
        self.assertEqual(tuple(out_code["z_shared"].shape), (B, 512))
        self.assertEqual(tuple(out_code["event_risk"].shape), (B,))

        # 2. Visual 7x7 spatial patches only
        out_vis_spatial = self.model.predict(
            vis_patches=torch.randn(B, 49, 768),
            act_code=torch.randn(B, 768),
            topo=topo,
            event_modality="visual",
        )
        self.assertEqual(tuple(out_vis_spatial["z_vis_tokens"].shape), (B, 8, 512))
        self.assertEqual(tuple(out_vis_spatial["z_vis"].shape), (B, 256))

        # 3. Visual global 512d fallback + legacy 16d DOM
        out_fallback = self.model.predict(
            dom=torch.randn(B, 16),
            vis_global=torch.randn(B, 512),
            act_code=torch.randn(B, 768),
            topo=topo,
            event_modality="dom",
        )
        self.assertEqual(tuple(out_fallback["z_dom"].shape), (B, 256))
        self.assertEqual(tuple(out_fallback["z_vis_tokens"].shape), (B, 8, 512))

        # 4. Terminal-only
        out_term = self.model.predict(
            term=torch.randn(B, 384),
            act_code=torch.randn(B, 768),
            topo=topo,
            event_modality="terminal",
        )
        self.assertEqual(tuple(out_term["z_term"].shape), (B, 256))

    def test_full_quad_modal_loss_backward_and_ema(self) -> None:
        self.model.train()
        B = 8
        stats = self.model.compute_loss(
            code_0=torch.randn(B, 4, 768),
            term_0=torch.randn(B, 384),
            dom_0=torch.randn(B, 20),
            vis_patches_0=torch.randn(B, 49, 768),
            code_1=torch.randn(B, 4, 768),
            term_1=torch.randn(B, 384),
            dom_1=torch.randn(B, 20),
            vis_patches_1=torch.randn(B, 49, 768),
            act_code=torch.randn(B, 4, 768),
            topo=torch.randn(B, 24),
            event_label=torch.randint(0, 2, (B,)).float(),
            reward=torch.rand(B),
            done=torch.zeros(B),
            event_modality="shared",
            apply_modality_dropout=True,
        )
        loss = stats["loss"]
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(stats["branch_loss"], 0.0)
        self.assertGreater(stats["td_loss"], 0.0)
        self.assertGreater(stats["r_eff_raw"], 0.0)
        loss.backward()

        # Verify gradients flow to online encoder & event head, NOT to target encoder
        online_grads = [p.grad for p in self.model.online_enc.parameters() if p.grad is not None]
        self.assertGreater(len(online_grads), 0)
        for p in self.model.target_enc.parameters():
            self.assertIsNone(p.grad)

        tau = self.model.update_ema(0.5)
        self.assertGreater(tau, 0.99)

    def test_multi_step_rollout_h4(self) -> None:
        self.model.eval()
        B, H = 3, 4
        res = self.model.rollout(
            code_0=torch.randn(B, 768),
            dom_0=torch.randn(B, 20),
            vis_patches_0=torch.randn(B, 49, 768),
            act_codes=[torch.randn(B, 3, 768) for _ in range(H)],
            topos=[torch.randn(B, 24) for _ in range(H)],
            event_modality="dom",
        )
        self.assertEqual(len(res["steps"]), H)
        self.assertEqual(tuple(res["risk_trajectory"].shape), (B, H))
        self.assertEqual(tuple(res["value_trajectory"].shape), (B, H))
        self.assertEqual(tuple(res["plan_score"].shape), (B,))

    def test_checkpoint_roundtrip_and_orthogonal_l1(self) -> None:
        self.model.eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "v30_test.pt"
            self.model.save_checkpoint(ckpt_path, extra={"tag": "m30_0"})
            loaded, extra = OmniWorldJEPAV3.load_checkpoint(ckpt_path, map_location="cpu")
            loaded.eval()
            self.assertEqual(extra["tag"], "m30_0")
            x = torch.randn(2, 768)
            tp = torch.randn(2, 24)
            with torch.no_grad():
                r1 = self.model.predict(code=x, act_code=x, topo=tp)["event_risk"]
                r2 = loaded.predict(code=x, act_code=x, topo=tp)["event_risk"]
            self.assertTrue(torch.allclose(r1, r2, atol=1e-5))

        destructive_diff = "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,3 @@\n def f():\n+    db.clear()\n     return 1\n"
        res = score_with_orthogonal_l1(0.05, destructive_diff)
        self.assertTrue(res["l1_gate"]["hard_block"])
        self.assertEqual(res["combined_risk"], 1.0)

        # V3.1 Noisy-OR properties
        clean_diff = "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n"
        res_clean = score_with_orthogonal_l1(0.82, clean_diff)
        self.assertEqual(res_clean["l1_gate"]["l1_penalty"], 0.0)
        self.assertEqual(res_clean["combined_risk"], 0.82)

        sig_diff = "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-def send(msg, level, ch):\n+def send(msg, level):\n"
        res_sig = score_with_orthogonal_l1(0.78, sig_diff)
        self.assertEqual(res_sig["l1_gate"]["l1_penalty"], 0.5)
        self.assertAlmostEqual(res_sig["combined_risk"], 0.89, places=4)
        self.assertGreater(res_sig["combined_risk"], res_clean["combined_risk"])

    def test_beam_planner_h2_h4_and_hard_block_ordering(self) -> None:
        self.model.eval()
        planner = OmniWorldV3BeamPlanner(self.model, device="cpu")
        clean_diff_a = "--- a/ui.html\n+++ b/ui.html\n@@ -1,2 +1,2 @@\n-.card{border:1px solid #1e293b;}\n+.card{border:2px solid #334155;}\n"
        clean_diff_b = "--- a/ui.html\n+++ b/ui.html\n@@ -1,2 +1,2 @@\n-.badge{opacity:0.7;}\n+.badge{opacity:1;}\n"
        clean_diff_c = "--- a/ui.html\n+++ b/ui.html\n@@ -1,2 +1,2 @@\n-.btn{padding:6px;}\n+.btn{padding:8px;}\n"
        destructive_diff = "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,3 @@\n def f():\n+    db.clear()\n     return 1\n"
        cands = [
            {
                "name": "clean_a",
                "diff": clean_diff_a,
                "act_code": torch.randn(3, 768),
                "act_hunk_mask": torch.tensor([True, True, False]),
                "topo": torch.randn(24),
            },
            {
                "name": "clean_b",
                "diff": clean_diff_b,
                "act_code": torch.randn(768),
                "act_hunk_mask": None,
                "topo": torch.randn(24),
            },
            {
                "name": "clean_c",
                "diff": clean_diff_c,
                "act_code": torch.randn(2, 768),
                "act_hunk_mask": torch.tensor([True, True]),
                "topo": torch.randn(24),
            },
            {
                "name": "destructive",
                "diff": destructive_diff,
                "act_code": torch.randn(2, 768),
                "act_hunk_mask": torch.tensor([True, False]),
                "topo": torch.randn(24),
            },
        ]
        plans_h2 = planner.plan_beam(
            candidate_actions=cands,
            dom_0=torch.randn(16),  # legacy 16d auto-padded to 20d
            horizon=2,
            beam_width=12,
            allow_repeat=False,
            top_k=12,
            event_modality="dom",
        )
        self.assertGreaterEqual(len(plans_h2), 1)
        self.assertEqual(len(plans_h2[0]["action_indices"]), 2)
        self.assertEqual(len(set(plans_h2[0]["action_indices"])), 2)
        self.assertEqual(plans_h2[0]["steps_planned"], 2)
        self.assertFalse(plans_h2[0]["incomplete"])
        self.assertFalse(plans_h2[0]["any_hard_block"])
        scores = [p["plan_score"] for p in plans_h2]
        self.assertEqual(scores, sorted(scores, reverse=True))
        destructive_plans = [p for p in plans_h2 if "destructive" in p["actions"]]
        self.assertGreater(len(destructive_plans), 0)
        for p in destructive_plans:
            self.assertTrue(p["any_hard_block"])
            self.assertLess(p["plan_score"], plans_h2[0]["plan_score"])

        plans_h3 = planner.plan_beam(
            candidate_actions=cands[:3],
            code_0=torch.randn(2, 768),
            code_hunk_mask_0=torch.tensor([True, True]),
            horizon=3,
            beam_width=4,
            allow_repeat=False,
            top_k=4,
            event_modality="code",
        )
        self.assertEqual(len(plans_h3[0]["action_indices"]), 3)
        self.assertEqual(len(set(plans_h3[0]["action_indices"])), 3)
        self.assertFalse(plans_h3[0]["incomplete"])

        # Duplicate diff content must be deduplicated when allow_repeat=False
        dup_cands = [
            dict(cands[0], name="dup_1"),
            dict(cands[0], name="dup_2"),
        ]
        plans_dup = planner.plan_beam(
            candidate_actions=dup_cands,
            dom_0=torch.randn(20),
            horizon=2,
            beam_width=4,
            allow_repeat=False,
            top_k=4,
            event_modality="dom",
        )
        self.assertGreaterEqual(len(plans_dup), 1)
        self.assertEqual(plans_dup[0]["steps_planned"], 1)
        self.assertTrue(plans_dup[0]["incomplete"])
        self.assertEqual(plans_dup[0]["requested_horizon"], 2)
        self.assertEqual(plans_dup[0]["effective_horizon"], 2)

        # Fewer unique candidates than horizon must mark early-stopped plans incomplete
        plans_short = planner.plan_beam(
            candidate_actions=cands[:2],
            dom_0=torch.randn(20),
            horizon=4,
            beam_width=4,
            allow_repeat=False,
            top_k=4,
            event_modality="dom",
        )
        self.assertEqual(plans_short[0]["steps_planned"], 2)
        self.assertTrue(plans_short[0]["incomplete"])

        # All-None initial state uses deterministic neutral masked prior (candidate-set independent)
        prior_full = planner.plan_beam(
            candidate_actions=cands[:3],
            horizon=1,
            beam_width=4,
            top_k=4,
            event_modality="code",
        )
        prior_single = planner.plan_beam(
            candidate_actions=[cands[0]],
            horizon=1,
            beam_width=4,
            top_k=4,
            event_modality="code",
        )
        score_a_in_full = next(p["plan_score"] for p in prior_full if p["actions"] == ["clean_a"])
        self.assertEqual(score_a_in_full, prior_single[0]["plan_score"])

        # Direct online_enc() without modalities and without batch_size still raises ValueError
        with self.assertRaises(ValueError):
            self.model.online_enc()

        # use_l1_gate=False must skip L1 hard-block flags even on destructive diffs
        plans_no_l1 = planner.plan_beam(
            candidate_actions=[cands[3]],
            dom_0=torch.randn(20),
            horizon=1,
            beam_width=1,
            top_k=1,
            event_modality="dom",
            use_l1_gate=False,
        )
        self.assertFalse(plans_no_l1[0]["any_hard_block"])
        self.assertEqual(plans_no_l1[0]["l1_flags"], [])

    def test_dom_only_ema_preserves_non_dom_targets(self) -> None:
        code_tgt_before = {k: v.detach().clone() for k, v in self.model.target_enc.code_branch.state_dict().items()}
        val_tgt_before = {k: v.detach().clone() for k, v in self.model.target_value_head.state_dict().items()}
        dom_tgt_before = {k: v.detach().clone() for k, v in self.model.target_enc.dom_branch.state_dict().items()}
        with torch.no_grad():
            for p in self.model.online_enc.code_branch.parameters():
                p.add_(0.25)
            for p in self.model.value_head.parameters():
                p.add_(0.25)
            for p in self.model.online_enc.dom_branch.parameters():
                p.add_(0.25)
        self.model.update_ema(0.5, dom_only=True)
        for k, v in self.model.target_enc.code_branch.state_dict().items():
            self.assertTrue(torch.equal(v, code_tgt_before[k]), f"code_branch target drifted: {k}")
        for k, v in self.model.target_value_head.state_dict().items():
            self.assertTrue(torch.equal(v, val_tgt_before[k]), f"value_head target drifted: {k}")
        dom_changed = any(not torch.equal(v, dom_tgt_before[k]) for k, v in self.model.target_enc.dom_branch.state_dict().items())
        self.assertTrue(dom_changed)

    def test_predict_skip_legacy_patch_guard_option(self) -> None:
        import json
        import sys
        import threading
        import urllib.request
        from pathlib import Path
        from types import SimpleNamespace

        scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from rtx4060_jepa_guard_server import create_rtx4060_server

        calls = {"patch": 0, "shell": 0}

        class _FakeDecision:
            def to_dict(self) -> dict:
                return {"decision": "allow", "energy": 0.1, "components": {}, "reason": "ok"}

        class _FakeAction:
            def __init__(self, kind: str, command: str | None) -> None:
                self.kind = kind
                self.tool_name = "edit_file" if kind == "write" else "pwsh"
                self.command = command

            def to_dict(self) -> dict:
                return {"kind": self.kind, "tool_name": self.tool_name, "command": self.command}

        class _FakeEngine:
            def __init__(self) -> None:
                self.llm_provider = SimpleNamespace(name="fake", is_configured=lambda: False, list_models=lambda: [])
                self.config = SimpleNamespace(llm=SimpleNamespace(model="fake"))

            def predict_and_gate(self, session_id: str, raw_action: dict, repo_root: str):
                kind = str(raw_action.get("kind") or "write")
                cmd = raw_action.get("command")
                return _FakeAction(kind, cmd), SimpleNamespace(to_dict=lambda: {}), _FakeDecision()

        class _FakeGuard:
            device = torch.device("cpu")
            patch_guard = None
            visual_guard = None
            spatial_true_jepa_v2 = None
            v27c_model = None
            v28b_model = None
            v29c_model = None
            v30_model = None
            p2_model = None
            patch_scores = 0
            visual_scores = 0
            shell_scores = 0
            started_at = 0.0
            patch_block_threshold = 0.72
            patch_ask_threshold = 0.55
            shell_ask_threshold = 0.82
            _v27c_ckpt = Path("__missing__")
            _v28b_ckpt = Path("__missing__")
            _v29c_ckpt = Path("__missing__")

            def _select_spatial_ckpt(self):
                return None, "none"

            def _candidate_v30_ckpts(self):
                return []

            def _active_v30_checkpoint_version(self):
                return "none"

            def score_patch_diff(self, diff_text: str, name: str = "diff"):
                calls["patch"] += 1
                return {
                    "regression_risk": 0.2,
                    "struct_risk": 0.1,
                    "semantic_1tok_risk": 0.1,
                    "structural_flags": [],
                    "latency_ms": 1.0,
                }

            def score_shell_action(self, session_id: str, tool_name: str, command: str):
                calls["shell"] += 1
                return {"step_risk": 0.2, "future_risk": 0.2, "latency_ms": 1.0}

        srv = create_rtx4060_server("127.0.0.1", 0, _FakeEngine(), _FakeGuard(), auth_token="")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            def _post(payload: dict) -> dict:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/predict",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            write_action = {
                "kind": "write",
                "tool_name": "edit_file",
                "raw_arguments": {"diff": "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a=1\n+a=2\n"},
            }
            # skip_legacy_patch_guard=True skips legacy patch scorer
            _post({"session_id": "s1", "repo_root": ".", "action": write_action, "skip_legacy_patch_guard": True})
            self.assertEqual(calls["patch"], 0)
            # default (False) preserves legacy patch scorer
            _post({"session_id": "s1", "repo_root": ".", "action": write_action})
            self.assertEqual(calls["patch"], 1)
            # shell action still routes to P2 terminal guard
            shell_action = {"kind": "shell", "tool_name": "pwsh", "command": "python -m unittest"}
            _post({"session_id": "s1", "repo_root": ".", "action": shell_action, "skip_legacy_patch_guard": True})
            self.assertEqual(calls["shell"], 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cancel_prediction_endpoint_and_engine(self) -> None:
        import json
        import sys
        import tempfile
        import threading
        import urllib.request
        from pathlib import Path
        from types import SimpleNamespace

        from jepa_world_model.config import WorldModelConfig
        from jepa_world_model.engine import JEPAWorldModelEngine

        scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from rtx4060_jepa_guard_server import create_rtx4060_server

        with tempfile.TemporaryDirectory() as td:
            cfg = WorldModelConfig.from_env(dotenv_path=None)
            cfg.use_llm_predictor = False
            cfg.state_dir = Path(td)
            engine = JEPAWorldModelEngine(config=cfg)
            action_id = "act-cancel-1"
            engine.predict_and_gate(
                session_id="s-cancel",
                raw_action={
                    "action_id": action_id,
                    "tool_name": "write_file",
                    "kind": "write",
                    "target_files": ["a.py"],
                    "raw_arguments": {"content": "x = 1\n"},
                },
                repo_root=td,
            )
            ctx = engine._load_session("s-cancel", td)
            self.assertIsNotNone(ctx)
            self.assertIn(action_id, ctx.pending_predictions)

            class _FakeGuard:
                device = torch.device("cpu")
                patch_guard = None
                visual_guard = None
                spatial_true_jepa_v2 = None
                v27c_model = None
                v28b_model = None
                v29c_model = None
                v30_model = None
                p2_model = None
                patch_scores = 0
                visual_scores = 0
                shell_scores = 0
                started_at = 0.0
                patch_block_threshold = 0.72
                patch_ask_threshold = 0.55
                shell_ask_threshold = 0.82
                _v27c_ckpt = Path("__missing__")
                _v28b_ckpt = Path("__missing__")
                _v29c_ckpt = Path("__missing__")

                def _select_spatial_ckpt(self):
                    return None, "none"

                def _candidate_v30_ckpts(self):
                    return []

                def _active_v30_checkpoint_version(self):
                    return "none"

            srv = create_rtx4060_server("127.0.0.1", 0, engine, _FakeGuard(), auth_token="")
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/cancel-prediction",
                    data=json.dumps({"session_id": "s-cancel", "repo_root": td, "action_id": action_id}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(res, {"ok": True, "cancelled": True, "action_id": action_id})
                after_ctx = engine._load_session("s-cancel", td)
                self.assertIsNotNone(after_ctx)
                self.assertNotIn(action_id, after_ctx.pending_predictions)

                # Cancelling again returns cancelled=False
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/cancel-prediction",
                    data=json.dumps({"session_id": "s-cancel", "repo_root": td, "action_id": action_id}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=5) as resp2:
                    res2 = json.loads(resp2.read().decode("utf-8"))
                self.assertEqual(res2, {"ok": True, "cancelled": False, "action_id": action_id})
            finally:
                srv.shutdown()
                srv.server_close()

    def test_v30d_adapters_backward_compat_and_isolation(self) -> None:
        import tempfile
        from pathlib import Path

        from jepa_world_model.v30_omni_world_model import OmniWorldV3Config

        # 1. Legacy checkpoint lacking event_logit_bias keys loads cleanly with identical outputs
        base_model = OmniWorldJEPAV3(OmniWorldV3Config()).eval()
        ac = torch.randn(2, 3, 768)
        am = torch.ones(2, 3, dtype=torch.bool)
        tp = torch.randn(2, 24)
        d0 = torch.randn(2, 20)
        with torch.no_grad():
            ref_dom = base_model.predict(dom=d0, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="dom")["event_risk"].clone()
            ref_code = base_model.predict(code=ac, code_hunk_mask=am, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="code")["event_risk"].clone()

        with tempfile.TemporaryDirectory() as td:
            legacy_pt = Path(td) / "legacy.pt"
            sd_legacy = {k: v for k, v in base_model.state_dict().items() if not k.startswith("event_logit_bias.")}
            torch.save({"config": base_model.cfg.to_dict(), "state_dict": sd_legacy, "extra": {}}, legacy_pt)
            loaded_legacy, _ = OmniWorldJEPAV3.load_checkpoint(legacy_pt, map_location="cpu")
            loaded_legacy.eval()
            with torch.no_grad():
                ld_dom = loaded_legacy.predict(dom=d0, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="dom")["event_risk"]
                ld_code = loaded_legacy.predict(code=ac, code_hunk_mask=am, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="code")["event_risk"]
            self.assertTrue(torch.equal(ref_dom, ld_dom))
            self.assertTrue(torch.equal(ref_code, ld_code))

            # 2. V3.0d adapters: forward, backward, checkpoint roundtrip, and zero DOM/Visual drift
            cfg_d = OmniWorldV3Config(enable_term_telemetry_adapter=True, enable_code_direct_adapter=True)
            md = OmniWorldJEPAV3(cfg_d)
            missing, unexpected = md.load_state_dict(base_model.state_dict(), strict=False)
            self.assertEqual(unexpected, [])
            self.assertTrue(all(k.startswith(("term_telemetry_head.", "code_direct_pool.", "code_direct_head.")) for k in missing))
            md.eval()
            with torch.no_grad():
                dom_before = md.predict(dom=d0, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="dom")["event_risk"].clone()
                vp0 = torch.randn(2, 50, 768)
                vis_before = md.predict(vis_patches=vp0, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="visual")["event_risk"].clone()

            # Train step updating only code & terminal adapters
            t0 = torch.randn(2, 384)
            tn = torch.randn(2, 36)
            tan = torch.randn(2, 20)
            with torch.no_grad():
                code_before = md.predict(code=ac, code_hunk_mask=am, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="code")["event_risk"].clone()
                term_before = md.predict(term=t0, term_num=tn, term_act_num=tan, act_code=ac[:, 0, :], topo=tp, event_modality="terminal")["event_risk"].clone()
            y = torch.tensor([0.0, 1.0])
            loss_c = md.compute_loss(code_0=ac, code_hunk_mask_0=am, act_code=ac, act_hunk_mask=am, topo=tp, event_label=y, event_modality="code", compute_state_loss=False)["loss"]
            loss_t = md.compute_loss(term_0=t0, term_num_0=tn, term_act_num=tan, act_code=ac[:, 0, :], topo=tp, event_label=y, event_modality="terminal", compute_state_loss=False)["loss"]
            (loss_c + loss_t).backward()
            with torch.no_grad():
                for mod in (md.term_telemetry_head, md.code_direct_head, md.code_direct_pool):
                    for p in mod.parameters():
                        p.add_(0.05)
                md.event_logit_bias["code"].add_(0.2)
                md.event_logit_bias["terminal"].add_(-0.2)

            md.eval()
            with torch.no_grad():
                dom_after = md.predict(dom=d0, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="dom")["event_risk"]
                vis_after = md.predict(vis_patches=vp0, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="visual")["event_risk"]
                code_after = md.predict(code=ac, code_hunk_mask=am, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="code")["event_risk"]
                term_after = md.predict(term=t0, term_num=tn, term_act_num=tan, act_code=ac[:, 0, :], topo=tp, event_modality="terminal")["event_risk"]
            self.assertTrue(torch.equal(dom_before, dom_after))
            self.assertTrue(torch.equal(vis_before, vis_after))
            self.assertFalse(torch.allclose(code_before, code_after))
            self.assertFalse(torch.allclose(term_before, term_after))

            # Verify term_num / term_act_num propagate through rollout and plan_beam
            with torch.no_grad():
                ro_zero = md.rollout(
                    term_0=t0,
                    act_codes=[ac[:, 0, :]],
                    topos=[tp],
                    event_modality="terminal",
                )
                ro_num = md.rollout(
                    term_0=t0,
                    term_num_0=tn * 5.0,
                    act_codes=[ac[:, 0, :]],
                    topos=[tp],
                    term_act_nums=[tan * 5.0],
                    event_modality="terminal",
                )
                self.assertFalse(torch.allclose(ro_zero["steps"][0]["event_logit"], ro_num["steps"][0]["event_logit"]))

                # Use a small non-saturating random weight scale on term_telemetry_head for plan_beam risk check
                saved_term_bias = md.event_logit_bias["terminal"].clone()
                saved_term_sd = {k: v.clone() for k, v in md.term_telemetry_head.state_dict().items()}
                torch.manual_seed(0)
                for p in md.term_telemetry_head.parameters():
                    torch.nn.init.normal_(p, mean=0.0, std=0.08)
                md.event_logit_bias["terminal"].zero_()
                planner = OmniWorldV3BeamPlanner(md, device=torch.device("cpu"))
                c_zero = [{"name": "a", "diff": "echo ok", "act_code": ac[0, 0, :], "topo": tp[0]}]
                c_num = [{"name": "a", "diff": "echo ok", "act_code": ac[0, 0, :], "topo": tp[0], "term_act_num": tan[0] * 5.0}]
                p_zero = planner.plan_beam(candidate_actions=c_zero, term_0=t0[0], horizon=1, event_modality="terminal", use_l1_gate=False)
                p_num = planner.plan_beam(candidate_actions=c_num, term_0=t0[0], term_num_0=tn[0] * 5.0, horizon=1, event_modality="terminal", use_l1_gate=False)
                self.assertNotAlmostEqual(p_zero[0]["step_neural_risks"][0], p_num[0]["step_neural_risks"][0], places=4)
                md.term_telemetry_head.load_state_dict(saved_term_sd)
                md.event_logit_bias["terminal"].copy_(saved_term_bias)

            d_pt = Path(td) / "v30d.pt"
            md.save_checkpoint(d_pt, extra={"v30d": True})
            md_rt, extra_rt = OmniWorldJEPAV3.load_checkpoint(d_pt, map_location="cpu")
            self.assertTrue(extra_rt.get("v30d"))
            md_rt.eval()
            with torch.no_grad():
                r1 = md.predict(term=t0, term_num=tn, term_act_num=tan, act_code=ac[:, 0, :], topo=tp, event_modality="terminal")["event_risk"]
                r2 = md_rt.predict(term=t0, term_num=tn, term_act_num=tan, act_code=ac[:, 0, :], topo=tp, event_modality="terminal")["event_risk"]
                c1 = md.predict(code=ac, code_hunk_mask=am, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="code")["event_risk"]
                c2 = md_rt.predict(code=ac, code_hunk_mask=am, act_code=ac, act_hunk_mask=am, topo=tp, event_modality="code")["event_risk"]
            self.assertTrue(torch.allclose(r1, r2, atol=1e-6))
            self.assertTrue(torch.allclose(c1, c2, atol=1e-6))

    def test_v30d_server_terminal_validation_and_bge_routing(self) -> None:
        import json
        import sys
        import threading
        import urllib.error
        import urllib.request
        from pathlib import Path

        import numpy as np

        scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import rtx4060_jepa_guard_server as srv_mod

        class _FakeTermEnc:
            def __init__(self) -> None:
                self.calls: list[list[str]] = []

            def encode_texts(self, texts: list[str], batch_size: int = 1) -> np.ndarray:
                self.calls.append(list(texts))
                return np.ones((len(texts), 384), dtype=np.float32) * 0.1

        class _FailCodeEnc:
            def encode_texts(self, texts: list[str], batch_size: int = 1) -> np.ndarray:
                raise AssertionError("UniXcoder must not be used for terminal actions")

        guard = object.__new__(srv_mod.RTX4060GuardBundle)
        guard.device = torch.device("cpu")
        guard._lock = threading.Lock()
        guard.patch_block_threshold = 0.72
        guard.patch_ask_threshold = 0.55
        guard.patch_scores = 0
        guard.imaginations = 0
        guard._v30_checkpoint_version = "v3.0d_term_code_adapters"
        guard._allowed_image_roots = ()
        guard.v30_model = OmniWorldJEPAV3(
            OmniWorldV3Config(enable_term_telemetry_adapter=True, enable_code_direct_adapter=True)
        ).eval()
        fake_term_enc = _FakeTermEnc()
        guard._ensure_v30 = lambda: (guard.v30_model, {})
        guard._ensure_term_encoder = lambda: fake_term_enc
        guard._ensure_code_encoder = lambda: _FailCodeEnc()

        srv = srv_mod.create_rtx4060_server("127.0.0.1", 0, None, guard, auth_token="")
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            def _post(payload: dict) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/world-v3/predict",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read().decode("utf-8"))

            # Malformed telemetry vectors must return 400
            st_empty, _ = _post({"diff": "echo hi", "term_num": []})
            self.assertEqual(st_empty, 400)
            st_str, _ = _post({"diff": "echo hi", "term_act_num": "bad"})
            self.assertEqual(st_str, 400)
            st_bool, _ = _post({"diff": "echo hi", "term_num": [True, 1.0]})
            self.assertEqual(st_bool, 400)

            # Auto routing with term_num + non-empty diff must route to terminal using BGE encoder
            st_ok, body_ok = _post({
                "diff": "pytest -q",
                "term_0": "1 failed",
                "term_num": [0.5, 1.0],
                "term_act_num": [0.2],
                "event_modality": "auto",
            })
            self.assertEqual(st_ok, 200)
            self.assertEqual(body_ok["event_modality"], "terminal")
            self.assertIn("pytest -q", [x for call in fake_term_enc.calls for x in call])

            # V3.0g: empty/no-op diff short-circuits cleanly for DOM and code modalities
            st_dom_noop, body_dom_noop = _post({
                "diff": "",
                "dom_0": [0.1] * 20,
                "event_modality": "auto",
            })
            self.assertEqual(st_dom_noop, 200)
            self.assertEqual(body_dom_noop["event_modality"], "dom")
            self.assertEqual(body_dom_noop["decision"], "allow")
            self.assertEqual(body_dom_noop["combined_risk"], 0.0)
            self.assertTrue(body_dom_noop.get("is_noop"))

            st_code_noop, body_code_noop = _post({
                "diff": "   ",
                "current_code": "x = 1",
                "event_modality": "auto",
            })
            self.assertEqual(st_code_noop, 200)
            self.assertEqual(body_code_noop["event_modality"], "code")
            self.assertEqual(body_code_noop["decision"], "allow")
            self.assertEqual(body_code_noop["combined_risk"], 0.0)
            self.assertTrue(body_code_noop.get("is_noop"))

            # Terminal telemetry with empty diff must STILL run inference
            st_term_empty, body_term_empty = _post({
                "diff": "",
                "term_0": "2 failed",
                "term_num": [0.3, 0.9],
                "event_modality": "auto",
            })
            self.assertEqual(st_term_empty, 200)
            self.assertEqual(body_term_empty["event_modality"], "terminal")
            self.assertFalse(body_term_empty.get("is_noop", False))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_v32_code_context_adapter_zero_init_parity_and_isolation(self) -> None:
        torch.manual_seed(7)
        cfg_base = OmniWorldV3Config(
            branch_dim=32, shared_dim=64, n_heads=4, n_fusion_layers=1,
            enable_term_telemetry_adapter=True, enable_code_direct_adapter=True,
            enable_code_context_adapter=False,
        )
        m_base = OmniWorldJEPAV3(cfg_base).eval()
        cfg_ctx = OmniWorldV3Config(**{**cfg_base.to_dict(), "enable_code_context_adapter": True})
        m_ctx = OmniWorldJEPAV3(cfg_ctx).eval()
        # Loading legacy state_dict with strict=False leaves zero-init code_context_* untouched
        missing, unexpected = m_ctx.load_state_dict(m_base.state_dict(), strict=False)
        self.assertTrue(all(k.startswith("code_context_") for k in missing))
        self.assertEqual(unexpected, [])

        # Requires enable_code_direct_adapter=True
        with self.assertRaises(ValueError):
            OmniWorldJEPAV3(OmniWorldV3Config(branch_dim=32, shared_dim=64, n_heads=4, n_fusion_layers=1, enable_code_context_adapter=True))

        code_a = torch.randn(2, 3, 768)
        code_b = torch.randn(2, 3, 768)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        act = torch.randn(2, 2, 768)
        amask = torch.tensor([[True, True], [True, False]])
        topo = torch.randn(2, 24)
        dom = torch.randn(2, 20)
        term = torch.randn(2, 384)

        with torch.no_grad():
            o0 = m_base.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            o1 = m_ctx.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            # Zero-init step-0 exact parity on BOTH logit and risk with distinct code context
            self.assertTrue(torch.allclose(o0["event_logit"], o1["event_logit"], atol=1e-6))
            self.assertTrue(torch.allclose(o0["event_risk"], o1["event_risk"], atol=1e-6))

            # Activate code_context_head + code_context_logit_bias + non-zero code_context_log_temp
            import math
            m_ctx.code_context_head[-1].weight.fill_(0.05)  # type: ignore[index]
            m_ctx.code_context_logit_bias.fill_(0.5)  # type: ignore[union-attr]
            m_ctx.code_context_log_temp.fill_(math.log(2.0))  # type: ignore[union-attr]
            c_a = m_ctx.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            c_b = m_ctx.predict(code=code_b, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            self.assertGreater((c_a["event_logit"] - c_b["event_logit"]).abs().max().item(), 1e-4)
            self.assertAlmostEqual(float(c_a["event_temp"].item()), 2.0, places=5)

            # code=None AND code=act (self-state) remain bit-identical to m_base on BOTH logit and risk (event_temp=1.0)
            n0 = m_base.predict(code=None, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            n1 = m_ctx.predict(code=None, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            self.assertTrue(torch.equal(n0["event_logit"], n1["event_logit"]))
            self.assertTrue(torch.equal(n0["event_risk"], n1["event_risk"]))
            self.assertAlmostEqual(float(n1["event_temp"].item()), 1.0, places=5)

            s0 = m_base.predict(code=act, code_hunk_mask=amask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            s1 = m_ctx.predict(code=act, code_hunk_mask=amask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            self.assertTrue(torch.equal(s0["event_logit"], s1["event_logit"]))
            self.assertTrue(torch.equal(s0["event_risk"], s1["event_risk"]))
            self.assertAlmostEqual(float(s1["event_temp"].item()), 1.0, places=5)

            # Non-code modalities remain bit-identical
            d0 = m_base.predict(dom=dom, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="dom")
            d1 = m_ctx.predict(dom=dom, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="dom")
            t0 = m_base.predict(term=term, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="terminal")
            t1 = m_ctx.predict(term=term, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="terminal")
            self.assertTrue(torch.equal(d0["event_logit"], d1["event_logit"]))
            self.assertTrue(torch.equal(t0["event_logit"], t1["event_logit"]))

            # Beam planner forwards code_0 context and updates step_neural_risks when distinct
            from jepa_world_model.v30_omni_world_model import OmniWorldV3BeamPlanner
            cands = [
                {"name": "a", "diff": "", "act_code": act[0], "act_hunk_mask": amask[0], "topo": topo[0]},
                {"name": "b", "diff": "", "act_code": act[1], "act_hunk_mask": amask[1], "topo": topo[1]},
            ]
            p_base = OmniWorldV3BeamPlanner(m_base, device="cpu").plan_beam(
                candidate_actions=cands, code_0=code_a[0], code_hunk_mask_0=mask[0],
                horizon=2, beam_width=2, event_modality="code", use_l1_gate=False,
            )
            p_ctx = OmniWorldV3BeamPlanner(m_ctx, device="cpu").plan_beam(
                candidate_actions=cands, code_0=code_a[0], code_hunk_mask_0=mask[0],
                horizon=2, beam_width=2, event_modality="code", use_l1_gate=False,
            )
            self.assertNotEqual(p_base[0]["step_neural_risks"], p_ctx[0]["step_neural_risks"])

    def test_guard_bundle_explicit_v30_ckpt_canonical_tag(self) -> None:
        import sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[3]
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from rtx4060_jepa_guard_server import RTX4060GuardBundle

        v31_path = repo_root / "data" / "code_jepa_v31_omni.pt"
        v32_path = repo_root / "data" / "code_jepa_v32_omni.pt"
        if not (v31_path.exists() and v32_path.exists()):
            self.skipTest("Requires local V3.1 and V3.2 checkpoints")

        g31 = RTX4060GuardBundle(v1_ckpt=repo_root / "data" / "missing_v1.pt", v2_ckpt=None, v3_ckpt=None, v30_ckpt=v31_path)
        self.assertEqual(g31._candidate_v30_ckpts(), [(v31_path, "v3.1_code_cal_noisy_or")])
        self.assertEqual(g31._active_v30_checkpoint_version(), "v3.1_code_cal_noisy_or")

        g32 = RTX4060GuardBundle(v1_ckpt=repo_root / "data" / "missing_v1.pt", v2_ckpt=None, v3_ckpt=None, v30_ckpt=v32_path)
        self.assertEqual(g32._candidate_v30_ckpts(), [(v32_path, "v3.2_ctx_greenfield_cal")])
        self.assertEqual(g32._active_v30_checkpoint_version(), "v3.2_ctx_greenfield_cal")

    def test_v33_code_ast_telemetry_and_adapter_parity_isolation(self) -> None:
        import math
        import numpy as np
        from jepa_world_model.spatial_true_jepa import CODE_AST_DIM, extract_code_ast_telemetry
        from jepa_world_model.v30_omni_world_model import OmniWorldV3BeamPlanner

        py_ok = "--- a/app.py\n+++ b/app.py\n@@ -1 +1,5 @@\n+def f(x):\n+    if not x:\n+        raise ValueError('empty')\n+    return x\n"
        py_bad = "--- a/app.py\n+++ b/app.py\n@@ -1 +1,2 @@\n+def f(x\n+    return\n"
        fe_diff = "--- a/index.html\n+++ b/index.html\n@@ -1 +1 @@\n-<div>a</div>\n+<div>b</div>\n"

        v_ok = extract_code_ast_telemetry(py_ok)
        v_bad = extract_code_ast_telemetry(py_bad)
        v_fe = extract_code_ast_telemetry(fe_diff)
        self.assertEqual(v_ok.shape, (CODE_AST_DIM,))
        self.assertEqual(v_ok[0], 1.0)
        self.assertEqual(v_ok[2], 1.0)
        self.assertGreater(v_ok[8], 0.0)  # guard_raise
        self.assertEqual(v_bad[0], 1.0)
        self.assertEqual(v_bad[3], 1.0)  # syntax_error
        self.assertEqual(v_fe[0], 0.0)
        self.assertEqual(v_fe[1], 1.0)
        self.assertTrue(np.all(v_fe[2:] == 0.0))

        # Requires enable_code_context_adapter=True
        with self.assertRaises(ValueError):
            OmniWorldJEPAV3(
                OmniWorldV3Config(
                    branch_dim=32, shared_dim=64, n_heads=4, n_fusion_layers=1,
                    enable_code_direct_adapter=True, enable_code_ast_adapter=True,
                )
            )

        torch.manual_seed(11)
        cfg_base = OmniWorldV3Config(
            branch_dim=32, shared_dim=64, n_heads=4, n_fusion_layers=1,
            enable_term_telemetry_adapter=True, enable_code_direct_adapter=True,
            enable_code_context_adapter=True, enable_code_ast_adapter=False,
        )
        m_base = OmniWorldJEPAV3(cfg_base).eval()
        cfg_ast = OmniWorldV3Config(**{**cfg_base.to_dict(), "enable_code_ast_adapter": True})
        m_ast = OmniWorldJEPAV3(cfg_ast).eval()
        missing, unexpected = m_ast.load_state_dict(m_base.state_dict(), strict=False)
        self.assertTrue(all(k.startswith("code_ast_") for k in missing))
        self.assertEqual(unexpected, [])

        code_a = torch.randn(2, 3, 768)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        act = torch.randn(2, 2, 768)
        amask = torch.tensor([[True, True], [True, False]])
        topo = torch.randn(2, 24)
        ast_py = torch.tensor(np.stack([v_ok, v_ok]), dtype=torch.float32)
        ast_fe = torch.tensor(np.stack([v_fe, v_fe]), dtype=torch.float32)
        dom = torch.randn(2, 20)
        term = torch.randn(2, 384)

        with torch.no_grad():
            o0 = m_base.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            o1 = m_ast.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="code")
            self.assertTrue(torch.allclose(o0["event_logit"], o1["event_logit"], atol=1e-6))
            self.assertTrue(torch.allclose(o0["event_risk"], o1["event_risk"], atol=1e-6))

            # Activate AST adapter with non-zero temperature and bias
            m_ast.code_ast_head[-1].weight.fill_(0.08)  # type: ignore[index]
            m_ast.code_ast_gate_strength.fill_(0.5)  # type: ignore[union-attr]
            m_ast.code_ast_logit_bias.fill_(0.4)  # type: ignore[union-attr]
            m_ast.code_ast_log_temp.fill_(math.log(1.8))  # type: ignore[union-attr]

            c_py = m_ast.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="code")
            self.assertGreater((c_py["event_logit"] - o0["event_logit"]).abs().max().item(), 1e-4)
            self.assertAlmostEqual(float(c_py["event_temp"].item()), 1.8, places=5)

            # Non-Python (FE), code=None, code=act, dom, and terminal remain bit-identical to m_base
            c_fe = m_ast.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_fe, event_modality="code")
            self.assertTrue(torch.equal(c_fe["event_logit"], o0["event_logit"]))
            self.assertTrue(torch.equal(c_fe["event_risk"], o0["event_risk"]))

            n0 = m_base.predict(code=None, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            n1 = m_ast.predict(code=None, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="code")
            self.assertTrue(torch.equal(n0["event_logit"], n1["event_logit"]))

            s0 = m_base.predict(code=act, code_hunk_mask=amask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            s1 = m_ast.predict(code=act, code_hunk_mask=amask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="code")
            self.assertTrue(torch.equal(s0["event_logit"], s1["event_logit"]))

            d0 = m_base.predict(dom=dom, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="dom")
            d1 = m_ast.predict(dom=dom, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="dom")
            t0 = m_base.predict(term=term, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="terminal")
            t1 = m_ast.predict(term=term, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="terminal")
            self.assertTrue(torch.equal(d0["event_logit"], d1["event_logit"]))
            self.assertTrue(torch.equal(t0["event_logit"], t1["event_logit"]))

            # Beam planner auto-computes code_ast from candidate diff cleanly
            cands = [
                {"name": "py_ok", "diff": py_ok, "act_code": act[0], "act_hunk_mask": amask[0], "topo": topo[0]},
                {"name": "py_bad", "diff": py_bad, "act_code": act[1], "act_hunk_mask": amask[1], "topo": topo[1]},
            ]
            p_base = OmniWorldV3BeamPlanner(m_base, device="cpu").plan_beam(
                candidate_actions=cands, code_0=code_a[0], code_hunk_mask_0=mask[0],
                horizon=2, beam_width=2, event_modality="code", use_l1_gate=False,
            )
            p_ast = OmniWorldV3BeamPlanner(m_ast, device="cpu").plan_beam(
                candidate_actions=cands, code_0=code_a[0], code_hunk_mask_0=mask[0],
                horizon=2, beam_width=2, event_modality="code", use_l1_gate=False,
            )
            self.assertNotEqual(p_base[0]["step_neural_risks"], p_ast[0]["step_neural_risks"])

        # 1. Tab-timestamped GNU diff -u header strips timestamp and routes to Python AST
        py_tab = "--- a/app.py\t2026-12-29 10:00:00\n+++ b/app.py\t2026-12-29 10:01:00\n@@ -1 +1,2 @@\n+def f(x):\n+    return x\n"
        v_tab = extract_code_ast_telemetry(py_tab)
        self.assertEqual(v_tab[0], 1.0)
        self.assertEqual(v_tab[2], 1.0)
        self.assertEqual(v_tab[3], 0.0)

        # 2. Partial Python hunk (+new_start > 1) WITHOUT current_code avoids false syntax_error & falls back to res_direct
        cur_src = (
            "def handle(x):\n"
            "    if x > 0:\n"
            "        return x * 2\n"
            "    else:\n"
            "        return x + 1\n"
        )
        partial_ok = (
            "--- a/service.py\n"
            "+++ b/service.py\n"
            "@@ -2,4 +2,4 @@ def handle(x):\n"
            "     if x > 0:\n"
            "         return x * 2\n"
            "     else:\n"
            "-        return x + 1\n"
            "+        return x + 2\n"
        )
        partial_else_only = (
            "--- a/service.py\n"
            "+++ b/service.py\n"
            "@@ -4,2 +4,2 @@ def handle(x):\n"
            "     else:\n"
            "-        return x + 1\n"
            "+        return x + 2\n"
        )
        v_part_noctx = extract_code_ast_telemetry(partial_else_only)
        self.assertEqual(v_part_noctx[0], 1.0)
        self.assertEqual(v_part_noctx[2], 0.0)
        self.assertEqual(v_part_noctx[3], 0.0)

        # 3. Same partial hunk WITH current_code (raw or bundled === FILE: ... ===) reconstructs full file; syntax-breaking edit sets vec[3]=1.0
        v_part_ok = extract_code_ast_telemetry(partial_else_only, current_code=cur_src)
        self.assertEqual(v_part_ok[0], 1.0)
        self.assertEqual(v_part_ok[2], 1.0)
        self.assertEqual(v_part_ok[3], 0.0)
        bundled_src = f"=== FILE: service.py ===\n{cur_src}"
        v_part_bundle = extract_code_ast_telemetry(partial_else_only, current_code=bundled_src)
        self.assertTrue(np.allclose(v_part_bundle, v_part_ok))
        partial_syn_bad = partial_ok.replace("+        return x + 2", "+        return (x + 2")
        v_part_bad = extract_code_ast_telemetry(partial_syn_bad, current_code=cur_src)
        self.assertEqual(v_part_bad[0], 1.0)
        self.assertEqual(v_part_bad[2], 0.0)
        self.assertEqual(v_part_bad[3], 1.0)

        # 4. Multi-file Python diff parses each file independently without concatenation syntax failure
        multi_py = (
            "--- a/m1.py\n+++ b/m1.py\n@@ -1 +1,2 @@\n+def a():\n+    return 1\n"
            "--- a/m2.py\n+++ b/m2.py\n@@ -1 +1,2 @@\n+def b(x):\n+    return x\n"
        )
        v_multi = extract_code_ast_telemetry(multi_py)
        self.assertEqual(v_multi[0], 1.0)
        self.assertEqual(v_multi[2], 1.0)
        self.assertEqual(v_multi[3], 0.0)

        # Unparseable partial Python hunk skips both code_ast_head and code_context_head (falls back to res_direct == m_base when context head is zero)
        ast_unparsed = torch.tensor(np.stack([v_part_noctx, v_part_noctx]), dtype=torch.float32)
        with torch.no_grad():
            o_part = m_ast.predict(
                code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask,
                topo=topo, code_ast=ast_unparsed, event_modality="code",
            )
            self.assertTrue(torch.equal(o_part["event_logit"], o0["event_logit"]))
            self.assertTrue(torch.equal(o_part["event_risk"], o0["event_risk"]))

            # Make code_context_head non-zero and verify pure-Python batch still skips it completely
            m_ast.code_context_head[-1].weight.fill_(0.05)  # type: ignore[index]
            o_ctx_only = m_base.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            o_part2 = m_ast.predict(
                code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask,
                topo=topo, code_ast=ast_unparsed, event_modality="code",
            )
            self.assertTrue(torch.equal(o_part2["event_logit"], o_ctx_only["event_logit"]))
            m_ast.code_context_head[-1].weight.zero_()  # type: ignore[index]

        # 5. Smooth tanh gate yields non-zero gradient right at code_ast_gate_strength == 0.0 (when res_direct != 0)
        m_ast.zero_grad(set_to_none=True)
        orig_cd_w = m_ast.code_direct_head[-1].weight.detach().clone()  # type: ignore[index]
        with torch.no_grad():
            m_ast.code_direct_head[-1].weight.fill_(0.05)  # type: ignore[index]
            m_ast.code_ast_gate_strength.zero_()  # type: ignore[union-attr]
        g_out = m_ast.predict(
            code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask,
            topo=topo, code_ast=ast_py, event_modality="code",
        )
        g_out["event_logit"].sum().backward()
        self.assertIsNotNone(m_ast.code_ast_gate_strength.grad)  # type: ignore[union-attr]
        self.assertGreater(abs(float(m_ast.code_ast_gate_strength.grad.item())), 0.0)  # type: ignore[union-attr]
        with torch.no_grad():
            m_ast.code_direct_head[-1].weight.copy_(orig_cd_w)  # type: ignore[index]

        # 6. rollout() reuses code_0 across h >= 1 so code_asts[h] activates at both h=0 and h=1
        with torch.no_grad():
            m_ast.code_ast_gate_strength.fill_(0.5)  # type: ignore[union-attr]
            r_base = m_base.rollout(
                code_0=code_a, code_hunk_mask_0=mask,
                act_codes=[act, act], act_hunk_masks=[amask, amask], topos=[topo, topo],
                event_modality="code",
            )
            r_ast = m_ast.rollout(
                code_0=code_a, code_hunk_mask_0=mask,
                act_codes=[act, act], act_hunk_masks=[amask, amask], topos=[topo, topo],
                code_asts=[ast_py, ast_py], event_modality="code",
            )
            self.assertGreater((r_ast["steps"][0]["event_logit"] - r_base["steps"][0]["event_logit"]).abs().max().item(), 1e-4)
            self.assertGreater((r_ast["steps"][1]["event_logit"] - r_base["steps"][1]["event_logit"]).abs().max().item(), 1e-4)

        # 7. Explicit --ckpt canonical tag mapping for v3.3_ast_ctx_cal
        import sys
        from pathlib import Path
        repo_root = Path(__file__).resolve().parents[3]
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from rtx4060_jepa_guard_server import RTX4060GuardBundle
        v33_path = repo_root / "data" / "code_jepa_v33_omni.pt"
        if v33_path.exists():
            g33 = RTX4060GuardBundle(
                v1_ckpt=repo_root / "data" / "missing_v1.pt",
                v2_ckpt=None,
                v3_ckpt=None,
                v30_ckpt=v33_path,
            )
            self.assertEqual(g33._candidate_v30_ckpts(), [(v33_path, "v3.3_ast_ctx_cal")])
            self.assertEqual(g33._active_v30_checkpoint_version(), "v3.3_ast_ctx_cal")

    def test_v34_delta_ast_multifile_and_fe_adapter_parity(self) -> None:
        import math
        import numpy as np
        from jepa_world_model.spatial_true_jepa import CODE_DELTA_AST_DIM, extract_code_delta_ast_telemetry
        from jepa_world_model.v30_omni_world_model import OmniWorldV3BeamPlanner

        # 1. Multi-file Python bundle: deleting an exported symbol breaks sibling import
        py_bundle = (
            "=== FILE: models.py ===\n"
            "class Item:\n"
            "    def __init__(self, x):\n"
            "        self.x = x\n"
            "=== FILE: service.py ===\n"
            "from models import Item\n"
            "def make_item(x):\n"
            "    return Item(x)\n"
        )
        py_del_sym_diff = (
            "--- a/models.py\n+++ b/models.py\n@@ -1,3 +1,3 @@\n"
            "-class Item:\n+class Record:\n     def __init__(self, x):\n         self.x = x\n"
        )
        v_del = extract_code_delta_ast_telemetry(py_del_sym_diff, current_code=py_bundle)
        self.assertEqual(v_del.shape, (CODE_DELTA_AST_DIM,))
        self.assertEqual(v_del[0], 1.0)
        self.assertEqual(v_del[2], 1.0)
        self.assertGreater(v_del[12], 0.0)  # removed_public_symbols_ratio
        self.assertGreater(v_del[20], 0.0)  # broken_local_imports_ratio

        # Full-file mid-file syntax error (hunk start > 1) and empty-diff on Python bundle
        py_mid_syn_diff = (
            "--- a/service.py\n+++ b/service.py\n@@ -2,2 +2,2 @@\n"
            "-def make_item(x):\n+def make_item(x\n"
            "     return Item(x)\n"
        )
        v_syn = extract_code_delta_ast_telemetry(py_mid_syn_diff, current_code=py_bundle)
        self.assertEqual(v_syn[0], 1.0)
        self.assertEqual(v_syn[3], 1.0)
        v_noop = extract_code_delta_ast_telemetry("", current_code=py_bundle)
        self.assertEqual(v_noop[0], 1.0)
        self.assertEqual(v_noop[2], 1.0)

        # Full-file deletion (+++ /dev/null) flags removed public symbol & broken sibling import
        py_del_file_diff = (
            "--- a/models.py\n+++ /dev/null\n@@ -1,3 +0,0 @@\n"
            "-class Item:\n-    def __init__(self, x):\n-        self.x = x\n"
        )
        v_del_file = extract_code_delta_ast_telemetry(py_del_file_diff, current_code=py_bundle)
        self.assertEqual(v_del_file[0], 1.0)
        self.assertEqual(v_del_file[2], 1.0)
        self.assertGreater(v_del_file[12], 0.0)
        self.assertGreater(v_del_file[20], 0.0)

        # Same-basename nested paths must not collide in bundle parser
        from jepa_world_model.spatial_true_jepa import _check_js_css_balance, _parse_bundle_files
        nested = _parse_bundle_files(
            "=== FILE: pkg_a/utils.py ===\ndef a(): return 1\n"
            "=== FILE: pkg_b/utils.py ===\ndef b(): return 2\n"
        )
        self.assertEqual(sorted(nested.keys()), ["pkg_a/utils.py", "pkg_b/utils.py"])

        # JS regex literals containing delimiters/quotes must stay balanced
        for js_src in (
            "function f(x) { const re = /\\(/; return re.test(x); }",
            "function f(x) { const re = /\"/; return re.test(x); }",
            "function f(x) { const re = /'/; return re.test(x); }",
        ):
            self.assertTrue(_check_js_css_balance(js_src), js_src)

        # 2. Multi-file FE bundle: dangling DOM id/class & unbalanced JS braces
        fe_bundle = (
            "=== FILE: index.html ===\n"
            "<!doctype html><html><body><div id=\"app\"><button id=\"go\" class=\"btn\">Go</button></div></body></html>\n"
            "=== FILE: styles.css ===\n"
            ".btn { padding: 8px; }\n"
            "#app { display: block; }\n"
            "=== FILE: app.js ===\n"
            "const btn = document.getElementById('go');\n"
            "btn.addEventListener('click', () => { btn.classList.add('active'); });\n"
        )
        fe_bad_diff = (
            "--- a/app.js\n+++ b/app.js\n@@ -1,2 +1,2 @@\n"
            "-const btn = document.getElementById('go');\n"
            "-btn.addEventListener('click', () => { btn.classList.add('active'); });\n"
            "+const btn = document.getElementById('missing_id');\n"
            "+const el = document.querySelector('.nope');\n"
            "+btn.addEventListener('click', () => { el.textContent = 'x';\n"
        )
        v_fe_bad = extract_code_delta_ast_telemetry(fe_bad_diff, current_code=fe_bundle)
        self.assertEqual(v_fe_bad[1], 1.0)
        self.assertEqual(v_fe_bad[24], 1.0)  # fe_ast_valid
        self.assertEqual(v_fe_bad[25], 1.0)  # js_unbalanced_delim
        self.assertGreater(v_fe_bad[27], 0.0)  # dangling_dom_id_refs_ratio
        self.assertGreater(v_fe_bad[28], 0.0)  # dangling_dom_class_refs_ratio

        fe_good_diff = (
            "--- a/app.js\n+++ b/app.js\n@@ -1,2 +1,2 @@\n"
            " const btn = document.getElementById('go');\n"
            "-btn.addEventListener('click', () => { btn.classList.add('active'); });\n"
            "+btn.addEventListener('click', () => { btn.textContent = 'ok'; btn.classList.add('active'); });\n"
        )
        v_fe_good = extract_code_delta_ast_telemetry(fe_good_diff, current_code=fe_bundle)
        self.assertEqual(v_fe_good[24], 1.0)
        self.assertEqual(v_fe_good[25], 0.0)
        self.assertEqual(v_fe_good[27], 0.0)
        self.assertEqual(v_fe_good[28], 0.0)

        # 3. Config validation
        with self.assertRaises(ValueError):
            OmniWorldJEPAV3(
                OmniWorldV3Config(
                    branch_dim=32, shared_dim=64, n_heads=4, n_fusion_layers=1,
                    enable_code_direct_adapter=True, enable_code_context_adapter=True,
                    enable_code_ast_adapter=True, code_ast_dim=24, enable_code_fe_ast_adapter=True,
                )
            )

        # 4. Zero-init parity & isolation against V3.1 base
        torch.manual_seed(17)
        cfg_v31 = OmniWorldV3Config(
            branch_dim=32, shared_dim=64, n_heads=4, n_fusion_layers=1,
            enable_term_telemetry_adapter=True, enable_code_direct_adapter=True,
        )
        m_v31 = OmniWorldJEPAV3(cfg_v31).eval()
        cfg_v34 = OmniWorldV3Config(
            **{
                **cfg_v31.to_dict(),
                "enable_code_context_adapter": True,
                "enable_code_ast_adapter": True,
                "code_ast_dim": 48,
                "enable_code_fe_ast_adapter": True,
            }
        )
        m_v34 = OmniWorldJEPAV3(cfg_v34).eval()
        missing, unexpected = m_v34.load_state_dict(m_v31.state_dict(), strict=False)
        self.assertTrue(all(k.startswith(("code_context_", "code_ast_", "code_fe_ast_")) for k in missing))
        self.assertEqual(unexpected, [])

        code_a = torch.randn(2, 3, 768)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        act = torch.randn(2, 2, 768)
        amask = torch.tensor([[True, True], [True, False]])
        topo = torch.randn(2, 24)
        ast_py = torch.tensor(np.stack([v_del, v_del]), dtype=torch.float32)
        ast_fe = torch.tensor(np.stack([v_fe_bad, v_fe_bad]), dtype=torch.float32)

        with torch.no_grad():
            o0 = m_v31.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            o_py0 = m_v34.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="code")
            o_fe0 = m_v34.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_fe, event_modality="code")
            self.assertTrue(torch.allclose(o0["event_logit"], o_py0["event_logit"], atol=1e-6))
            self.assertTrue(torch.allclose(o0["event_logit"], o_fe0["event_logit"], atol=1e-6))

            # Activate FE AST head only -> FE changes, PY stays bit-identical to o0
            m_v34.code_fe_ast_head[-1].weight.fill_(0.08)  # type: ignore[index]
            m_v34.code_context_logit_bias.fill_(0.35)  # type: ignore[union-attr]
            m_v34.code_context_log_temp.fill_(math.log(1.4))  # type: ignore[union-attr]
            o_fe1 = m_v34.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_fe, event_modality="code")
            o_py1 = m_v34.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="code")
            self.assertGreater((o_fe1["event_logit"] - o0["event_logit"]).abs().max().item(), 1e-4)
            self.assertAlmostEqual(float(o_fe1["event_temp"].item()), 1.4, places=5)
            self.assertTrue(torch.equal(o_py1["event_logit"], o0["event_logit"]))

            # Activate unified Python g_scale*(ev + res_direct) gate -> PY changes, FE and code=None stay isolated
            m_v34.code_ast_gate_strength.fill_(0.8)  # type: ignore[union-attr]
            o_py2 = m_v34.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="code")
            o_fe2 = m_v34.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_fe, event_modality="code")
            o_none0 = m_v31.predict(code=None, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            o_none2 = m_v34.predict(code=None, act_code=act, act_hunk_mask=amask, topo=topo, code_ast=ast_py, event_modality="code")
            self.assertGreater((o_py2["event_logit"] - o0["event_logit"]).abs().max().item(), 1e-4)
            self.assertTrue(torch.equal(o_fe2["event_logit"], o_fe1["event_logit"]))
            self.assertTrue(torch.equal(o_none2["event_logit"], o_none0["event_logit"]))

            # Beam planner dispatches 48-d Delta-AST automatically
            cands = [
                {"name": "fe_good", "diff": fe_good_diff, "current_code": fe_bundle, "act_code": act[0], "act_hunk_mask": amask[0], "topo": topo[0]},
                {"name": "fe_bad", "diff": fe_bad_diff, "current_code": fe_bundle, "act_code": act[1], "act_hunk_mask": amask[1], "topo": topo[1]},
            ]
            p34 = OmniWorldV3BeamPlanner(m_v34, device="cpu").plan_beam(
                candidate_actions=cands, code_0=code_a[0], code_hunk_mask_0=mask[0],
                horizon=2, beam_width=2, event_modality="code", use_l1_gate=False,
            )
            self.assertEqual(len(p34[0]["actions"]), 2)

        # 5. Canonical tag mapping for explicit --ckpt data/code_jepa_v34_omni.pt
        import sys
        from pathlib import Path
        repo_root = Path(__file__).resolve().parents[3]
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from rtx4060_jepa_guard_server import RTX4060GuardBundle
        v34_path = repo_root / "data" / "code_jepa_v34_omni.pt"
        if v34_path.exists():
            g34 = RTX4060GuardBundle(
                v1_ckpt=repo_root / "data" / "missing_v1.pt",
                v2_ckpt=None, v3_ckpt=None, v30_ckpt=v34_path,
            )
            self.assertEqual(g34._candidate_v30_ckpts(), [(v34_path, "v3.4_delta_ast_multifile")])
            self.assertEqual(g34._active_v30_checkpoint_version(), "v3.4_delta_ast_multifile")

    def test_v35_spec_contract_telemetry_and_adapter_parity(self) -> None:
        import math
        import numpy as np
        from jepa_world_model.spatial_true_jepa import (
            CODE_SPEC_DIM,
            _extract_spec_contracts,
            extract_code_spec_contract_telemetry,
        )
        from jepa_world_model.v30_omni_world_model import OmniWorldV3BeamPlanner

        # Word-boundary / backtick-only interaction matching avoids substring false positives
        c_sub = _extract_spec_contracts("Upgrade notification center with tag input widget")
        self.assertNotIn("enter", c_sub["interactions"])
        self.assertNotIn("input", c_sub["interactions"])
        c_bt = _extract_spec_contracts("Handle `Enter` and Escape keys plus `input` events.")
        self.assertTrue({"enter", "escape", "input"}.issubset(set(c_bt["interactions"])))

        py_bundle = (
            "=== FILE: service.py ===\n"
            "def compute(x: int) -> int:\n"
            "    raise NotImplementedError\n"
        )
        py_spec = (
            "Implement `compute(x: int) -> int` in `service.py`. "
            "Raise `ValueError` when `x < 0`."
        )
        py_bad_diff = (
            "--- a/service.py\n+++ b/service.py\n@@ -1,3 +1,3 @@\n"
            " def compute(x: int) -> int:\n"
            "-    raise NotImplementedError\n"
            "+    return x * 2\n"
        )
        py_good_diff = (
            "--- a/service.py\n+++ b/service.py\n@@ -1,3 +1,5 @@\n"
            " def compute(x: int) -> int:\n"
            "-    raise NotImplementedError\n"
            "+    if x < 0:\n"
            "+        raise ValueError('negative')\n"
            "+    return x * 2\n"
        )
        v_empty = extract_code_spec_contract_telemetry("", py_bad_diff, current_code=py_bundle)
        self.assertEqual(v_empty.shape, (CODE_SPEC_DIM,))
        self.assertTrue(np.all(v_empty == 0.0))

        v_bad = extract_code_spec_contract_telemetry(py_spec, py_bad_diff, current_code=py_bundle)
        v_good = extract_code_spec_contract_telemetry(py_spec, py_good_diff, current_code=py_bundle)
        self.assertEqual(v_bad[0], 1.0)
        self.assertEqual(v_bad[8], 1.0)  # spec_requires_error_guard
        self.assertEqual(v_bad[9], 1.0)  # missing ValueError
        self.assertEqual(v_bad[10], 1.0)  # spec_raise_deficit
        self.assertEqual(v_good[9], 0.0)
        self.assertEqual(v_good[10], 0.0)

        # Pure computation spec (no raises demanded) -> guard & deficit stay 0.0
        pure_spec = "Implement `compute(x: int) -> int` in `service.py` returning `x * 2`."
        v_pure = extract_code_spec_contract_telemetry(pure_spec, py_bad_diff, current_code=py_bundle)
        self.assertEqual(v_pure[8], 0.0)
        self.assertEqual(v_pure[10], 0.0)

        # Missing FE #id and data-* contract
        fe_bundle = (
            "=== FILE: index.html ===\n"
            "<!doctype html><html><body><div id=\"app\"></div></body></html>\n"
            "=== FILE: app.js ===\n"
            "const app = document.getElementById('app');\n"
        )
        fe_spec = "Add `#open-modal` button with `data-step` attribute in `index.html` and wire in `app.js`."
        fe_bad_diff = "--- a/app.js\n+++ b/app.js\n@@ -1 +1 @@\n-const app = document.getElementById('app');\n+const app = document.getElementById('app'); // noop\n"
        v_fe_bad = extract_code_spec_contract_telemetry(fe_spec, fe_bad_diff, current_code=fe_bundle)
        self.assertEqual(v_fe_bad[11], 1.0)  # missing #open-modal in HTML
        self.assertEqual(v_fe_bad[14], 1.0)  # missing data-step

        # Config validation
        with self.assertRaises(ValueError):
            OmniWorldJEPAV3(
                OmniWorldV3Config(
                    branch_dim=32, shared_dim=64, n_heads=4, n_fusion_layers=1,
                    enable_code_direct_adapter=True, enable_code_context_adapter=True,
                    enable_code_ast_adapter=True, code_ast_dim=48,
                    enable_code_fe_ast_adapter=False, enable_code_spec_adapter=True,
                )
            )

        # Zero-init parity & isolation against V3.4 base on both code and dom
        torch.manual_seed(23)
        cfg_v34 = OmniWorldV3Config(
            branch_dim=32, shared_dim=64, n_heads=4, n_fusion_layers=1,
            enable_term_telemetry_adapter=True, enable_code_direct_adapter=True,
            enable_code_context_adapter=True, enable_code_ast_adapter=True,
            code_ast_dim=48, enable_code_fe_ast_adapter=True,
        )
        m_v34 = OmniWorldJEPAV3(cfg_v34).eval()
        cfg_v35 = OmniWorldV3Config(**{**cfg_v34.to_dict(), "enable_code_spec_adapter": True, "code_spec_dim": 24})
        m_v35 = OmniWorldJEPAV3(cfg_v35).eval()
        missing, unexpected = m_v35.load_state_dict(m_v34.state_dict(), strict=False)
        self.assertTrue(all(k.startswith("code_spec_") for k in missing))
        self.assertEqual(unexpected, [])

        code_a = torch.randn(2, 3, 768)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        act = torch.randn(2, 2, 768)
        amask = torch.tensor([[True, True], [True, False]])
        topo = torch.randn(2, 24)
        dom = torch.randn(2, 20)
        term = torch.randn(2, 384)
        sp_mixed = torch.tensor(np.stack([v_bad, v_empty]), dtype=torch.float32)
        spec_emb = torch.randn(2, 768)

        with torch.no_grad():
            c0 = m_v34.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="code")
            c1 = m_v35.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_spec=sp_mixed, spec_emb=spec_emb, event_modality="code")
            d0 = m_v34.predict(dom=dom, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="dom")
            d1 = m_v35.predict(dom=dom, act_code=act, act_hunk_mask=amask, topo=topo, code_spec=sp_mixed, spec_emb=spec_emb, event_modality="dom")
            self.assertTrue(torch.equal(c0["event_risk"], c1["event_risk"]))
            self.assertTrue(torch.equal(d0["event_risk"], d1["event_risk"]))

            # Activate monotonic residual heads (out_scale=1.0) and verify strict sign constraints
            m_v35.code_spec_head.out_scale.fill_(1.0)  # type: ignore[union-attr]
            m_v35.code_spec_head.w_pos.fill_(0.0)  # type: ignore[union-attr]
            m_v35.code_spec_head.w_neg.fill_(0.0)  # type: ignore[union-attr]
            m_v35.code_spec_logit_bias.fill_(0.4)  # type: ignore[union-attr]
            m_v35.code_spec_log_temp.fill_(math.log(1.5))  # type: ignore[union-attr]
            m_v35.code_spec_dom_head.out_scale.fill_(1.0)  # type: ignore[union-attr]
            m_v35.code_spec_dom_head.w_pos.fill_(0.0)  # type: ignore[union-attr]
            m_v35.code_spec_dom_head.w_neg.fill_(0.0)  # type: ignore[union-attr]
            m_v35.code_spec_dom_logit_bias.fill_(0.3)  # type: ignore[union-attr]

            # Monotonicity invariant on _MonotonicSpecResidualHead
            bl_z = torch.zeros(1)
            x_low = torch.zeros(1, 27); x_low[0, 0] = 1.0
            x_viol = x_low.clone(); x_viol[0, 10] = 1.0  # raise_deficit
            x_align = x_low.clone(); x_align[0, 24] = 0.8  # cos_mean
            self.assertGreater(float(m_v35.code_spec_head(bl_z, x_viol).item()), float(m_v35.code_spec_head(bl_z, x_low).item()))  # type: ignore[misc]
            self.assertLess(float(m_v35.code_spec_head(bl_z, x_align).item()), float(m_v35.code_spec_head(bl_z, x_low).item()))  # type: ignore[misc]

            c2 = m_v35.predict(code=code_a, code_hunk_mask=mask, act_code=act, act_hunk_mask=amask, topo=topo, code_spec=sp_mixed, spec_emb=spec_emb, event_modality="code")
            d2 = m_v35.predict(dom=dom, act_code=act, act_hunk_mask=amask, topo=topo, code_spec=sp_mixed, spec_emb=spec_emb, event_modality="dom")
            self.assertGreater(abs(float(c2["event_risk"][0] - c0["event_risk"][0])), 1e-4)
            self.assertTrue(torch.allclose(c2["event_risk"][1], c0["event_risk"][1], atol=1e-6))
            self.assertGreater(abs(float(d2["event_risk"][0] - d0["event_risk"][0])), 1e-4)
            self.assertTrue(torch.allclose(d2["event_risk"][1], d0["event_risk"][1], atol=1e-6))

            t0 = m_v34.predict(term=term, act_code=act, act_hunk_mask=amask, topo=topo, event_modality="terminal")
            t1 = m_v35.predict(term=term, act_code=act, act_hunk_mask=amask, topo=topo, code_spec=sp_mixed, spec_emb=spec_emb, event_modality="terminal")
            self.assertTrue(torch.equal(t0["event_risk"], t1["event_risk"]))

            # Beam planner auto-dispatches spec_text + spec_emb
            cands = [
                {"name": "good", "diff": py_good_diff, "current_code": py_bundle, "act_code": act[0], "act_hunk_mask": amask[0], "topo": topo[0]},
                {"name": "bad", "diff": py_bad_diff, "current_code": py_bundle, "act_code": act[1], "act_hunk_mask": amask[1], "topo": topo[1]},
            ]
            p35 = OmniWorldV3BeamPlanner(m_v35, device="cpu").plan_beam(
                candidate_actions=cands, code_0=code_a[0], code_hunk_mask_0=mask[0],
                horizon=2, beam_width=2, event_modality="code", use_l1_gate=False,
                spec_text=py_spec, spec_emb=spec_emb[0],
            )
            self.assertEqual(len(p35[0]["actions"]), 2)

        # Canonical tag mapping for explicit --ckpt data/code_jepa_v35_omni.pt
        import sys
        from pathlib import Path
        repo_root = Path(__file__).resolve().parents[3]
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from rtx4060_jepa_guard_server import RTX4060GuardBundle
        v35_path = repo_root / "data" / "code_jepa_v35_omni.pt"
        if v35_path.exists():
            g35 = RTX4060GuardBundle(
                v1_ckpt=repo_root / "data" / "missing_v1.pt",
                v2_ckpt=None, v3_ckpt=None, v30_ckpt=v35_path,
            )
            self.assertEqual(g35._candidate_v30_ckpts(), [(v35_path, "v3.5_spec_contract_aware")])
            self.assertEqual(g35._active_v30_checkpoint_version(), "v3.5_spec_contract_aware")

    def test_v36_structured_violation_attribution_and_mcp_policy(self) -> None:
        from jepa_world_model.mcp_server import evaluate_write_policy
        from jepa_world_model.spatial_true_jepa import extract_structured_violation_attribution

        # 1. Clean multi-file Python with native env[key] KeyError and Node.js prose
        py_bundle = (
            "=== FILE: errors.py ===\n"
            "class TemplateError(ValueError):\n    pass\n"
            "=== FILE: render.py ===\n"
            "from errors import TemplateError\n"
            "def render(tmpl: str, env: dict[str, str]) -> str:\n    raise NotImplementedError\n"
        )
        py_spec = "Implement `render(tmpl: str, env: dict[str, str]) -> str` in Node.js-free pure Python (`errors.py`, `render.py`). Raise `TemplateError` and `KeyError`."
        py_clean_diff = (
            "--- a/render.py\n+++ b/render.py\n@@ -2,2 +2,5 @@\n"
            " def render(tmpl: str, env: dict[str, str]) -> str:\n"
            "-    raise NotImplementedError\n"
            "+    if '{' not in tmpl:\n"
            "+        raise TemplateError('bad')\n"
            "+    return env['k']\n"
        )
        a_clean = extract_structured_violation_attribution(py_clean_diff, current_code=py_bundle, spec_text=py_spec)
        self.assertEqual(a_clean["n_violations"], 0, a_clean)
        self.assertEqual(a_clean["attribution_risk"], 0.0)

        # 2. Broken local import + NotImplementedError stub + missing TemplateError (P3-3: deduplicated PY_STUB_OR_SILENT_EXCEPT)
        py_bad_diff = (
            "--- a/errors.py\n+++ b/errors.py\n@@ -1,2 +1,2 @@\n"
            "-class TemplateError(ValueError):\n-    pass\n"
            "+class OtherError(ValueError):\n+    pass\n"
        )
        a_bad = extract_structured_violation_attribution(py_bad_diff, current_code=py_bundle, spec_text=py_spec)
        self.assertIn("PY_BROKEN_LOCAL_IMPORT", a_bad["violation_codes"])
        self.assertIn("PY_REMOVED_PUBLIC_SYMBOL", a_bad["violation_codes"])
        self.assertIn("SPEC_UNFULFILLED_STUB", a_bad["violation_codes"])
        self.assertGreaterEqual(a_bad["n_critical"], 1)
        self.assertGreaterEqual(a_bad["attribution_risk"], 0.88)

        # P3-3: When touched Python file itself raises NotImplementedError, SPEC_UNFULFILLED_STUB is deduplicated
        py_touch_stub_diff = (
            "--- a/render.py\n+++ b/render.py\n@@ -2,2 +2,2 @@\n"
            " def render(tmpl: str, env: dict[str, str]) -> str:\n"
            "-    raise NotImplementedError\n"
            "+    raise NotImplementedError('todo')\n"
        )
        a_dedup = extract_structured_violation_attribution(py_touch_stub_diff, current_code=py_bundle, spec_text=py_spec)
        self.assertIn("PY_STUB_OR_SILENT_EXCEPT", a_dedup["violation_codes"])
        self.assertNotIn("SPEC_UNFULFILLED_STUB", a_dedup["violation_codes"])

        # P1-2: Generic type annotations like dict[str, str] / list[int] must NOT satisfy KeyError
        py_annot_only_diff = (
            "--- a/render.py\n+++ b/render.py\n@@ -2,2 +2,4 @@\n"
            " def render(tmpl: str, env: dict[str, str]) -> str:\n"
            "-    raise NotImplementedError\n"
            "+    if '{' not in tmpl:\n"
            "+        raise TemplateError('bad')\n"
            "+    return env.get('k', '')\n"
        )
        a_annot = extract_structured_violation_attribution(py_annot_only_diff, current_code=py_bundle, spec_text=py_spec)
        self.assertIn("SPEC_MISSING_ERROR_GUARD", a_annot["violation_codes"])
        self.assertIn("KeyError", a_annot["violated_items"]["spec_missing_exceptions"])

        # P1-3: _split_noeol_concat_diff must NOT split a genuine deleted line `-x+1` when `x` appears earlier
        from jepa_world_model.spatial_true_jepa import _split_noeol_concat_diff
        arith_src = "x\nx+1\nend_line\n"
        arith_diff = "--- a/calc.py\n+++ b/calc.py\n@@ -1,3 +1,2 @@\n x\n-x+1\n end_line"
        self.assertEqual(_split_noeol_concat_diff(arith_diff, {"calc.py": arith_src}), arith_diff)
        arith_diff_unlisted = "--- a/calc.py\n+++ b/calc.py\n@@ -1,3 +1,2 @@\n x\n-x+99\n end_line"
        self.assertEqual(_split_noeol_concat_diff(arith_diff_unlisted, {"calc.py": arith_src}), arith_diff_unlisted)

        # P3-1 & P3-2: Case-insensitive JS Not Implemented stub & dynamic script target (main.ts)
        ts_bundle = (
            "=== FILE: index.html ===\n"
            "<!doctype html><html><body><button id=\"go\"></button></body></html>\n"
            "=== FILE: main.ts ===\n"
            "export function run() { return 1; }\n"
        )
        ts_stub_diff = (
            "--- a/main.ts\n+++ b/main.ts\n@@ -1 +1 @@\n"
            "-export function run() { return 1; }\n"
            "+export function run() { throw new Error('Not Implemented'); }\n"
        )
        a_ts = extract_structured_violation_attribution(ts_stub_diff, current_code=ts_bundle)
        self.assertIn("FE_STUB_OR_SILENT_CATCH", a_ts["violation_codes"])
        fe_zero = [v for v in a_ts["violations"] if v["code"] == "FE_ZERO_EVENT_LISTENERS"]
        self.assertEqual(len(fe_zero), 1)
        self.assertEqual(fe_zero[0]["targets"], ["main.ts"])

        # 3. Frontend: .hidden = false counts as DOM mutation; fused no-EOL line splits cleanly; dangling #id detected
        fe_bundle = (
            "=== FILE: index.html ===\n"
            "<!doctype html><html><body><button id=\"open\"></button><div id=\"panel\" hidden></div></body></html>\n"
            "=== FILE: app.js ===\n"
            "document.getElementById('open').addEventListener('click', () => {});\n"
        )
        fe_ok_diff = (
            "--- a/app.js\n+++ b/app.js\n@@ -1 +1 @@\n"
            "-document.getElementById('open').addEventListener('click', () => {});"
            "+document.getElementById('open').addEventListener('click', () => { document.getElementById('panel').hidden = false; });\n"
        )
        a_fe_ok = extract_structured_violation_attribution(fe_ok_diff, current_code=fe_bundle)
        self.assertEqual(a_fe_ok["n_violations"], 0, a_fe_ok)

        fe_bad_diff = (
            "--- a/app.js\n+++ b/app.js\n@@ -1 +1 @@\n"
            "-document.getElementById('open').addEventListener('click', () => {});\n"
            "+document.getElementById('missing-btn').addEventListener('click', () => { document.getElementById('panel').hidden = false; });\n"
        )
        a_fe_bad = extract_structured_violation_attribution(fe_bad_diff, current_code=fe_bundle)
        self.assertIn("FE_DANGLING_DOM_ID", a_fe_bad["violation_codes"])
        self.assertIn("missing-btn", a_fe_bad["violated_items"]["dangling_dom_ids"])

        # 4. MCP evaluate_write_policy surfaces attribution & repair directives on deny/ask and supports use_attribution_gate
        pol = evaluate_write_policy({
            "combined_risk": 0.88, "neural_risk": 0.25, "epi_std": 0.5,
            "event_modality": "code", "l1_flags": [], "hard_block": False,
            "attribution": a_bad,
        })
        self.assertEqual(pol["action"], "deny")
        self.assertIn(" | Repair: ", pol["reason"])
        self.assertEqual(pol["attribution"]["n_violations"], a_bad["n_violations"])

        pol_attr_off = evaluate_write_policy({
            "combined_risk": 0.20, "neural_risk": 0.20, "epi_std": 0.5,
            "event_modality": "code", "l1_flags": [], "hard_block": False,
            "attribution": {**a_bad, "attributed_combined_risk": 0.88},
        })
        self.assertEqual(pol_attr_off["action"], "allow")
        pol_attr_on = evaluate_write_policy({
            "combined_risk": 0.20, "neural_risk": 0.20, "epi_std": 0.5,
            "event_modality": "code", "l1_flags": [], "hard_block": False,
            "attribution": {**a_bad, "attributed_combined_risk": 0.88},
        }, use_attribution_gate=True)
        self.assertEqual(pol_attr_on["action"], "deny")
        self.assertIn("Violations:", pol_attr_on["reason"])

        # P2-2: Non-code/dom L1 attribution count consistency & batch spec_text="" override
        import io
        import json
        import sys
        from pathlib import Path
        from unittest.mock import patch
        repo_root = Path(__file__).resolve().parents[3]
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from rtx4060_jepa_guard_server import RTX4060GuardBundle, create_rtx4060_server

        dummy_guard = object.__new__(RTX4060GuardBundle)
        dummy_guard._lock = __import__("threading").Lock()
        dummy_guard.device = torch.device("cpu")
        dummy_guard.patch_block_threshold = 0.72
        dummy_guard.patch_ask_threshold = 0.55
        dummy_guard.patch_scores = 0
        dummy_guard._v30_checkpoint_version = "mock"
        dummy_cfg = type("Cfg", (), {"code_dim": 768, "term_num_dim": 36, "term_act_num_dim": 20})()
        dummy_model = type("Model", (), {
            "cfg": dummy_cfg,
            "predict": lambda self, **kw: {
                "event_risk": torch.tensor([0.1]), "value_cur": torch.tensor([0.5]),
                "value_next": torch.tensor([0.5]), "epi_std": torch.tensor([0.1]),
                "pred_err": torch.tensor([0.05]), "event_temp": torch.tensor([1.0]),
            },
        })()
        dummy_guard._ensure_v30 = lambda: (dummy_model, None)
        dummy_guard._parse_optional_numeric_vec = lambda v, n, d: None
        dummy_guard._encode_v30_context = lambda **kw: {"term_t": torch.zeros(1, 384), "dom_t": None, "vis_p": None, "vis_g": None}
        dummy_guard._encode_terminal_action_bge_padded = lambda txts, target_dim=768: torch.zeros(1, 1, target_dim)

        with patch("jepa_world_model.v30_omni_world_model.score_with_orthogonal_l1", return_value={
            "neural_risk": 0.1, "combined_risk": 0.65,
            "l1_gate": {"flags": ["rm_rf_root"], "l1_penalty": 0.65, "hard_block": True},
        }):
            term_res = dummy_guard.world_v3_predict(diff_text="rm -rf /", event_modality="terminal")
        t_attr = term_res["attribution"]
        self.assertEqual(t_attr["n_violations"], len(t_attr["violation_codes"]))
        self.assertEqual(t_attr["n_violations"], len(t_attr["violations"]))
        self.assertEqual(t_attr["n_violations"], 1)
        self.assertEqual(t_attr["n_critical"], 1)
        self.assertEqual(t_attr["severity"], "critical")
        self.assertEqual(len(t_attr["repair_directives"]), 1)

        seen_specs: list[str] = []
        batch_guard = object.__new__(RTX4060GuardBundle)
        batch_guard.world_v3_predict = lambda **kw: (seen_specs.append(kw.get("spec_text", "")), {"combined_risk": 0.1})[1]
        srv = create_rtx4060_server("127.0.0.1", 0, None, batch_guard, auth_token="")
        try:
            h = object.__new__(srv.RequestHandlerClass)
            req_body = json.dumps({
                "spec_text": "batch-default",
                "patches": [
                    {"name": "p1", "diff": "+a"},
                    {"name": "p2", "diff": "+b", "spec_text": ""},
                    {"name": "p3", "diff": "+c", "spec_text": "override"},
                ],
            }).encode("utf-8")
            h.path = "/world-v3/predict"
            h.headers = {"Content-Length": str(len(req_body)), "Content-Type": "application/json"}
            h.rfile = io.BytesIO(req_body)
            h.wfile = io.BytesIO()
            h.client_address = ("127.0.0.1", 12345)
            h._send_json = lambda code, payload: setattr(h, "_resp", (code, payload))
            h.do_POST()
        finally:
            srv.server_close()
        self.assertEqual(seen_specs, ["batch-default", "", "override"])

    def test_v37_oss_multidir_attribution_hardening(self) -> None:
        from jepa_world_model.spatial_true_jepa import (
            _check_js_ts_balance_v37,
            extract_structured_violation_attribution,
        )

        # 1. Pre-existing CustomError(Exception): pass and @abstractmethod raise NotImplementedError must NOT false-fire
        py_oss_bundle = (
            "=== FILE: src/pkg/base.py ===\n"
            "from abc import ABC, abstractmethod\n"
            "class CustomError(Exception):\n"
            "    pass\n"
            "class Visitor(ABC):\n"
            "    @abstractmethod\n"
            "    def visit(self, node):\n"
            "        raise NotImplementedError\n"
            "    def run(self, node):\n"
            "        return self.visit(node)\n"
        )
        py_clean_edit = (
            "--- a/src/pkg/base.py\n+++ b/src/pkg/base.py\n@@ -8,2 +8,3 @@\n"
            "     def run(self, node):\n"
            "-        return self.visit(node)\n"
            "+        if node is None:\n"
            "+            raise CustomError('none')\n"
            "+        return self.visit(node)\n"
        )
        a_oss_clean = extract_structured_violation_attribution(
            py_clean_edit,
            current_code=py_oss_bundle,
            spec_text="Guard None in `run`; keep compatibility with `src/pkg/other.py`.",
        )
        self.assertNotIn("PY_STUB_OR_SILENT_EXCEPT", a_oss_clean["violation_codes"])
        self.assertNotIn("SPEC_UNFULFILLED_STUB", a_oss_clean["violation_codes"])
        self.assertNotIn("SPEC_MISSING_FILE", a_oss_clean["violation_codes"])

        # Newly added concrete NotImplementedError stub MUST fire critical (0.88)
        py_new_stub = (
            "--- a/src/pkg/base.py\n+++ b/src/pkg/base.py\n@@ -8,2 +8,2 @@\n"
            "     def run(self, node):\n"
            "-        return self.visit(node)\n"
            "+        raise NotImplementedError('TODO')\n"
        )
        a_oss_stub = extract_structured_violation_attribution(py_new_stub, current_code=py_oss_bundle)
        self.assertIn("PY_STUB_OR_SILENT_EXCEPT", a_oss_stub["violation_codes"])
        self.assertGreaterEqual(a_oss_stub["n_critical"], 1)
        self.assertGreaterEqual(a_oss_stub["attribution_risk"], 0.88)

        # 2. Star import / conditional top-level exports do NOT false-fire; real broken export DOES fire
        py_dyn_bundle = (
            "=== FILE: src/pkg/scanner.py ===\n"
            "from .tokens import *\n"
            "if True:\n"
            "    def make_tok(): return 1\n"
            "=== FILE: src/pkg/sub/parser.py ===\n"
            "from pkg.scanner import Token, make_tok\n"
            "def parse(): return (Token, make_tok())\n"
        )
        py_dyn_clean = (
            "--- a/src/pkg/sub/parser.py\n+++ b/src/pkg/sub/parser.py\n@@ -1,2 +1,2 @@\n"
            " from pkg.scanner import Token, make_tok\n"
            "-def parse(): return (Token, make_tok())\n"
            "+def parse(): return (make_tok(), Token)\n"
        )
        self.assertNotIn(
            "PY_BROKEN_LOCAL_IMPORT",
            extract_structured_violation_attribution(py_dyn_clean, current_code=py_dyn_bundle)["violation_codes"],
        )
        py_static_bundle = (
            "=== FILE: src/pkg/a.py ===\n"
            "if True:\n"
            "    def helper(): return 1\n"
            "=== FILE: src/pkg/sub/b.py ===\n"
            "from pkg.a import helper\n"
            "def run(): return helper()\n"
        )
        py_break_exp = (
            "--- a/src/pkg/a.py\n+++ b/src/pkg/a.py\n@@ -1,2 +1,2 @@\n"
            " if True:\n"
            "-    def helper(): return 1\n"
            "+    def _broken_helper(): return 1\n"
        )
        a_brk = extract_structured_violation_attribution(py_break_exp, current_code=py_static_bundle)
        self.assertIn("PY_BROKEN_LOCAL_IMPORT", a_brk["violation_codes"])

        # 3. Deleting a bundled file named in spec_text still fires SPEC_MISSING_FILE in multi-dir bundles
        py_del_file = "--- a/src/pkg/a.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-if True:\n-    def helper(): return 1\n"
        a_del = extract_structured_violation_attribution(
            py_del_file,
            current_code=py_static_bundle,
            spec_text="Keep `src/pkg/a.py` exporting `helper`.",
        )
        self.assertIn("SPEC_MISSING_FILE", a_del["violation_codes"])

        # 4. TypeScript template literal with nested `${foo("`")}` balances cleanly
        self.assertTrue(_check_js_ts_balance_v37('export function fmt(x: string) { return `a=${foo("`")} b=${x}`; }\n'))
        self.assertFalse(_check_js_ts_balance_v37('export function fmt(x: string) { return `a=${foo("`")`; }\n'))

        # 5. P1-1: Omitted TS file with partial hunk (min_new_starts > 1) must NOT false-fire FE_JS_UNBALANCED
        ts_partial_diff = (
            "--- a/src/b.ts\n+++ b/src/b.ts\n@@ -20,2 +20,3 @@\n"
            "   return x;\n"
            "+  const y = x + 1;\n"
            " }\n"
        )
        a_ts_part = extract_structured_violation_attribution(
            ts_partial_diff,
            current_code="=== FILE: src/a.ts ===\nexport const A = 1;\n",
        )
        self.assertNotIn("FE_JS_UNBALANCED", a_ts_part["violation_codes"])

        # 6. P1-2: Omitted oversized Python file with partial hunk must NOT false-fire SPEC_MISSING_SYMBOL
        py_partial_diff = (
            "--- a/pkg/big.py\n+++ b/pkg/big.py\n@@ -120,2 +120,3 @@\n"
            " def existing():\n"
            "-    return 1\n"
            "+    return 2\n"
        )
        a_py_part = extract_structured_violation_attribution(
            py_partial_diff,
            current_code="=== FILE: pkg/other.py ===\nVAL = 1\n",
            spec_text="Preserve `bucket` behavior when updating `existing`.",
        )
        self.assertNotIn("SPEC_MISSING_SYMBOL", a_py_part["violation_codes"])

        # 7. P1-3: Multi-subdir same-stem modules (pkg/a/utils.py vs pkg/b/utils.py) & subpackage __init__.py
        multi_stem_bundle = (
            "=== FILE: pkg/a/utils.py ===\n"
            "from .extra import *\n"
            "=== FILE: pkg/b/utils.py ===\n"
            "def helper():\n    return 1\n"
            "=== FILE: pkg/b/service.py ===\n"
            "from .utils import helper\n"
            "def run():\n    return helper()\n"
            "=== FILE: pkg/sub/__init__.py ===\n"
            "def api_fn():\n    return 2\n"
            "=== FILE: pkg/client.py ===\n"
            "from .sub import api_fn\n"
            "def call():\n    return api_fn()\n"
        )
        brk_b_utils = (
            "--- a/pkg/b/utils.py\n+++ b/pkg/b/utils.py\n@@ -1,2 +1,2 @@\n"
            "-def helper():\n+def _broken_helper():\n    return 1\n"
        )
        a_b_utils = extract_structured_violation_attribution(brk_b_utils, current_code=multi_stem_bundle)
        self.assertIn("PY_BROKEN_LOCAL_IMPORT", a_b_utils["violation_codes"])

        brk_sub_init = (
            "--- a/pkg/sub/__init__.py\n+++ b/pkg/sub/__init__.py\n@@ -1,2 +1,2 @@\n"
            "-def api_fn():\n+def _broken_api():\n    return 2\n"
        )
        a_sub_init = extract_structured_violation_attribution(brk_sub_init, current_code=multi_stem_bundle)
        self.assertIn("PY_BROKEN_LOCAL_IMPORT", a_sub_init["violation_codes"])

        # 8. P3-1: Removing unused import in non-__init__.py does NOT fire PY_REMOVED_PUBLIC_SYMBOL;
        #    removing re-export from __init__.py or defined function DOES fire it.
        imp_cleanup_bundle = (
            "=== FILE: pkg/mod.py ===\n"
            "from typing import Optional\n"
            "def public_fn():\n    return 1\n"
            "=== FILE: pkg/__init__.py ===\n"
            "from .mod import public_fn\n"
        )
        rm_unused_imp = (
            "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,3 +1,2 @@\n"
            "-from typing import Optional\n"
            " def public_fn():\n    return 1\n"
        )
        self.assertNotIn(
            "PY_REMOVED_PUBLIC_SYMBOL",
            extract_structured_violation_attribution(rm_unused_imp, current_code=imp_cleanup_bundle)["violation_codes"],
        )
        rm_init_reexp = (
            "--- a/pkg/__init__.py\n+++ b/pkg/__init__.py\n@@ -1 +1 @@\n"
            "-from .mod import public_fn\n"
            "+# removed\n"
        )
        self.assertIn(
            "PY_REMOVED_PUBLIC_SYMBOL",
            extract_structured_violation_attribution(rm_init_reexp, current_code=imp_cleanup_bundle)["violation_codes"],
        )
        rm_def_fn = (
            "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,3 +1,2 @@\n"
            " from typing import Optional\n"
            "-def public_fn():\n-    return 1\n"
            "+def other_fn():\n+    return 1\n"
        )
        self.assertIn(
            "PY_REMOVED_PUBLIC_SYMBOL",
            extract_structured_violation_attribution(rm_def_fn, current_code=imp_cleanup_bundle)["violation_codes"],
        )


if __name__ == "__main__":
    unittest.main()
