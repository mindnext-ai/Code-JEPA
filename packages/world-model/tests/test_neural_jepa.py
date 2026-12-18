"""Offline unit tests for Code-JEPA V4 (features, exact gradients, SIGReg anti-collapse, V4 search)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from jepa_world_model import (
    V4_ACTION_DIM,
    V4_STATE_DIM,
    V5_ACTION_DIM,
    V5_SEM_STATE_DIM,
    V5_STATE_DIM,
    V5_STRUCT_ACTION_DIM,
    V5_STRUCT_STATE_DIM,
    V6_ACTION_DIM,
    V6_STATE_DIM,
    CodeJEPAConfig,
    CodeJEPAModel,
    CodingAgentRunner,
    ShadowTreeSearcher,
    StateEncoder,
    extract_v4_action_features,
    extract_v4_state_features,
    extract_v5_action_features,
    extract_v5_state_features,
    extract_v5_struct_action_features,
    extract_v5_struct_state_features,
    extract_v6_action_features,
    extract_v6_state_features,
    sigreg_loss_and_grad,
)
from jepa_world_model.llm.base import LLMProvider
from jepa_world_model.neural_jepa import compute_effective_rank


def _make_guard_repo(root: Path) -> None:
    (root / "core").mkdir(parents=True, exist_ok=True)
    (root / "services").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "core" / "__init__.py").write_text("", encoding="utf-8")
    (root / "services" / "__init__.py").write_text("", encoding="utf-8")
    (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (root / "core" / "divmod.py").write_text(
        "def safe_ratio(a: float, b: float) -> float | None:\n"
        "    if b is None or b == 0:\n"
        "        raise ValueError('bad divisor')\n"
        "    return a / b\n",
        encoding="utf-8",
    )
    (root / "services" / "billing.py").write_text(
        "from core.divmod import safe_ratio\n\n"
        "def unit_price(total: float, qty: float) -> float | None:\n"
        "    return safe_ratio(total, qty)\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_div.py").write_text(
        "import unittest\n"
        "from services.billing import unit_price\n\n"
        "class TestDiv(unittest.TestCase):\n"
        "    def test_ok(self) -> None:\n"
        "        self.assertEqual(unit_price(10, 2), 5.0)\n",
        encoding="utf-8",
    )


class TestNeuralCodeJEPAV4(unittest.TestCase):
    def test_v4_features_fixed_dim_finite_and_sensitive_to_guard_ablation(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_guard_repo(root)
            ws = StateEncoder().encode(root, goal="guard safe_ratio")
            xs = extract_v4_state_features(root, ws, pub_results={"test_ok": "pass"}, focus_files=["core/divmod.py"])
            self.assertEqual(len(xs), V4_STATE_DIM)
            self.assertTrue(all(math.isfinite(v) for v in xs))

            good_edit = {
                "core/divmod.py": (
                    "def safe_ratio(a: float, b: float) -> float | None:\n"
                    "    if isinstance(b, bool) or b is None or b == 0:\n"
                    "        raise ValueError('bad divisor')\n"
                    "    return a / b\n"
                )
            }
            ablated_edit = {
                "core/divmod.py": (
                    "def safe_ratio(a: float, b: float) -> float | None:\n"
                    "    return a / b\n"
                )
            }
            xa_good = extract_v4_action_features(root, ws, good_edit, active_core_files=["core/divmod.py"])
            xa_bad = extract_v4_action_features(root, ws, ablated_edit, active_core_files=["core/divmod.py"])
            self.assertEqual(len(xa_good), V4_ACTION_DIM)
            self.assertEqual(len(xa_bad), V4_ACTION_DIM)
            self.assertEqual(xa_good[10], 0.0)  # guard_shrink_flag off
            self.assertEqual(xa_bad[10], 1.0)   # guard_shrink_flag triggered!
            self.assertGreater(xa_good[21], xa_bad[21])  # type_checks delta

    def test_analytic_gradients_match_finite_differences(self) -> None:
        rng = np.random.default_rng(7)
        Z = rng.standard_normal((12, 6))
        loss, grad_Z, _ = sigreg_loss_and_grad(Z, alpha_var=1.3, alpha_cov=0.8)
        self.assertGreater(loss, 0.0)
        eps = 1e-6
        num_grad_Z = np.zeros_like(Z)
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                Zp = Z.copy()
                Zm = Z.copy()
                Zp[i, j] += eps
                Zm[i, j] -= eps
                lp, _, _ = sigreg_loss_and_grad(Zp, alpha_var=1.3, alpha_cov=0.8)
                lm, _, _ = sigreg_loss_and_grad(Zm, alpha_var=1.3, alpha_cov=0.8)
                num_grad_Z[i, j] = (lp - lm) / (2.0 * eps)
        rel_sig = np.max(np.abs(grad_Z - num_grad_Z)) / max(1e-8, float(np.max(np.abs(num_grad_Z))))
        self.assertLess(rel_sig, 1e-5)

        for critic_to_enc in (False, True):
            with self.subTest(critic_grad_to_encoder=critic_to_enc):
                cfg = CodeJEPAConfig(
                    state_dim=6,
                    action_dim=5,
                    latent_dim=4,
                    hidden_dim=8,
                    weight_decay=0.0,
                    use_stop_grad=False,
                    critic_grad_to_encoder=critic_to_enc,
                    seed=19,
                )
                model = CodeJEPAModel(cfg)
                Xs = rng.standard_normal((6, 6))
                Xa = rng.standard_normal((6, 5))
                Xsn = rng.standard_normal((6, 6))
                yf = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
                pxs = rng.standard_normal((4, 6))
                pxap = rng.standard_normal((4, 5))
                pxan = rng.standard_normal((4, 5))

                _, grads = model.compute_losses_and_grads(Xs, Xa, Xsn, yf, pxs, pxap, pxan)
                for pname in ("W_e1", "W_e2", "W_p1", "W_p2", "W_c1", "W_c2"):
                    param = model.params[pname]
                    g_an = grads[pname]
                    # Check 8 coordinates per matrix deterministically
                    for r in range(min(2, param.shape[0])):
                        for c in range(min(4, param.shape[1])):
                            orig = param[r, c]
                            param[r, c] = orig + eps
                            mp, _ = model.compute_losses_and_grads(Xs, Xa, Xsn, yf, pxs, pxap, pxan)
                            param[r, c] = orig - eps
                            mm, _ = model.compute_losses_and_grads(Xs, Xa, Xsn, yf, pxs, pxap, pxan)
                            param[r, c] = orig
                            if not critic_to_enc and pname in ("W_e1", "W_e2", "W_p1", "W_p2"):
                                lp = mp["loss_pred"] + mp["loss_sigreg"]
                                lm = mm["loss_pred"] + mm["loss_sigreg"]
                            else:
                                lp = mp["total_loss"]
                                lm = mm["total_loss"]
                            num = (lp - lm) / (2.0 * eps)
                            an = g_an[r, c]
                            rel = abs(an - num) / max(1e-6, abs(num) + abs(an))
                            self.assertLess(rel, 1e-4, f"{pname}[{r},{c}] analytic={an} num={num}")

    def test_sigreg_prevents_representation_collapse(self) -> None:
        rng = np.random.default_rng(123)
        N = 48
        Xs = rng.standard_normal((N, V4_STATE_DIM)) * 0.4
        Xa = rng.standard_normal((N, V4_ACTION_DIM)) * 0.4
        Xsn = Xs + 0.3 * Xa[:, :V4_STATE_DIM] if V4_STATE_DIM <= V4_ACTION_DIM else np.hstack([Xs[:, :V4_ACTION_DIM] + 0.4 * Xa, Xs[:, V4_ACTION_DIM:]])
        transitions = [
            {
                "x_s": Xs[i].tolist(),
                "x_a": Xa[i].tolist(),
                "x_s_next": Xsn[i].tolist(),
                "hidden_passed": bool(i % 2 == 0),
            }
            for i in range(N)
        ]

        collapsed = CodeJEPAModel(
            CodeJEPAConfig(
                latent_dim=16,
                hidden_dim=32,
                lr=8e-3,
                lambda_sigreg=0.0,
                lambda_bce=0.0,
                lambda_rank=0.0,
                use_stop_grad=False,
                weight_decay=0.0,
                seed=7,
            )
        )
        collapsed.fit(transitions, epochs=120, batch_size=24)
        c_stats = collapsed.representation_metrics(transitions)

        healthy = CodeJEPAModel(
            CodeJEPAConfig(
                latent_dim=16,
                hidden_dim=32,
                lr=5e-3,
                lambda_sigreg=1.0,
                lambda_bce=0.0,
                lambda_rank=0.0,
                use_stop_grad=True,
                weight_decay=1e-4,
                seed=7,
            )
        )
        healthy.fit(transitions, epochs=120, batch_size=24)
        h_stats = healthy.representation_metrics(transitions)

        self.assertGreater(h_stats["eff_rank"], c_stats["eff_rank"] + 3.0)
        self.assertGreater(h_stats["eff_rank"], 10.0)
        self.assertGreater(h_stats["mean_var"], 0.3)

    def test_model_save_load_roundtrip_and_v4_latent_pruning(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "repo"
            state_dir = Path(tmp) / "state"
            weights_path = Path(tmp) / "weights.npz"
            _make_guard_repo(root)

            ws = StateEncoder().encode(root, goal="guard safe_ratio")
            xs = extract_v4_state_features(root, ws, focus_files=["core/divmod.py"])
            good_src = (
                "def safe_ratio(a: float, b: float) -> float | None:\n"
                "    if b is None or b == 0:\n"
                "        raise ValueError('bad divisor')\n"
                "    return a / b\n"
            )
            bad_src = "def safe_ratio(a, b):\n    return a - b\n"
            xa_pos = extract_v4_action_features(root, ws, {"core/divmod.py": good_src}, ["core/divmod.py"])
            xa_neg = extract_v4_action_features(root, ws, {"core/divmod.py": bad_src}, ["core/divmod.py"])

            transitions = [
                {"x_s": xs, "x_a": xa_pos, "x_s_next": xs, "hidden_passed": True},
                {"x_s": xs, "x_a": xa_neg, "x_s_next": xs, "hidden_passed": False},
            ] * 8
            pairs = [{"x_s": xs, "x_a_pos": xa_pos, "x_a_neg": xa_neg}] * 8

            model = CodeJEPAModel(CodeJEPAConfig(latent_dim=16, hidden_dim=32, lr=5e-3, seed=11))
            model.fit(transitions, pairs, epochs=80, batch_size=8)
            model.save(weights_path)
            loaded = CodeJEPAModel.load(weights_path)

            e_pos_orig, z_orig = model.predict_energy(xs, xa_pos)
            e_pos_load, z_load = loaded.predict_energy(xs, xa_pos)
            e_neg_load, _ = loaded.predict_energy(xs, xa_neg)
            self.assertAlmostEqual(e_pos_orig, e_pos_load, places=9)
            self.assertTrue(np.allclose(z_orig, z_load))
            self.assertLess(e_pos_load, e_neg_load)

            class _TwoCandMockLLM(LLMProvider):
                name = "v4-mock"

                def is_configured(self) -> bool:
                    return True

                def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
                    if "H-JEPA Macro Planner" in system_prompt:
                        return {"target_files": ["core/divmod.py"], "root_causes": ["missing guard"], "contract_checklist": []}
                    if "Counterfactual World Probe" in system_prompt:
                        return {"test_code": ""}
                    if "Angle A" in system_prompt:
                        return {"summary": "bad", "edits": {"core/divmod.py": bad_src}}
                    return {"summary": "good", "edits": {"core/divmod.py": good_src}}

            searcher = ShadowTreeSearcher(
                coder_provider=_TwoCandMockLLM(),
                state_dir=state_dir,
                max_rounds=1,
                fork_width=2,
                neural_jepa_weights=weights_path,
                latent_prune_top_k=1,
                mode_name="jepa_v4",
            )
            metrics = searcher.run(root, "v4-prune-test", "fix safe_ratio")
            self.assertEqual(metrics.mode, "jepa_v4")
            self.assertTrue(metrics.passed)
            self.assertEqual(metrics.static_short_circuits, 1)  # Pruned bad_src BEFORE sandbox!
            self.assertEqual(metrics.test_runs, 2)  # 1 baseline + 1 winning sandbox (not 3!)
            self.assertTrue((state_dir / "v4_surprise.jsonl").is_file())

    def test_v5_dual_channel_features_finite_and_sensitive(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_guard_repo(root)
            (root / "core" / "errors.py").write_text(
                "class CustomGuardError(ValueError):\n    pass\n",
                encoding="utf-8",
            )
            ws = StateEncoder().encode(root, goal="guard safe_ratio")
            xs = extract_v5_state_features(root, ws, pub_results={"test_ok": "pass"}, focus_files=["core/divmod.py"])
            self.assertEqual(len(xs), V5_STATE_DIM)
            self.assertTrue(all(math.isfinite(v) for v in xs))

            good_src = (
                "from core.errors import CustomGuardError\n\n"
                "def safe_ratio(a: float, b: float) -> float | None:\n"
                "    try:\n"
                "        if b is None or b == 0:\n"
                "            raise CustomGuardError('bad divisor')\n"
                "        return a / b\n"
                "    finally:\n"
                "        _ = a\n"
            )
            strip_finally_src = (
                "from core.errors import CustomGuardError\n\n"
                "def safe_ratio(a: float, b: float) -> float | None:\n"
                "    if b is None or b == 0:\n"
                "        return None\n"
                "    return a / b\n"
            )
            broken_syntax_src = "def safe_ratio(:\n    pass\n"

            xa_good = extract_v5_action_features(root, ws, {"core/divmod.py": good_src}, ["core/divmod.py"])
            xa_mirage = extract_v5_action_features(root, ws, {"core/divmod.py": strip_finally_src}, ["core/divmod.py"])
            xa_syntax = extract_v5_action_features(root, ws, {"core/divmod.py": broken_syntax_src}, ["core/divmod.py"])

            for vec in (xa_good, xa_mirage, xa_syntax):
                self.assertEqual(len(vec), V5_ACTION_DIM)
                self.assertTrue(all(math.isfinite(v) for v in vec))

            # Verify repo-exc-cov-delta (idx 24) and guard-density-delta (idx 25) and finally idiom delta (>good than mirage)
            self.assertGreater(xa_good[24], xa_mirage[24])
            self.assertGreater(xa_good[25], xa_mirage[25])
            self.assertNotEqual(xa_good[28:], xa_mirage[28:])

    def test_v5_dual_channel_weighted_gradients_match_finite_diff(self) -> None:
        rng = np.random.default_rng(31)
        eps = 1e-6
        cfg = CodeJEPAConfig(
            state_dim=22,
            action_dim=6,
            sem_state_dim=16,
            latent_dim=4,
            hidden_dim=12,
            weight_decay=0.0,
            use_stop_grad=False,
            critic_grad_to_encoder=True,
            critic_grad_scale=1.0,
            seed=23,
        )
        model = CodeJEPAModel(cfg)
        Xs = rng.standard_normal((6, 22))
        Xa = rng.standard_normal((6, 6))
        Xsn = rng.standard_normal((6, 22))
        yf = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
        pxs = rng.standard_normal((4, 22))
        pxap = rng.standard_normal((4, 6))
        pxan = rng.standard_normal((4, 6))
        pw = np.array([2.5, 1.0, 2.5, 1.0])

        _, grads = model.compute_losses_and_grads(
            Xs, Xa, Xsn, yf, pxs, pxap, pxan, pair_weights=pw, lambda_sigreg_override=0.25
        )
        for pname in ("W_es1", "W_em1", "W_e2", "W_p1", "W_p2", "W_c1", "W_c2", "b_es1", "b_em1"):
            param = model.params[pname]
            g_an = grads[pname]
            if param.ndim == 1:
                coords = [(i,) for i in range(min(4, param.shape[0]))]
            else:
                coords = [(r, c) for r in range(min(2, param.shape[0])) for c in range(min(3, param.shape[1]))]
            for idx in coords:
                orig = param[idx]
                param[idx] = orig + eps
                mp, _ = model.compute_losses_and_grads(
                    Xs, Xa, Xsn, yf, pxs, pxap, pxan, pair_weights=pw, lambda_sigreg_override=0.25
                )
                param[idx] = orig - eps
                mm, _ = model.compute_losses_and_grads(
                    Xs, Xa, Xsn, yf, pxs, pxap, pxan, pair_weights=pw, lambda_sigreg_override=0.25
                )
                param[idx] = orig
                num = (mp["total_loss"] - mm["total_loss"]) / (2.0 * eps)
                an = g_an[idx]
                rel = abs(an - num) / max(1e-6, abs(num) + abs(an))
                self.assertLess(rel, 1e-4, f"{pname}{idx} analytic={an} num={num}")

    def test_v5_annealed_two_stage_and_consolidate_surprise(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "repo"
            state_dir = Path(tmp) / "state"
            weights_path = Path(tmp) / "v5_weights.npz"
            _make_guard_repo(root)

            ws = StateEncoder().encode(root, goal="guard safe_ratio")
            xs = extract_v5_state_features(root, ws, focus_files=["core/divmod.py"])
            good_src = (
                "def safe_ratio(a: float, b: float) -> float | None:\n"
                "    if b is None or b == 0:\n"
                "        raise ValueError('bad divisor')\n"
                "    return a / b\n"
            )
            bad_src = "def safe_ratio(a, b):\n    return a - b\n"
            xa_pos = extract_v5_action_features(root, ws, {"core/divmod.py": good_src}, ["core/divmod.py"])
            xa_neg = extract_v5_action_features(root, ws, {"core/divmod.py": bad_src}, ["core/divmod.py"])

            transitions = [
                {"repo_name": "r1", "x_s": xs, "x_a": xa_pos, "x_s_next": xs, "hidden_passed": True, "pub_passed": True, "true_energy": 0.0},
                {"repo_name": "r1", "x_s": xs, "x_a": xa_neg, "x_s_next": xs, "hidden_passed": False, "pub_passed": False, "true_energy": 0.8},
            ] * 8
            pairs = [{"x_s": xs, "x_a_pos": xa_pos, "x_a_neg": xa_neg, "is_hard_mirage_pair": True}] * 8

            cfg = CodeJEPAConfig(
                state_dim=V5_STATE_DIM,
                action_dim=V5_ACTION_DIM,
                sem_state_dim=V5_SEM_STATE_DIM,
                latent_dim=16,
                hidden_dim=36,
                lr=4e-3,
                lambda_sigreg=0.40,
                lambda_sigreg_end=0.12,
                stage1_frac=0.5,
                critic_grad_scale=0.35,
                hard_mirage_weight=2.5,
                seed=17,
            )
            model = CodeJEPAModel(cfg)
            hist = model.fit(transitions, pairs, epochs=60, batch_size=8)
            self.assertEqual(len(hist), 60)
            model.save(weights_path)
            loaded = CodeJEPAModel.load(weights_path)
            self.assertEqual(loaded.cfg.sem_state_dim, V5_SEM_STATE_DIM)
            e_pos, z_p = loaded.predict_energy(xs, xa_pos)
            e_neg, _ = loaded.predict_energy(xs, xa_neg)
            self.assertLess(e_pos, e_neg)
            self.assertEqual(z_p.shape, (16,))

            # Online surprise consolidation test: introduce high-surprise false-negative Mirage outliers & verify surprise drops without collapse
            rng = np.random.default_rng(99)
            obs = [
                {
                    "repo_name": "r_new",
                    "x_s": (np.array(xs) + 0.05 * rng.standard_normal(V5_STATE_DIM)).tolist(),
                    "x_a": (np.array(xa_pos) + 0.05 * rng.standard_normal(V5_ACTION_DIM)).tolist(),
                    "x_s_next": (np.array(xs) + 0.05 * rng.standard_normal(V5_STATE_DIM)).tolist(),
                    "hidden_passed": False,
                    "pub_passed": True,
                    "true_energy": 0.9,
                }
                for _ in range(6)
            ]
            cstats = loaded.consolidate_surprise(obs, replay_transitions=transitions, steps=25, lr_scale=0.3)
            self.assertLess(cstats["mean_surprise_after"], cstats["mean_surprise_before"])
            self.assertGreater(cstats["eff_rank_after"], 2.0)

            class _V5MockLLM(LLMProvider):
                name = "v5-mock"

                def is_configured(self) -> bool:
                    return True

                def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
                    if "H-JEPA Macro Planner" in system_prompt:
                        return {"target_files": ["core/divmod.py"], "root_causes": ["missing guard"], "contract_checklist": []}
                    if "Counterfactual World Probe" in system_prompt:
                        return {"test_code": ""}
                    if "Angle A" in system_prompt:
                        return {"summary": "bad", "edits": {"core/divmod.py": bad_src}}
                    return {"summary": "good", "edits": {"core/divmod.py": good_src}}

            searcher = ShadowTreeSearcher(
                coder_provider=_V5MockLLM(),
                state_dir=state_dir,
                max_rounds=1,
                fork_width=2,
                neural_jepa_weights=weights_path,
                latent_prune_top_k=1,
                mode_name="jepa_v5",
            )
            self.assertTrue(searcher._uses_v5_neural())
            metrics = searcher.run(root, "v5-prune-test", "fix safe_ratio")
            self.assertTrue(metrics.passed)
            self.assertEqual(metrics.static_short_circuits, 1)

    def test_v5_delta_sigreg_and_rmsnorm_delta_critic_finite_diff(self) -> None:
        rng = np.random.default_rng(77)
        eps = 1e-6
        cfg = CodeJEPAConfig(
            state_dim=10,
            action_dim=6,
            latent_dim=4,
            hidden_dim=10,
            weight_decay=0.0,
            lambda_sigreg=0.25,
            lambda_delta_sigreg=0.35,
            use_stop_grad=False,
            critic_grad_to_encoder=True,
            critic_grad_scale=1.0,
            critic_mode="delta_action",
            seed=29,
        )
        model = CodeJEPAModel(cfg)
        Xs = rng.standard_normal((6, 10))
        Xa = rng.standard_normal((6, 6))
        Xsn = rng.standard_normal((6, 10))
        yf = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
        pxs = rng.standard_normal((4, 10))
        pxap = rng.standard_normal((4, 6))
        pxan = rng.standard_normal((4, 6))
        pw = np.array([2.5, 1.0, 2.5, 1.0])

        _, grads = model.compute_losses_and_grads(Xs, Xa, Xsn, yf, pxs, pxap, pxan, pair_weights=pw)
        for pname in ("W_e1", "W_e2", "W_p1", "W_p2", "W_c1", "W_c2"):
            param = model.params[pname]
            g_an = grads[pname]
            for r in range(min(2, param.shape[0])):
                for c in range(min(3, param.shape[1])):
                    orig = param[r, c]
                    param[r, c] = orig + eps
                    mp, _ = model.compute_losses_and_grads(Xs, Xa, Xsn, yf, pxs, pxap, pxan, pair_weights=pw)
                    param[r, c] = orig - eps
                    mm, _ = model.compute_losses_and_grads(Xs, Xa, Xsn, yf, pxs, pxap, pxan, pair_weights=pw)
                    param[r, c] = orig
                    num = (mp["total_loss"] - mm["total_loss"]) / (2.0 * eps)
                    an = g_an[r, c]
                    rel = abs(an - num) / max(1e-6, abs(num) + abs(an))
                    self.assertLess(rel, 1e-4, f"{pname}[{r},{c}] analytic={an} num={num}")

        # Verify V5-Struct (32, 28) checkpoint auto-dispatch in ShadowTreeSearcher
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "repo"
            weights_path = Path(tmp) / "v5_struct.npz"
            _make_guard_repo(root)
            ws = StateEncoder().encode(root, goal="guard safe_ratio")
            xs = extract_v5_struct_state_features(root, ws, focus_files=["core/divmod.py"])
            xa = extract_v5_struct_action_features(root, ws, {"core/divmod.py": (root / "core" / "divmod.py").read_text()}, ["core/divmod.py"])
            self.assertEqual(len(xs), V5_STRUCT_STATE_DIM)
            self.assertEqual(len(xa), V5_STRUCT_ACTION_DIM)
            m32 = CodeJEPAModel(
                CodeJEPAConfig(
                    state_dim=V5_STRUCT_STATE_DIM,
                    action_dim=V5_STRUCT_ACTION_DIM,
                    latent_dim=8,
                    hidden_dim=16,
                    lambda_delta_sigreg=0.35,
                    critic_mode="delta_action",
                    seed=12,
                )
            )
            m32.save(weights_path)

            class _NoopMock(LLMProvider):
                name = "noop"
                def is_configured(self) -> bool:
                    return True
                def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
                    return {}

            searcher = ShadowTreeSearcher(coder_provider=_NoopMock(), neural_jepa_weights=weights_path, mode_name="jepa_v5")
            self.assertTrue(searcher._uses_v5_neural())
            self.assertEqual(len(searcher._extract_neural_state(root, ws, {}, ["core/divmod.py"])), V5_STRUCT_STATE_DIM)
            self.assertEqual(len(searcher._extract_neural_action(root, ws, {"core/divmod.py": "pass\n"}, ["core/divmod.py"])), V5_STRUCT_ACTION_DIM)

    def test_runner_jepa_v5_mode_loads_delta_critic_and_logs_vectors(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "repo"
            state_dir = Path(tmp) / "state"
            weights_path = Path(tmp) / "v5_delta.npz"
            _make_guard_repo(root)

            good_src = (
                "def safe_ratio(a: float, b: float) -> float | None:\n"
                "    if b is None or b == 0:\n"
                "        raise ValueError('bad divisor')\n"
                "    return a / b\n"
            )
            ws = StateEncoder().encode(root, goal="guard safe_ratio")
            xs = extract_v4_state_features(root, ws, focus_files=["core/divmod.py"])
            xa = extract_v4_action_features(root, ws, {"core/divmod.py": good_src}, ["core/divmod.py"])

            m = CodeJEPAModel(
                CodeJEPAConfig(
                    state_dim=V4_STATE_DIM,
                    action_dim=V4_ACTION_DIM,
                    latent_dim=8,
                    hidden_dim=16,
                    lambda_sigreg=0.25,
                    lambda_delta_sigreg=0.35,
                    critic_mode="delta_action",
                    seed=5,
                )
            )
            m.fit(
                [{"x_s": xs, "x_a": xa, "x_s_next": xs, "hidden_passed": True}] * 4,
                epochs=5,
                batch_size=4,
            )
            m.save(weights_path)

            class _RunnerV5MockLLM(LLMProvider):
                name = "runner-v5-mock"

                def is_configured(self) -> bool:
                    return True

                def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
                    if "H-JEPA Macro Planner" in system_prompt:
                        return {"target_files": ["core/divmod.py"], "root_causes": ["guard"], "contract_checklist": []}
                    if "Counterfactual World Probe" in system_prompt:
                        return {"test_code": ""}
                    return {"summary": "good", "edits": {"core/divmod.py": good_src}}

            runner = CodingAgentRunner(
                coder_provider=_RunnerV5MockLLM(),
                state_dir=state_dir,
                v3_max_rounds=1,
                v3_fork_width=2,
                v5_weights_path=weights_path,
            )
            metrics = runner.run(root, "v5-runner-test", "fix safe_ratio", mode="jepa_v5")
            self.assertEqual(metrics.mode, "jepa_v5")
            self.assertTrue(metrics.passed)
            rows = [
                json.loads(ln)
                for ln in (state_dir / "v4_surprise.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertGreaterEqual(len(rows), 1)
            self.assertEqual(rows[0]["mode"], "jepa_v5")
            self.assertEqual(rows[0]["neural_state_dim"], V4_STATE_DIM)
            self.assertEqual(len(rows[0]["x_s_neural"]), V4_STATE_DIM)
            self.assertEqual(len(rows[0]["x_a_neural"]), V4_ACTION_DIM)

    def test_v6_semantic_diff_features_detect_operator_flips_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_guard_repo(root)
            (root / "core" / "divmod.py").write_text(
                "def bounded_ok(items, limit):\n"
                "    items.clear()\n"
                "    if len(items) < limit and limit > 0:\n"
                "        return True\n"
                "    return False\n",
                encoding="utf-8",
            )
            ws = StateEncoder().encode(root, goal="operator polarity and cleanup")
            xs = extract_v6_state_features(root, ws, focus_files=["core/divmod.py"])
            self.assertEqual(len(xs), V6_STATE_DIM)
            self.assertTrue(all(math.isfinite(v) for v in xs))

            base_src = (root / "core" / "divmod.py").read_text(encoding="utf-8")
            flip_le_or_src = (
                "def bounded_ok(items, limit):\n"
                "    if len(items) <= limit or limit >= 0:\n"
                "        return True\n"
                "    return False\n"
            )
            # V4 cannot see < vs <= or and vs or operator polarity shifts; V6 must clearly separate them!
            xa_base = extract_v6_action_features(root, ws, {"core/divmod.py": base_src}, ["core/divmod.py"])
            xa_flip = extract_v6_action_features(root, ws, {"core/divmod.py": flip_le_or_src}, ["core/divmod.py"])
            self.assertEqual(len(xa_base), V6_ACTION_DIM)
            self.assertEqual(len(xa_flip), V6_ACTION_DIM)
            self.assertTrue(all(math.isfinite(v) for v in xa_flip))
            self.assertGreater(xa_flip[24], xa_base[24])  # strict -> inclusive delta
            self.assertLess(xa_flip[26], xa_base[26])     # and -> or delta
            self.assertLess(xa_flip[30], xa_base[30])     # removed .clear() cleanup_hygiene_delta
            self.assertGreater(xa_flip[34], 0.0)          # changed_func_ratio

    def test_v6_stress_probe_gate_catches_mirage_and_triggers_round2_fix(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "repo"
            state_dir = Path(tmp) / "state"
            _make_guard_repo(root)
            (root / "core" / "divmod.py").write_text(
                "def safe_ratio(a: float, b: float) -> float:\n"
                "    return a - b\n",
                encoding="utf-8",
            )

            # Mirage fixes 10/2 but crashes with ZeroDivisionError when b==0, which only stress probe checks!
            mirage_src = (
                "def safe_ratio(a: float, b: float) -> float | None:\n"
                "    if b is None:\n"
                "        raise ValueError('none')\n"
                "    return a / b\n"
            )
            repaired_src = (
                "def safe_ratio(a: float, b: float) -> float | None:\n"
                "    if b is None or b == 0:\n"
                "        raise ValueError('bad')\n"
                "    return a / b\n"
            )

            class _StressGateLLM(LLMProvider):
                name = "v6-stress-mock"
                round_counter = 0

                def is_configured(self) -> bool:
                    return True

                def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
                    if "H-JEPA Macro Planner" in system_prompt:
                        return {"target_files": ["core/divmod.py"], "root_causes": ["missing guard"], "contract_checklist": []}
                    if "adversarial post-pass verifier" in system_prompt:
                        # Assert Round-1 mirage code never appears in pre_patch_core_files prompt (anti-circular!)
                        assert "raise ValueError('none')" not in user_prompt
                        return {
                            "test_code": (
                                "import unittest\n"
                                "from core.divmod import safe_ratio\n\n"
                                "class TestStressGate(unittest.TestCase):\n"
                                "    def test_stress_zero_divisor(self):\n"
                                "        with self.assertRaises(ValueError):\n"
                                "            safe_ratio(10, 0)\n"
                            )
                        }
                    if "Counterfactual World Probe" in system_prompt:
                        return {
                            "test_code": (
                                "import unittest\n"
                                "from core.divmod import safe_ratio\n\n"
                                "class TestStep0Probe(unittest.TestCase):\n"
                                "    def test_none_guard(self):\n"
                                "        with self.assertRaises(ValueError):\n"
                                "            safe_ratio(10, None)\n"
                            )
                        }
                    if "ADVERSARIAL STRESS GATE MIRAGE DETECTED" in user_prompt:
                        return {"summary": "repaired after stress gate", "edits": {"core/divmod.py": repaired_src}}
                    return {"summary": "mirage round 1", "edits": {"core/divmod.py": mirage_src}}

            searcher = ShadowTreeSearcher(
                coder_provider=_StressGateLLM(),
                state_dir=state_dir,
                max_rounds=3,
                fork_width=1,
                enable_adversarial_stress_gate=True,
                mode_name="jepa_v6",
            )
            metrics = searcher.run(root, "stress-gate-test", "fix safe_ratio")
            self.assertTrue(metrics.passed)
            self.assertIn("b == 0", (root / "core" / "divmod.py").read_text(encoding="utf-8"))
            traj = [json.loads(l) for l in (state_dir / "trajectories.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertTrue(any(r.get("kind") == "v6_stress_gate_mirage_caught" for r in traj))

    def test_v6_stress_probe_gate_preserves_best_snapshot_on_round2_failure(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "repo"
            state_dir = Path(tmp) / "state"
            _make_guard_repo(root)
            (root / "core" / "divmod.py").write_text(
                "def safe_ratio(a: float, b: float) -> float:\n"
                "    return a - b\n",
                encoding="utf-8",
            )
            good_pub_src = "def safe_ratio(a: float, b: float) -> float:\n    return a / b\n"
            broken_round2_src = "def safe_ratio(a: float, b: float) -> float:\n    return 0.0\n"  # breaks unit_price(10, 2)==5.0!

            class _RegressionRound2LLM(LLMProvider):
                name = "v6-regress-mock"

                def is_configured(self) -> bool:
                    return True

                def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
                    if "H-JEPA Macro Planner" in system_prompt:
                        return {"target_files": ["core/divmod.py"], "root_causes": ["wrong op"], "contract_checklist": []}
                    if "adversarial post-pass verifier" in system_prompt:
                        return {
                            "test_code": (
                                "import unittest\nfrom core.divmod import safe_ratio\n"
                                "class TS(unittest.TestCase):\n"
                                "    def test_stress_zero(self):\n"
                                "        with self.assertRaises(ValueError):\n"
                                "            safe_ratio(10, 0)\n"
                            )
                        }
                    if "Counterfactual World Probe" in system_prompt:
                        return {"test_code": ""}
                    if "ADVERSARIAL STRESS GATE" in user_prompt:
                        return {"summary": "bad regression", "edits": {"core/divmod.py": broken_round2_src}}
                    return {"summary": "pub ok", "edits": {"core/divmod.py": good_pub_src}}

            searcher = ShadowTreeSearcher(
                coder_provider=_RegressionRound2LLM(),
                state_dir=state_dir,
                max_rounds=2,
                fork_width=1,
                enable_adversarial_stress_gate=True,
                mode_name="jepa_v6",
            )
            metrics = searcher.run(root, "stress-regress-test", "fix safe_ratio")
            self.assertTrue(metrics.passed)  # best_snapshot preserved (unit_price(10, 2) == 5.0)!
            self.assertIn("a / b", (root / "core" / "divmod.py").read_text(encoding="utf-8"))

    def test_v6_runner_mode_loads_v6_weights(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "repo"
            state_dir = Path(tmp) / "state"
            weights_path = Path(tmp) / "v6_weights.npz"
            _make_guard_repo(root)
            good_src = "def safe_ratio(a, b):\n    return a / b\n"
            ws = StateEncoder().encode(root, goal="fix")
            xs = extract_v6_state_features(root, ws, focus_files=["core/divmod.py"])
            xa = extract_v6_action_features(root, ws, {"core/divmod.py": good_src}, ["core/divmod.py"])
            m = CodeJEPAModel(
                CodeJEPAConfig(
                    state_dim=V6_STATE_DIM,
                    action_dim=V6_ACTION_DIM,
                    latent_dim=8,
                    hidden_dim=16,
                    lambda_sigreg=0.25,
                    lambda_delta_sigreg=0.35,
                    critic_mode="delta_action",
                    seed=3,
                )
            )
            m.fit([{"x_s": xs, "x_a": xa, "x_s_next": xs, "hidden_passed": True}] * 4, epochs=5, batch_size=4)
            m.save(weights_path)

            class _MockV6RunnerLLM(LLMProvider):
                name = "v6-runner-mock"
                def is_configured(self) -> bool:
                    return True
                def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
                    if "H-JEPA Macro Planner" in system_prompt:
                        return {"target_files": ["core/divmod.py"], "root_causes": ["op"], "contract_checklist": []}
                    if "adversarial post-pass verifier" in system_prompt:
                        return {"test_code": ""}
                    if "Counterfactual World Probe" in system_prompt:
                        return {"test_code": ""}
                    return {"summary": "good", "edits": {"core/divmod.py": good_src}}

            runner = CodingAgentRunner(
                coder_provider=_MockV6RunnerLLM(),
                state_dir=state_dir,
                v3_max_rounds=2,
                v3_fork_width=1,
                v6_weights_path=weights_path,
            )
            metrics = runner.run(root, "v6-runner-test", "fix safe_ratio", mode="jepa_v6")
            self.assertEqual(metrics.mode, "jepa_v6")
            self.assertTrue(metrics.passed)
            rows = [json.loads(l) for l in (state_dir / "v4_surprise.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(rows[0]["neural_state_dim"], V6_STATE_DIM)
            self.assertEqual(len(rows[0]["x_a_neural"]), V6_ACTION_DIM)


if __name__ == "__main__":
    unittest.main()
