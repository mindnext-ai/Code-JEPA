"""Offline unit tests for JEPA V2: Focused Subgraph Brief, ShadowForkEvaluator, and Fast Runner."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any

from jepa_world_model.config import GateConfig, LLMConfig, WorldModelConfig
from jepa_world_model.encoder import StateEncoder
from jepa_world_model.engine import JEPAWorldModelEngine
from jepa_world_model.llm.base import LLMProvider
from jepa_world_model.runner import CodingAgentRunner
from jepa_world_model.shadow import ShadowCandidate, ShadowForkEvaluator


class ForbiddenCloudLLM(LLMProvider):
    name = "forbidden-cloud"

    def __init__(self) -> None:
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        self.calls += 1
        raise AssertionError("Cloud LLM predictor should not be called when use_llm_predictor=False")


class ScriptedV2Coder(LLMProvider):
    name = "scripted-v2"

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self._script = list(script)
        self.calls = 0
        self.seen_prompts: list[str] = []

    def is_configured(self) -> bool:
        return True

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        self.seen_prompts.append(user_prompt)
        if self.calls >= len(self._script):
            return {"tool": "finish", "args": {"summary": "done"}}
        item = self._script[self.calls]
        self.calls += 1
        return item


class TestJepaV2(unittest.TestCase):
    def test_focused_brief_surfaces_core_and_excludes_decoys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "core").mkdir()
            (root / "utils").mkdir()
            (root / "tests").mkdir()
            (root / "core" / "__init__.py").write_text("", encoding="utf-8")
            (root / "utils" / "__init__.py").write_text("", encoding="utf-8")
            (root / "tests" / "__init__.py").write_text("", encoding="utf-8")

            (root / "core" / "router.py").write_text("def route(path: str) -> str:\n    return path\n", encoding="utf-8")
            (root / "caller.py").write_text("from core.router import route\ndef go(): return route('/')\n", encoding="utf-8")
            (root / "utils" / "unrelated_decoy.py").write_text("def noop(): return 42\n", encoding="utf-8")
            (root / "tests" / "test_router.py").write_text(
                "import unittest\nfrom core.router import route\n"
                "class T(unittest.TestCase):\n"
                "    def test_route(self): self.assertEqual(route('/a/'), '/a')\n",
                encoding="utf-8",
            )

            enc = StateEncoder()
            ws = enc.encode(root, goal="Normalize trailing slashes in core/router.py")
            brief, surfaced = enc.build_focused_brief(
                root,
                ws,
                goal="Normalize trailing slashes in core/router.py",
                test_output="FAIL: test_route (tests.test_router.T.test_route)",
                max_files=4,
            )
            self.assertIn("tests/test_router.py", surfaced)
            self.assertIn("core/router.py", surfaced)
            self.assertIn("caller.py", surfaced)
            self.assertNotIn("utils/unrelated_decoy.py", surfaced)
            self.assertIn("Focused Subgraph Code Excerpts", brief)

    def test_shadow_fork_evaluator_picks_winner_and_protects_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig_code = "def add(a: int, b: int) -> int:\n    return a - b\n"
            (root / "calc.py").write_text(orig_code, encoding="utf-8")
            (root / "test_calc.py").write_text(
                "import unittest\nfrom calc import add\n"
                "class T(unittest.TestCase):\n"
                "    def test_zero(self): self.assertEqual(add(5, 0), 5)\n"
                "    def test_pos(self): self.assertEqual(add(2, 3), 5)\n",
                encoding="utf-8",
            )

            evaluator = ShadowForkEvaluator()
            # 1. If ALL candidates regress or have syntax error -> applied=False, workspace untouched!
            bad_res = evaluator.evaluate_candidates(
                root,
                [
                    ShadowCandidate("syn", "syntax error", {"calc.py": "def add(:\n"}),
                    ShadowCandidate("reg", "breaks test_zero", {"calc.py": "def add(a, b): return 0\n"}),
                ],
                auto_apply=True,
            )
            self.assertFalse(bad_res.applied)
            self.assertIsNone(bad_res.winner_id)
            self.assertEqual((root / "calc.py").read_text(encoding="utf-8"), orig_code)

            # 2. Mixed candidates: broken vs valid -> valid wins and is applied atomically!
            mix_res = evaluator.evaluate_candidates(
                root,
                [
                    ShadowCandidate("bad", "still buggy", {"calc.py": "def add(a, b): return a * b\n"}),
                    ShadowCandidate("good", "fixed add", {"calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n"}),
                ],
                auto_apply=True,
            )
            self.assertTrue(mix_res.applied)
            self.assertEqual(mix_res.winner_id, "good")
            self.assertIn("return a + b", (root / "calc.py").read_text(encoding="utf-8"))

    def test_engine_fast_local_mode_and_server_shadow_eval(self) -> None:
        from jepa_world_model.server import create_http_server

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "m.py").write_text("def val(): return 1\n", encoding="utf-8")
            (root / "test_m.py").write_text(
                "import unittest\nfrom m import val\n"
                "class T(unittest.TestCase):\n"
                "    def test_val(self): self.assertEqual(val(), 2)\n",
                encoding="utf-8",
            )

            cfg = WorldModelConfig(use_llm_predictor=False, llm=LLMConfig(provider="heuristic"), gate=GateConfig())
            engine = JEPAWorldModelEngine(config=cfg)
            # Replace llm_provider with one that raises if predict_and_gate tries to call it
            forbidden = ForbiddenCloudLLM()
            engine.llm_provider = forbidden

            engine.encode("s-fast", root, goal="Return 2 in m.py", inspected_files=["m.py"])
            _, pred, _ = engine.predict_and_gate(
                "s-fast",
                {"tool_name": "write_file", "arguments": {"path": "m.py"}},
                root,
            )
            self.assertEqual(forbidden.calls, 0)
            self.assertEqual(pred.provider_used, "static-short-circuit")

            server, _ = create_http_server(host="127.0.0.1", port=0, engine=engine)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/shadow-eval",
                    data=json.dumps({
                        "session_id": "s-fast",
                        "repo_root": str(root),
                        "auto_apply": True,
                        "candidates": [
                            {"candidate_id": "c1", "summary": "fix", "edits": {"m.py": "def val(): return 2\n"}},
                        ],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["applied"])
                self.assertEqual(body["winner_id"], "c1")
            finally:
                server.shutdown()
                server.server_close()

    def test_v2_runner_solves_in_two_steps_with_shadow_fork_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "auth.py").write_text("def ok(t: str) -> bool: return t == 'x'\n", encoding="utf-8")
            (root / "test_auth.py").write_text(
                "import unittest\nfrom auth import ok\n"
                "class T(unittest.TestCase):\n"
                "    def test_x(self): self.assertTrue(ok('x'))\n"
                "    def test_y(self): self.assertTrue(ok('y'))\n",
                encoding="utf-8",
            )

            coder = ScriptedV2Coder([
                {
                    "tool": "shadow_fork_apply",
                    "args": {
                        "candidates": [
                            {"candidate_id": "brk", "summary": "breaks test_x", "edits": {"auth.py": "def ok(t: str) -> bool: return t == 'y'\n"}},
                            {"candidate_id": "win", "summary": "allows x and y", "edits": {"auth.py": "def ok(t: str) -> bool: return t in ('x', 'y')\n"}},
                        ]
                    },
                },
                {"tool": "finish", "args": {"summary": "solved via shadow fork"}},
            ])

            cfg = WorldModelConfig(use_llm_predictor=False, llm=LLMConfig(provider="heuristic"), gate=GateConfig())
            runner = CodingAgentRunner(coder_provider=coder, world_model_config=cfg, max_steps=5)
            metrics = runner.run(root, "v2-fast", "Allow both x and y in auth.py", mode="jepa")

            self.assertTrue(metrics.passed)
            self.assertEqual(metrics.steps, 2)
            self.assertEqual(metrics.fork_calls, 1)
            self.assertEqual(metrics.predictor_llm_calls, 0)
            self.assertIn("jepa_focused_brief", coder.seen_prompts[0])


if __name__ == "__main__":
    unittest.main()
