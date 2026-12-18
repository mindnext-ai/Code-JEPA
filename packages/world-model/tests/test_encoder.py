"""Tests for StateEncoder (Python AST + TS/JS symbol & dependency extraction)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jepa_world_model.encoder import StateEncoder


class TestStateEncoder(unittest.TestCase):
    def test_encodes_python_and_ts_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "core").mkdir()
            (root / "core" / "auth.py").write_text(
                "def verify_token(token: str) -> bool:\n"
                "    return bool(token)\n\n"
                "class AuthService:\n"
                "    def check(self) -> bool:\n"
                "        return True\n",
                encoding="utf-8",
            )
            (root / "api.py").write_text(
                "from core.auth import verify_token\n\n"
                "def login(t: str) -> bool:\n"
                "    return verify_token(t)\n",
                encoding="utf-8",
            )
            (root / "web.ts").write_text(
                "import { helper } from './helper.ts'\n"
                "export function renderApp(): string { return helper() }\n",
                encoding="utf-8",
            )
            (root / "helper.ts").write_text(
                "export const helper = () => 'ok'\n",
                encoding="utf-8",
            )
            # Ignored directories must not enter the repo_map
            (root / "node_modules").mkdir()
            (root / "node_modules" / "junk.js").write_text("export const x = 1\n", encoding="utf-8")

            encoder = StateEncoder()
            ws = encoder.encode(
                root,
                goal="Test encoding",
                invariants=["Keep verify_token compatible"],
                inspected_files=[str(root / "api.py")],
            )

            self.assertIn("core/auth.py", ws.repo_map)
            self.assertIn("api.py", ws.repo_map)
            self.assertIn("web.ts", ws.repo_map)
            self.assertNotIn("node_modules/junk.js", ws.repo_map)

            auth_syms = {s.name for s in ws.repo_map["core/auth.py"]}
            self.assertEqual(auth_syms, {"verify_token", "AuthService"})
            self.assertIn("core/auth.py", ws.dependency_graph["api.py"])
            self.assertIn("api.py", ws.dependents_graph["core/auth.py"])
            self.assertIn("helper.ts", ws.dependency_graph["web.ts"])
            self.assertIn("web.ts", ws.dependents_graph["helper.ts"])
            self.assertEqual(ws.inspected_files, ["api.py"])
            self.assertTrue(len(ws.state_hash) == 64)


if __name__ == "__main__":
    unittest.main()
