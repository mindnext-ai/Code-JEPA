"""Unit tests for the zero-dependency Code-JEPA V3.1 stdio MCP server."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from jepa_world_model.mcp_server import (
    CodeJepaMCPServer,
    GuardHttpBackend,
    evaluate_write_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MCP_SCRIPT = REPO_ROOT / "scripts" / "code_jepa_mcp_server.py"


class _MockGuardState:
    def __init__(self, expected_token: str = "") -> None:
        self.expected_token = expected_token
        self.last_auth: str = ""
        self.last_paths: list[str] = []


def _start_mock_guard(expected_token: str = "") -> tuple[ThreadingHTTPServer, _MockGuardState, str]:
    state = _MockGuardState(expected_token=expected_token)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization") or ""
            state.last_auth = auth
            if state.expected_token and auth != f"Bearer {state.expected_token}":
                self._send(401, {"ok": False, "error": "unauthorized"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            state.last_paths.append(f"GET {self.path}")
            if not self._check_auth():
                return
            if self.path == "/health":
                self._send(200, {
                    "ok": True,
                    "rtx4060_guard": {
                        "v30_checkpoint": "v3.1_code_cal_noisy_or",
                        "device": "mock-cpu",
                    },
                })
                return
            self._send(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            state.last_paths.append(f"POST {self.path}")
            if not self._check_auth():
                return
            ln = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(ln).decode("utf-8") or "{}")
            if self.path == "/world-v3/predict":
                if isinstance(body.get("patches"), list):
                    ranked = []
                    for i, item in enumerate(body["patches"], 1):
                        bad = "except Exception" in item["diff"] or "overflow:hidden" in item["diff"]
                        ranked.append({
                            "name": item["name"],
                            "combined_risk": 0.96 if bad else 0.08,
                            "neural_risk": 0.91 if bad else 0.08,
                            "epi_std": 1.2,
                            "l1_flags": ["silent_except"] if "except Exception" in item["diff"] else [],
                            "hard_block": False,
                            "event_modality": "code",
                            "rank": i,
                        })
                    ranked.sort(key=lambda x: x["combined_risk"])
                    for idx, it in enumerate(ranked, 1):
                        it["rank"] = idx
                    self._send(200, {"ok": True, "ranked": ranked})
                    return
                diff = str(body.get("diff") or "")
                mod = str(body.get("event_modality") or "code")
                if "css_clip" in diff:
                    self._send(200, {
                        "ok": True,
                        "combined_risk": 0.98,
                        "neural_risk": 0.95,
                        "epi_std": 1.4,
                        "l1_flags": ["css_clip"],
                        "hard_block": False,
                        "event_modality": "dom",
                    })
                elif "neural_only_dom" in diff:
                    self._send(200, {
                        "ok": True,
                        "combined_risk": 0.85,
                        "neural_risk": 0.85,
                        "epi_std": 1.6,
                        "l1_flags": [],
                        "hard_block": False,
                        "event_modality": "dom",
                    })
                else:
                    self._send(200, {
                        "ok": True,
                        "combined_risk": 0.02,
                        "neural_risk": 0.02,
                        "epi_std": 1.1,
                        "l1_flags": [],
                        "hard_block": False,
                        "event_modality": "dom" if mod == "dom" else "code",
                    })
                return
            if self.path == "/world-v3/plan":
                cands = list(body.get("candidate_diffs") or [])
                safe = [c["name"] for c in cands if "bad" not in c["name"]]
                actions = safe[: int(body.get("horizon") or 2)]
                best = {
                    "actions": actions,
                    "plan_score": 0.12,
                    "max_risk": 0.05,
                    "any_hard_block": False,
                    "l1_flags": [],
                    "step_epis": [1.1] * len(actions),
                }
                self._send(200, {"ok": True, "incomplete": False, "best_plan": best, "plans": [best]})
                return
            self._send(404, {"ok": False, "error": "not_found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    return srv, state, f"http://127.0.0.1:{port}"


class TestCodeJepaMCPServer(unittest.TestCase):
    def setUp(self) -> None:
        self.srv, self.state, self.url = _start_mock_guard(expected_token="secret-tok")
        self.mcp = CodeJepaMCPServer(GuardHttpBackend(self.url, auth_token="secret-tok", timeout_sec=5.0))

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()

    def test_write_policy_ask_verify_vs_deny(self) -> None:
        unflagged_dom = {"combined_risk": 0.85, "neural_risk": 0.85, "epi_std": 1.2, "l1_flags": [], "hard_block": False, "event_modality": "dom"}
        p_ask = evaluate_write_policy(unflagged_dom, dom_neural_only_policy="ask_verify")
        self.assertEqual(p_ask["action"], "ask")
        self.assertTrue(p_ask["needs_post_verify"])

        p_deny = evaluate_write_policy(unflagged_dom, dom_neural_only_policy="deny")
        self.assertEqual(p_deny["action"], "deny")

        flagged_dom = {**unflagged_dom, "l1_flags": ["css_clip"]}
        self.assertEqual(evaluate_write_policy(flagged_dom, dom_neural_only_policy="ask_verify")["action"], "deny")

        hb_dom = {**unflagged_dom, "hard_block": True}
        self.assertEqual(evaluate_write_policy(hb_dom, dom_neural_only_policy="ask_verify")["action"], "deny")

        ood_low = {"combined_risk": 0.1, "neural_risk": 0.1, "epi_std": 3.5, "l1_flags": [], "hard_block": False, "event_modality": "code"}
        p_ood = evaluate_write_policy(ood_low)
        self.assertEqual(p_ood["action"], "allow")
        self.assertTrue(p_ood["needs_post_verify"])
        self.assertTrue(p_ood["ood_flagged"])

    def test_jsonrpc_lifecycle_and_errors(self) -> None:
        r_init = self.mcp.handle_message({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
        })
        assert r_init is not None
        self.assertEqual(r_init["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(r_init["result"]["serverInfo"]["version"], "3.1.0")

        self.assertIsNone(self.mcp.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        r_ping = self.mcp.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert r_ping is not None
        self.assertEqual(r_ping["result"], {})

        r_list = self.mcp.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        assert r_list is not None
        names = [t["name"] for t in r_list["result"]["tools"]]
        self.assertEqual(names, ["jepa_health", "jepa_predict_write", "jepa_rank_patches", "jepa_plan_sequence"])

        self.assertEqual(self.mcp.handle_message({"jsonrpc": "2.0", "id": 4, "method": "no/such"})["error"]["code"], -32601)
        self.assertEqual(self.mcp.handle_message({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "unknown"}})["error"]["code"], -32602)
        self.assertEqual(self.mcp.handle_message({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "jepa_predict_write", "arguments": {}}})["error"]["code"], -32602)
        self.assertEqual(self.mcp.handle_message({"id": 7, "method": "ping"})["error"]["code"], -32600)

        out = io.StringIO()
        self.mcp.serve_stdio(io.StringIO("{not-json\n"), out)
        self.assertEqual(json.loads(out.getvalue())["error"]["code"], -32700)

    def test_all_four_tools_and_auth_header(self) -> None:
        # 1. jepa_health
        rh = self.mcp.handle_message({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "jepa_health", "arguments": {}}})
        self.assertEqual(self.state.last_auth, "Bearer secret-tok")
        self.assertEqual(rh["result"]["structuredContent"]["rtx4060_guard"]["v30_checkpoint"], "v3.1_code_cal_noisy_or")

        # 2. jepa_predict_write (ask_verify vs deny)
        r_esc = self.mcp.handle_message({
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": {"name": "jepa_predict_write", "arguments": {"diff": "neural_only_dom", "event_modality": "dom"}},
        })
        self.assertEqual(r_esc["result"]["structuredContent"]["policy"]["action"], "ask")

        r_blk = self.mcp.handle_message({
            "jsonrpc": "2.0", "id": 12, "method": "tools/call",
            "params": {"name": "jepa_predict_write", "arguments": {"diff": "neural_only_dom", "event_modality": "dom", "dom_neural_only_policy": "deny"}},
        })
        self.assertEqual(r_blk["result"]["structuredContent"]["policy"]["action"], "deny")

        r_l1 = self.mcp.handle_message({
            "jsonrpc": "2.0", "id": 13, "method": "tools/call",
            "params": {"name": "jepa_predict_write", "arguments": {"diff": "css_clip", "event_modality": "dom"}},
        })
        self.assertEqual(r_l1["result"]["structuredContent"]["policy"]["action"], "deny")

        # 3. jepa_rank_patches (empty + normal + all-blocked fallback)
        r_empty = self.mcp.handle_message({
            "jsonrpc": "2.0", "id": 14, "method": "tools/call",
            "params": {"name": "jepa_rank_patches", "arguments": {"patches": []}},
        })
        self.assertIsNone(r_empty["result"]["structuredContent"]["selected"])

        r_rank = self.mcp.handle_message({
            "jsonrpc": "2.0", "id": 15, "method": "tools/call",
            "params": {
                "name": "jepa_rank_patches",
                "arguments": {
                    "patches": [
                        {"name": "bad", "diff": "except Exception: pass"},
                        {"name": "good", "diff": "+if x is None: raise ValueError()"},
                    ]
                },
            },
        })
        sc = r_rank["result"]["structuredContent"]
        self.assertEqual(sc["selected"]["name"], "good")
        self.assertEqual(sc["rejected"][0]["name"], "bad")

        r_fb = self.mcp.handle_message({
            "jsonrpc": "2.0", "id": 16, "method": "tools/call",
            "params": {
                "name": "jepa_rank_patches",
                "arguments": {"patches": [{"name": "bad", "diff": "except Exception: pass"}], "allow_blocked_fallback": True},
            },
        })
        self.assertTrue(r_fb["result"]["structuredContent"]["all_blocked"])
        self.assertEqual(r_fb["result"]["structuredContent"]["selected"]["name"], "bad")

        # 4. jepa_plan_sequence
        r_plan = self.mcp.handle_message({
            "jsonrpc": "2.0", "id": 17, "method": "tools/call",
            "params": {
                "name": "jepa_plan_sequence",
                "arguments": {
                    "horizon": 2,
                    "candidates": [
                        {"name": "clean_1", "diff": "+a"},
                        {"name": "clean_2", "diff": "+b"},
                        {"name": "bad_1", "diff": "-all"},
                    ],
                },
            },
        })
        pl = r_plan["result"]["structuredContent"]
        self.assertTrue(pl["approved"])
        self.assertEqual(pl["selected_plan"]["actions"], ["clean_1", "clean_2"])

    def test_stdio_subprocess_roundtrip(self) -> None:
        msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "jepa_health", "arguments": {}}},
        ]
        stdin_txt = "\n".join(json.dumps(m) for m in msgs) + "\n"
        res = subprocess.run(
            [sys.executable, str(MCP_SCRIPT), "--server-url", self.url, "--auth-token", "secret-tok"],
            input=stdin_txt,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = [json.loads(ln) for ln in res.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["id"], 1)
        self.assertEqual(lines[1]["result"]["structuredContent"]["ok"], True)


if __name__ == "__main__":
    unittest.main()
