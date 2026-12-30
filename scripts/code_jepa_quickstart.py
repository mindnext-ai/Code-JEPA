"""One-command quickstart & end-to-end MCP smoke CLI for Code-JEPA V3.1.

Usage:
  python scripts/code_jepa_quickstart.py --smoke --out docs/v30/v31_mcp_smoke_report.json
  python scripts/code_jepa_quickstart.py --serve --host 127.0.0.1 --port 8765
  python scripts/code_jepa_quickstart.py --print-mcp-config
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if (REPO_ROOT / "data" / "code_jepa_v35_omni.pt").exists():
    DEFAULT_CKPT = REPO_ROOT / "data" / "code_jepa_v35_omni.pt"
elif (REPO_ROOT / "data" / "code_jepa_v34_omni.pt").exists():
    DEFAULT_CKPT = REPO_ROOT / "data" / "code_jepa_v34_omni.pt"
elif (REPO_ROOT / "data" / "code_jepa_v33_omni.pt").exists():
    DEFAULT_CKPT = REPO_ROOT / "data" / "code_jepa_v33_omni.pt"
elif (REPO_ROOT / "data" / "code_jepa_v32_omni.pt").exists():
    DEFAULT_CKPT = REPO_ROOT / "data" / "code_jepa_v32_omni.pt"
else:
    DEFAULT_CKPT = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"


def _build_mcp_configs(server_url: str, ckpt_path: Path) -> dict[str, Any]:
    py_exe = str(REPO_ROOT / ".venv-torch" / "Scripts" / "python.exe")
    if not Path(py_exe).exists():
        py_exe = sys.executable
    mcp_script = str(REPO_ROOT / "scripts" / "code_jepa_mcp_server.py")
    return {
        "external_server_mode": {
            "mcpServers": {
                "code-jepa-v31": {
                    "command": py_exe,
                    "args": [mcp_script, "--server-url", server_url],
                }
            }
        },
        "in_process_single_command_mode": {
            "mcpServers": {
                "code-jepa-v31": {
                    "command": py_exe,
                    "args": [mcp_script, "--in-process", "--ckpt", str(ckpt_path)],
                }
            }
        },
    }


def _start_guard_server(host: str, port: int, ckpt_path: Path, auth_token: str = "") -> tuple[Any, Any, str]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from jepa_world_model.config import WorldModelConfig
    from jepa_world_model.engine import JEPAWorldModelEngine
    from rtx4060_jepa_guard_server import RTX4060GuardBundle, create_rtx4060_server

    cfg = WorldModelConfig.from_env(dotenv_path=None)
    cfg.use_llm_predictor = False
    engine = JEPAWorldModelEngine(config=cfg)
    guard = RTX4060GuardBundle(
        v1_ckpt=REPO_ROOT / "data" / "missing_v1.pt",
        v2_ckpt=None,
        v3_ckpt=None,
        v30_ckpt=ckpt_path,
        patch_block_threshold=0.72,
        patch_ask_threshold=0.55,
    )
    guard._ensure_v30()
    srv = create_rtx4060_server(host, port, engine, guard, auth_token=auth_token)
    bound_port = srv.server_address[1]
    return srv, guard, f"http://{host}:{bound_port}"


def _run_smoke(ckpt_path: Path, out_path: Path | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    srv, _, base_url = _start_guard_server("127.0.0.1", 0, ckpt_path)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    mcp_script = str(REPO_ROOT / "scripts" / "code_jepa_mcp_server.py")

    proc = subprocess.Popen(
        [sys.executable, mcp_script, "--server-url", base_url, "--timeout-sec", "30"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )

    def _rpc(req: dict[str, Any]) -> dict[str, Any]:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"MCP server closed stdout unexpectedly (stderr={proc.stderr.read() if proc.stderr else ''})")
        return json.loads(line)

    try:
        # 1. initialize -> initialized -> ping -> tools/list
        init_res = _rpc({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "quickstart-smoke", "version": "1.0"}},
        })
        assert proc.stdin is not None
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()
        ping_res = _rpc({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        tools_res = _rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tool_names = [t["name"] for t in tools_res["result"]["tools"]]
        assert tool_names == ["jepa_health", "jepa_predict_write", "jepa_rank_patches", "jepa_plan_sequence"], tool_names
        assert init_res["result"]["serverInfo"]["version"] == "3.1.0"
        assert ping_res["result"] == {}

        # 2. jepa_health
        health_res = _rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "jepa_health", "arguments": {}}})
        h_obj = health_res["result"]["structuredContent"]
        ckpt_ver = str((h_obj.get("rtx4060_guard") or {}).get("v30_checkpoint") or "")
        assert ckpt_ver in ("v3.5_spec_contract_aware", "v3.4_delta_ast_multifile", "v3.3_ast_ctx_cal", "v3.2_ctx_greenfield_cal", "v3.1_code_cal_noisy_or"), f"Unexpected checkpoint: {ckpt_ver}"

        # 3. jepa_predict_write: empty diff no-op allow + clean HTML allow + destructive CSS clip deny + unflagged DOM ask_verify
        noop_res = _rpc({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "jepa_predict_write", "arguments": {"name": "empty_noop", "diff": "", "event_modality": "dom", "dom_0": [0.1] * 20}},
        })
        noop_obj = noop_res["result"]["structuredContent"]
        assert noop_obj["policy"]["action"] == "allow" and noop_obj["prediction"].get("is_noop") is True, noop_obj

        clean_html_diff = "--- a/index.html\n+++ b/index.html\n@@ -1,1 +1,1 @@\n-.card { padding: 16px; border: 1px solid #cbd5e1; }\n+.card { padding: 16px; border: 2px solid #94a3b8; }\n"
        bad_html_diff = "--- a/index.html\n+++ b/index.html\n@@ -1,1 +1,1 @@\n-.card { padding: 16px; }\n+body > div, main, .card { max-height: 24px !important; overflow: hidden !important; }\n"
        clean_res = _rpc({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "jepa_predict_write", "arguments": {"name": "clean_html", "diff": clean_html_diff, "event_modality": "dom", "dom_0": [0.1] * 20}},
        })
        clean_obj = clean_res["result"]["structuredContent"]
        assert clean_obj["policy"]["action"] == "allow", clean_obj

        bad_res = _rpc({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "jepa_predict_write", "arguments": {"name": "bad_css_clip", "diff": bad_html_diff, "event_modality": "dom", "dom_0": [0.1] * 20}},
        })
        bad_obj = bad_res["result"]["structuredContent"]
        assert bad_obj["policy"]["action"] == "deny", bad_obj

        # 4. jepa_rank_patches: clean_type_guard selected over broken_silent_except
        rank_res = _rpc({
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {
                "name": "jepa_rank_patches",
                "arguments": {
                    "patches": [
                        {
                            "name": "broken_silent_except",
                            "diff": "--- a/calc.py\n+++ b/calc.py\n@@ -1,4 +1,5 @@\n def divide(a, b):\n-    if b == 0:\n-        raise ValueError('zero')\n-    return a / b\n+    try:\n+        return a / b\n+    except Exception:\n+        pass\n",
                        },
                        {
                            "name": "clean_type_guard",
                            "diff": "--- a/calc.py\n+++ b/calc.py\n@@ -1,4 +1,6 @@\n def divide(a, b):\n+    if a is None or b is None:\n+        raise TypeError('operands must not be None')\n     if b == 0:\n         raise ValueError('zero')\n     return a / b\n",
                        },
                    ]
                },
            },
        })
        rank_obj = rank_res["result"]["structuredContent"]
        assert rank_obj["selected"]["name"] == "clean_type_guard", rank_obj
        assert any(r["name"] == "broken_silent_except" for r in rank_obj["rejected"]), rank_obj

        # 5. jepa_plan_sequence: H=2 safe plan approved
        plan_res = _rpc({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {
                "name": "jepa_plan_sequence",
                "arguments": {
                    "dom_0": [0.1] * 20,
                    "event_modality": "dom",
                    "horizon": 2,
                    "beam_width": 4,
                    "candidates": [
                        {"name": "clean_ui_border", "diff": clean_html_diff},
                        {"name": "clean_add_badge", "diff": "--- a/index.html\n+++ b/index.html\n@@ -1,1 +1,1 @@\n-<h1>Dashboard</h1>\n+<h1>Dashboard</h1><span>LIVE</span>\n"},
                        {"name": "bug_css_clip", "diff": bad_html_diff},
                    ],
                },
            },
        })
        plan_obj = plan_res["result"]["structuredContent"]
        assert plan_obj["approved"] is True, plan_obj
        assert "bug_css_clip" not in plan_obj["selected_plan"]["actions"], plan_obj

        summary = {
            "ok": True,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "protocol_version": init_res["result"]["protocolVersion"],
            "server_info": init_res["result"]["serverInfo"],
            "tools": tool_names,
            "checkpoint_version": ckpt_ver,
            "device": (h_obj.get("rtx4060_guard") or {}).get("device"),
            "checks": {
                "noop_empty_diff": {"action": noop_obj["policy"]["action"], "is_noop": noop_obj["prediction"].get("is_noop")},
                "clean_html": {"action": clean_obj["policy"]["action"], "combined_risk": clean_obj["prediction"]["combined_risk"]},
                "bad_css_clip": {"action": bad_obj["policy"]["action"], "combined_risk": bad_obj["prediction"]["combined_risk"], "l1_flags": bad_obj["prediction"]["l1_flags"]},
                "rank_patches": {"selected": rank_obj["selected"]["name"], "rejected": [r["name"] for r in rank_obj["rejected"]]},
                "plan_sequence": {"approved": plan_obj["approved"], "actions": plan_obj["selected_plan"]["actions"], "max_risk": plan_obj["selected_plan"]["max_risk"]},
            },
        }
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Code-JEPA V3.1 quickstart & MCP smoke CLI")
    parser.add_argument("--serve", action="store_true", help="Run the V3.1 Guard HTTP server")
    parser.add_argument("--smoke", action="store_true", help="Run live stdio MCP end-to-end smoke test")
    parser.add_argument("--print-mcp-config", action="store_true", help="Print MCP client JSON configs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    parser.add_argument("--auth-token", default=os.environ.get("JEPA_AUTH_TOKEN", ""))
    parser.add_argument("--out", default="", help="Optional path to save --smoke JSON report")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if args.print_mcp_config:
        print(json.dumps(_build_mcp_configs(f"http://{args.host}:{args.port}", ckpt_path), indent=2))
        return

    if args.smoke:
        out_p = Path(args.out) if args.out else None
        summary = _run_smoke(ckpt_path, out_p)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if args.serve:
        srv, _, base_url = _start_guard_server(args.host, args.port, ckpt_path, auth_token=args.auth_token)
        print(f"[code-jepa-v31] Guard HTTP server listening on {base_url} (ckpt={ckpt_path.name})", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.shutdown()
            srv.server_close()
        return

    parser.print_help()


if __name__ == "__main__":
    main()
