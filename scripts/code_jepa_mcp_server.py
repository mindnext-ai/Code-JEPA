"""CLI entrypoint for the zero-dependency Code-JEPA V3.1 stdio MCP server.

Modes:
  1. External server (default): proxies MCP tool calls to `--server-url` (`JEPA_GUARD_URL`).
  2. In-process (`--in-process`): lazily starts an ephemeral loopback RTX 4060 Guard Server
     serving `data/code_jepa_v31_omni.pt` inside this process and shuts it down cleanly on EOF.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.mcp_server import CodeJepaMCPServer, GuardHttpBackend  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Code-JEPA V3.1 zero-dependency stdio MCP server")
    parser.add_argument(
        "--server-url",
        default=os.environ.get("JEPA_GUARD_URL", "http://127.0.0.1:8765"),
        help="Base URL of a running Code-JEPA Guard HTTP server",
    )
    parser.add_argument(
        "--auth-token",
        default=os.environ.get("JEPA_AUTH_TOKEN", ""),
        help="Optional Bearer token for authenticated Guard HTTP server",
    )
    parser.add_argument("--timeout-sec", type=float, default=30.0)
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Lazily launch an embedded loopback Guard server inside the MCP process",
    )
    if (REPO_ROOT / "data" / "code_jepa_v35_omni.pt").exists():
        default_ckpt_auto = REPO_ROOT / "data" / "code_jepa_v35_omni.pt"
    elif (REPO_ROOT / "data" / "code_jepa_v34_omni.pt").exists():
        default_ckpt_auto = REPO_ROOT / "data" / "code_jepa_v34_omni.pt"
    elif (REPO_ROOT / "data" / "code_jepa_v33_omni.pt").exists():
        default_ckpt_auto = REPO_ROOT / "data" / "code_jepa_v33_omni.pt"
    elif (REPO_ROOT / "data" / "code_jepa_v32_omni.pt").exists():
        default_ckpt_auto = REPO_ROOT / "data" / "code_jepa_v32_omni.pt"
    else:
        default_ckpt_auto = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"
    parser.add_argument(
        "--ckpt",
        default=str(default_ckpt_auto),
        help="Checkpoint path used when --in-process is set",
    )
    args = parser.parse_args()

    backend = GuardHttpBackend(
        base_url=args.server_url,
        auth_token=args.auth_token,
        timeout_sec=args.timeout_sec,
    )
    state: dict[str, Any] = {"srv": None, "lock": threading.Lock()}

    def _ensure_in_process() -> None:
        if state["srv"] is not None:
            return
        with state["lock"]:
            if state["srv"] is not None:
                return
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from jepa_world_model.config import WorldModelConfig
            from jepa_world_model.engine import JEPAWorldModelEngine
            from rtx4060_jepa_guard_server import RTX4060GuardBundle, create_rtx4060_server

            print("[code-jepa-mcp] Starting embedded V3.1 Guard Server ...", file=sys.stderr, flush=True)
            cfg = WorldModelConfig.from_env(dotenv_path=None)
            cfg.use_llm_predictor = False
            engine = JEPAWorldModelEngine(config=cfg)
            ckpt_path = Path(args.ckpt)
            guard = RTX4060GuardBundle(
                v1_ckpt=REPO_ROOT / "data" / "missing_v1.pt",
                v2_ckpt=None,
                v3_ckpt=None,
                v30_ckpt=ckpt_path,
                patch_block_threshold=0.72,
                patch_ask_threshold=0.55,
            )
            guard._ensure_v30()
            srv = create_rtx4060_server("127.0.0.1", 0, engine, guard, auth_token=args.auth_token)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            backend.base_url = f"http://127.0.0.1:{port}"
            state["srv"] = srv
            print(f"[code-jepa-mcp] Embedded Guard ready on {backend.base_url}", file=sys.stderr, flush=True)

    mcp = CodeJepaMCPServer(
        backend,
        ensure_backend=_ensure_in_process if args.in_process else None,
    )
    try:
        mcp.serve_stdio()
    finally:
        srv = state.get("srv")
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
