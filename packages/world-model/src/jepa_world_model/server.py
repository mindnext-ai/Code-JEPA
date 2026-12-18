"""Local HTTP/JSON server exposing JEPAWorldModelEngine for TS harness plugins."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .config import WorldModelConfig
from .engine import JEPAWorldModelEngine


def create_http_server(
    host: str | None = None,
    port: int | None = None,
    engine: JEPAWorldModelEngine | None = None,
) -> tuple[ThreadingHTTPServer, JEPAWorldModelEngine]:
    """Build a ThreadingHTTPServer bound to host:port backed by JEPAWorldModelEngine."""
    wm_engine = engine or JEPAWorldModelEngine()
    bind_host = host if host is not None else wm_engine.config.host
    bind_port = port if port is not None else wm_engine.config.port

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep stdout/stderr clean for CLI callers

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            body = self.rfile.read(length).decode("utf-8")
            parsed = json.loads(body) if body.strip() else {}
            if not isinstance(parsed, dict):
                raise ValueError("Request body must be a JSON object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "provider": wm_engine.llm_provider.name,
                        "default_model": wm_engine.config.llm.model,
                        "llm_configured": wm_engine.llm_provider.is_configured(),
                    },
                )
                return
            if parsed.path == "/models":
                models = wm_engine.llm_provider.list_models()
                self._send_json(
                    200,
                    {
                        "provider": wm_engine.llm_provider.name,
                        "default_model": wm_engine.config.llm.model,
                        "models": models,
                    },
                )
                return
            if parsed.path == "/memory":
                qs = parse_qs(parsed.query)
                repo_root = (qs.get("repo_root") or ["."])[0]
                lessons = [m.to_dict() for m in wm_engine.list_memories(repo_root)]
                self._send_json(200, {"memories": lessons})
                return
            self._send_json(404, {"error": f"Unknown endpoint {parsed.path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                session_id = str(body.get("session_id") or "default")
                repo_root = str(body.get("repo_root") or ".")

                if parsed.path == "/encode":
                    ws = wm_engine.encode(
                        session_id=session_id,
                        repo_root=repo_root,
                        goal=str(body.get("goal") or ""),
                        invariants=body.get("invariants"),
                        verification_matrix=body.get("verification_matrix"),
                        inspected_files=body.get("inspected_files"),
                    )
                    resp_payload: dict[str, Any] = {
                        "world_state": ws.to_dict(),
                        "summary": ws.to_compact_summary(),
                    }
                    if body.get("include_brief"):
                        brief, surfaced = wm_engine.build_focused_brief(
                            session_id=session_id,
                            repo_root=repo_root,
                            goal=str(body.get("goal") or ""),
                            test_output=str(body.get("test_output") or ""),
                        )
                        resp_payload["focused_brief"] = brief
                        resp_payload["surfaced_files"] = surfaced
                    self._send_json(200, resp_payload)
                    return

                if parsed.path == "/inspect":
                    files = [str(f) for f in body.get("files", [])]
                    ws = wm_engine.mark_inspected(session_id=session_id, files=files, repo_root=repo_root)
                    self._send_json(200, {"world_state": ws.to_dict()})
                    return

                if parsed.path == "/predict":
                    raw_action = body.get("action") or body
                    action, prediction, decision = wm_engine.predict_and_gate(
                        session_id=session_id,
                        raw_action=raw_action,
                        repo_root=repo_root,
                    )
                    self._send_json(
                        200,
                        {
                            "action": action.to_dict(),
                            "prediction": prediction.to_dict(),
                            "decision": decision.to_dict(),
                        },
                    )
                    return

                if parsed.path == "/plan-fork":
                    actions = body.get("actions") or []
                    fork_res = wm_engine.plan_fork(
                        session_id=session_id,
                        raw_actions=actions,
                        repo_root=repo_root,
                    )
                    self._send_json(200, fork_res.to_dict())
                    return

                if parsed.path == "/shadow-eval":
                    candidates = body.get("candidates") or []
                    auto_apply = bool(body.get("auto_apply", False))
                    shadow_res = wm_engine.shadow_eval(
                        session_id=session_id,
                        repo_root=repo_root,
                        candidates_raw=candidates,
                        baseline_tests=body.get("baseline_tests"),
                        auto_apply=auto_apply,
                    )
                    self._send_json(200, shadow_res.to_dict())
                    return

                if parsed.path == "/calibrate":
                    action_id = str(body.get("action_id") or "act-1")
                    outcome = body.get("outcome") or {}
                    report, mem_entry, ws = wm_engine.calibrate(
                        session_id=session_id,
                        action_id=action_id,
                        outcome_raw=outcome,
                        repo_root=repo_root,
                    )
                    self._send_json(
                        200,
                        {
                            "surprise": report.to_dict(),
                            "memory_entry": mem_entry.to_dict() if mem_entry else None,
                            "world_state": ws.to_dict(),
                        },
                    )
                    return

                self._send_json(404, {"error": f"Unknown endpoint {parsed.path}"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    server = ThreadingHTTPServer((bind_host, bind_port), Handler)
    return server, wm_engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JEPA World Model HTTP Server")
    parser.add_argument("--host", default=None, help="Bind host (default from env or 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from env or 8765)")
    parser.add_argument("--env-file", default=None, help="Optional path to .env file")
    args = parser.parse_args()

    cfg = WorldModelConfig.from_env(dotenv_path=args.env_file)
    engine = JEPAWorldModelEngine(config=cfg)
    server, _ = create_http_server(host=args.host, port=args.port, engine=engine)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"JEPA World Model server listening on http://{actual_host}:{actual_port} "
        f"(provider={engine.llm_provider.name}, configured={engine.llm_provider.is_configured()})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
