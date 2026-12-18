"""Tests for pluggable LLM providers (OpenAI-compat default, Anthropic, Gemini, Heuristic) via mock HTTP server."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest import mock

from jepa_world_model.config import LLMConfig
from jepa_world_model.llm import create_llm_provider
from jepa_world_model.llm.base import extract_json_object


class TestLLMProviders(unittest.TestCase):
    def test_extract_json_with_markdown_fence(self) -> None:
        raw = "Sure, here is the prediction:\n```json\n{\"safety_risk\": 0.2, \"rationale\": \"ok\"}\n```"
        parsed = extract_json_object(raw)
        self.assertEqual(parsed, {"safety_risk": 0.2, "rationale": "ok"})

    def test_missing_api_key_falls_back_to_heuristic(self) -> None:
        prov = create_llm_provider(LLMConfig(provider="openai", api_key=""))
        self.assertEqual(prov.name, "heuristic")
        self.assertFalse(prov.is_configured())

    def test_openai_anthropic_gemini_mock_roundtrips(self) -> None:
        captured: list[tuple[str, dict[str, Any], dict[str, str]]] = []

        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    raw = json.dumps({"data": [{"id": "DeepSeek-V4.1-Flash"}, {"id": "gpt-4o-mini"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append((self.path, body, {k.lower(): v for k, v in self.headers.items()}))

                if self.path == "/v1/chat/completions":
                    resp = {
                        "choices": [{"message": {"content": '{"safety_risk": 0.15, "rationale": "openai ok"}'}}]
                    }
                elif self.path == "/v1/messages":
                    resp = {
                        "content": [{"type": "text", "text": '{"safety_risk": 0.25, "rationale": "anthropic ok"}'}]
                    }
                elif ":generateContent" in self.path:
                    resp = {
                        "candidates": [{"content": {"parts": [{"text": '{"safety_risk": 0.35, "rationale": "gemini ok"}'}]}}]
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            openai_prov = create_llm_provider(
                LLMConfig(
                    provider="openai",
                    api_key="test-openai-key",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model="DeepSeek-V4.1-Flash",
                )
            )
            self.assertEqual(openai_prov.list_models(), ["DeepSeek-V4.1-Flash", "gpt-4o-mini"])
            res_o = openai_prov.complete_json("sys", "user")
            self.assertEqual(res_o, {"safety_risk": 0.15, "rationale": "openai ok"})

            anth_prov = create_llm_provider(
                LLMConfig(
                    provider="anthropic",
                    api_key="test-anth-key",
                    base_url=f"http://127.0.0.1:{port}",
                    model="claude-3-5-haiku-latest",
                )
            )
            res_a = anth_prov.complete_json("sys", "user")
            self.assertEqual(res_a, {"safety_risk": 0.25, "rationale": "anthropic ok"})

            gem_prov = create_llm_provider(
                LLMConfig(
                    provider="gemini",
                    api_key="test-gem-key",
                    base_url=f"http://127.0.0.1:{port}",
                    model="gemini-2.5-flash",
                )
            )
            res_g = gem_prov.complete_json("sys", "user")
            self.assertEqual(res_g, {"safety_risk": 0.35, "rationale": "gemini ok"})

            self.assertEqual(len(captured), 3)
            self.assertEqual(captured[0][2]["authorization"], "Bearer test-openai-key")
            self.assertEqual(captured[1][2]["x-api-key"], "test-anth-key")
            self.assertIn("key=test-gem-key", captured[2][0])
        finally:
            server.shutdown()
            server.server_close()

    def test_openai_retries_transient_url_error(self) -> None:
        prov = create_llm_provider(
            LLMConfig(
                provider="openai",
                api_key="test-key",
                base_url="https://mock.local/v1",
                model="DeepSeek-V4.1-Flash",
            )
        )
        calls = {"n": 0}
        payload_bytes = json.dumps(
            {"choices": [{"message": {"content": '{"tool": "finish", "args": {"summary": "ok"}}'}}]}
        ).encode("utf-8")

        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def read(self) -> bytes:
                return payload_bytes

        def fake_urlopen(_req: Any, timeout: float = 0.0) -> _FakeResp:
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.URLError("[SSL: UNEXPECTED_EOF_WHILE_READING]")
            return _FakeResp()

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), mock.patch("time.sleep") as m_sleep:
            res = prov.complete_json("sys", "usr")
        self.assertEqual(res, {"tool": "finish", "args": {"summary": "ok"}})
        self.assertEqual(calls["n"], 2)
        m_sleep.assert_called_once()
        self.assertIsNone(prov.last_error)

    def test_openai_sse_streaming_accumulation(self) -> None:
        sse_events = [
            {"choices": [{"delta": {"reasoning_content": "thinking step 1... "}}]},
            {"choices": [{"delta": {"content": '{"tool": "fin'}}]},
            {"choices": [{"delta": {"content": 'ish", "args": {"summary": "streamed ok"}}'}}]},
        ]

        class SSEHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length)
                body = "".join(f"data: {json.dumps(ev)}\n\n" for ev in sse_events) + "data: [DONE]\n\n"
                raw = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), SSEHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            prov = create_llm_provider(
                LLMConfig(
                    provider="openai",
                    api_key="test-key",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model="DeepSeek-V4.1-Flash",
                )
            )
            res = prov.complete_json("sys", "usr")
            self.assertEqual(res, {"tool": "finish", "args": {"summary": "streamed ok"}})
            self.assertIsNone(prov.last_error)
        finally:
            server.shutdown()
            server.server_close()

    def test_dsml_tool_call_parser_and_sse_tool_accumulation(self) -> None:
        from jepa_world_model.llm.openai_compat import OpenAICompatProvider, parse_dsml_tool_calls

        dsml = (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="read_files">\n'
            '<｜｜DSML｜｜ parameter name="paths" string="false">["/app/a.py", "/app/b.py"]</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="predicted_outcome" string="true">inspect sources</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>'
        )
        parsed = parse_dsml_tool_calls(dsml)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["function"]["name"], "read_files")
        fn_args = json.loads(parsed[0]["function"]["arguments"])
        self.assertEqual(fn_args["paths"], ["/app/a.py", "/app/b.py"])
        self.assertEqual(fn_args["predicted_outcome"], "inspect sources")

        sse_lines = [
            f'data: {json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "exec", "arguments": "{\"command\":"}}]}}]})}',
            f'data: {json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": " \"ls\", \"predicted_outcome\": \"ok\"}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 120, "completion_tokens": 25}})}',
            "data: [DONE]",
        ]
        assembled = OpenAICompatProvider._assemble_sse(sse_lines)
        tcs = assembled["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["function"]["name"], "exec")
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"])["command"], "ls")
        self.assertEqual(assembled["usage"]["prompt_tokens"], 120)

    def test_layer0_sse_model_fingerprint_and_cached_tokens(self) -> None:
        from jepa_world_model.llm.openai_compat import OpenAICompatProvider, extract_cached_tokens

        self.assertEqual(extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 512}}), 512)
        self.assertEqual(extract_cached_tokens({"prompt_cache_hit_tokens": 256}), 256)
        self.assertEqual(extract_cached_tokens({}), 0)

        sse_lines = [
            f'data: {json.dumps({"id": "chatcmpl-1", "model": "deepseek-v4.1-flash-20261214", "system_fingerprint": "fp_abc123", "choices": [{"delta": {"content": "ok"}}]})}',
            f'data: {json.dumps({"id": "chatcmpl-1", "model": "deepseek-v4.1-flash-20261214", "system_fingerprint": "fp_abc123", "choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 700}}})}',
            "data: [DONE]",
        ]
        assembled = OpenAICompatProvider._assemble_sse(sse_lines)
        self.assertEqual(assembled["model"], "deepseek-v4.1-flash-20261214")
        self.assertEqual(assembled["system_fingerprint"], "fp_abc123")
        self.assertEqual(assembled["id"], "chatcmpl-1")
        self.assertEqual(extract_cached_tokens(assembled["usage"]), 700)


if __name__ == "__main__":
    unittest.main()
