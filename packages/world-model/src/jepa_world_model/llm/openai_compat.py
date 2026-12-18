"""OpenAI-compatible /chat/completions provider (default)."""

from __future__ import annotations

import inspect
import json
import re
import ssl
import time
import urllib.error
import urllib.request
from typing import Any

from .base import LLMProvider, extract_json_object


def _https_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0)
    return ctx


def _urlopen_with_optional_tls(req: urllib.request.Request, url: str, timeout: float) -> Any:
    if url.lower().startswith("https://") and "context" in inspect.signature(urllib.request.urlopen).parameters:
        return urllib.request.urlopen(req, timeout=timeout, context=_https_ssl_context())
    return urllib.request.urlopen(req, timeout=timeout)


_DSML_INVOKE_RE = re.compile(
    r"<\s*[｜|]+DSML[｜|]+\s*invoke\s+name=\"([^\"]+)\"[^>]*>(.*?)</\s*[｜|]+DSML[｜|]+\s*invoke\s*>",
    re.DOTALL | re.IGNORECASE,
)
_DSML_PARAM_RE = re.compile(
    r"<\s*[｜|]+DSML[｜|]+\s*parameter\s+name=\"([^\"]+)\"(?:\s+string=\"([^\"]+)\")?[^>]*>(.*?)</\s*[｜|]+DSML[｜|]+\s*parameter\s*>",
    re.DOTALL | re.IGNORECASE,
)


def parse_dsml_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse DeepSeek native DSML `<｜DSML｜ invoke ...>` blocks into OpenAI tool_calls format."""
    if not text or "dsml" not in text.lower():
        return []
    calls: list[dict[str, Any]] = []
    for idx, inv_match in enumerate(_DSML_INVOKE_RE.finditer(text), 1):
        fn_name = inv_match.group(1).strip()
        body = inv_match.group(2)
        args: dict[str, Any] = {}
        for pm in _DSML_PARAM_RE.finditer(body):
            p_name = pm.group(1).strip()
            p_is_str = (pm.group(2) or "").strip().lower() == "true"
            p_raw = pm.group(3)
            if p_is_str:
                args[p_name] = p_raw
            else:
                stripped = p_raw.strip()
                try:
                    args[p_name] = json.loads(stripped)
                except (json.JSONDecodeError, TypeError, ValueError):
                    args[p_name] = p_raw
        calls.append(
            {
                "id": f"dsml_{idx}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
    return calls


def extract_cached_tokens(usage: dict[str, Any] | None) -> int:
    """Extract prompt cache hit token count from OpenAI or DeepSeek usage envelopes."""
    if not isinstance(usage, dict):
        return 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        try:
            return max(0, int(details["cached_tokens"]))
        except (TypeError, ValueError):
            pass
    if usage.get("prompt_cache_hit_tokens") is not None:
        try:
            return max(0, int(usage["prompt_cache_hit_tokens"]))
        except (TypeError, ValueError):
            pass
    return 0


class OpenAICompatProvider(LLMProvider):
    """Works with OpenAI, DeepSeek, OpenRouter, vLLM, Ollama, and any compatible endpoint."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "DeepSeek-V4.1-Flash",
        timeout_sec: float = 45.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip()
        self.timeout_sec = timeout_sec
        self.last_error: str | None = None
        self.last_response_meta: dict[str, Any] = {}

    def is_configured(self) -> bool:
        return bool(self.api_key and self.base_url)

    def fetch_models(self) -> tuple[list[str], str | None]:
        """Fetch available model IDs from GET {base_url}/models with error diagnostics."""
        if not self.is_configured():
            return [], "API key or base_url is not configured"
        url = f"{self.base_url}/models"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "jepa-world-model/0.1",
            },
            method="GET",
        )
        try:
            with _urlopen_with_optional_tls(req, url, self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            data = body.get("data", []) if isinstance(body, dict) else []
            seen: set[str] = set()
            models: list[str] = []
            for item in data:
                if isinstance(item, dict) and item.get("id"):
                    mid = str(item["id"])
                    if mid not in seen:
                        seen.add(mid)
                        models.append(mid)
            return models, None
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            return [], f"HTTP {exc.code}: {detail}"
        except Exception as exc:
            return [], str(exc)

    def list_models(self) -> list[str]:
        models, _ = self.fetch_models()
        return models

    @staticmethod
    def _assemble_sse(lines: Any) -> dict[str, Any]:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_acc: dict[int, dict[str, Any]] = {}
        usage_obj: dict[str, Any] | None = None
        finish_reason: str | None = None
        server_model: str | None = None
        system_fingerprint: str | None = None
        response_id: str | None = None
        for raw in lines:
            ln = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
            if not ln or not ln.startswith("data:"):
                continue
            data_str = ln[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("model"), str) and obj["model"].strip():
                server_model = obj["model"].strip()
            if isinstance(obj.get("system_fingerprint"), str) and obj["system_fingerprint"].strip():
                system_fingerprint = obj["system_fingerprint"].strip()
            if isinstance(obj.get("id"), str) and obj["id"].strip():
                response_id = obj["id"].strip()
            if isinstance(obj.get("usage"), dict):
                usage_obj = obj["usage"]
            choices = obj.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            if choices[0].get("finish_reason"):
                finish_reason = str(choices[0]["finish_reason"])
            delta = choices[0].get("delta") or choices[0].get("message") or {}
            if not isinstance(delta, dict):
                continue
            c = delta.get("content")
            if isinstance(c, str) and c:
                content_parts.append(c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("text"):
                        content_parts.append(str(part["text"]))
            rc = delta.get("reasoning_content")
            if isinstance(rc, str) and rc:
                reasoning_parts.append(rc)
            tcs = delta.get("tool_calls") or []
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", 0))
                    bucket = tool_calls_acc.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        bucket["id"] = str(tc["id"])
                    if tc.get("type"):
                        bucket["type"] = str(tc["type"])
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            bucket["function"]["name"] += str(fn["name"])
                        if fn.get("arguments") is not None:
                            bucket["function"]["arguments"] += str(fn["arguments"])
        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
        }
        if tool_calls_acc:
            message["tool_calls"] = [
                tool_calls_acc[k] for k in sorted(tool_calls_acc.keys())
            ]
        choice: dict[str, Any] = {"message": message}
        if finish_reason:
            choice["finish_reason"] = finish_reason
        result: dict[str, Any] = {"choices": [choice]}
        if usage_obj is not None:
            result["usage"] = usage_obj
        if server_model is not None:
            result["model"] = server_model
        if system_fingerprint is not None:
            result["system_fingerprint"] = system_fingerprint
        if response_id is not None:
            result["id"] = response_id
        return result

    def _post_chat(self, payload: dict[str, Any], retries: int = 5) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        req_payload = {"stream": True, **payload}
        data = json.dumps(req_payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "jepa-world-model/0.1",
            "Connection": "close",
        }
        backoffs = (2.0, 5.0, 10.0, 20.0, 30.0)
        for attempt in range(retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with _urlopen_with_optional_tls(req, url, self.timeout_sec) as resp:
                    hdrs = getattr(resp, "headers", None)
                    ctype = ((hdrs.get("Content-Type") if hdrs else "") or "").lower()
                    if "text/event-stream" in ctype:
                        return self._assemble_sse(resp)
                    raw_text = resp.read().decode("utf-8")
                    if raw_text.lstrip().startswith("data:"):
                        return self._assemble_sse(raw_text.splitlines())
                    return json.loads(raw_text)
            except urllib.error.HTTPError:
                raise
            except TimeoutError:
                raise
            except (urllib.error.URLError, ConnectionError, OSError) as exc:
                msg = str(exc).lower()
                transient = ("eof" in msg or "closed" in msg or "reset" in msg or "ssl" in msg)
                if ("timed out" in msg and not transient) or attempt >= retries:
                    raise
                delay = backoffs[min(attempt, len(backoffs) - 1)]
                time.sleep(delay)
        raise RuntimeError("unreachable")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        self.last_error = None
        if not self.is_configured():
            self.last_error = "provider is not configured"
            return None
        base_payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if max_tokens is not None:
            base_payload["max_tokens"] = int(max_tokens)
        try:
            body = self._post_chat({**base_payload, "response_format": {"type": "json_object"}})
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            # Some OpenAI-compatible gateways reject response_format; retry once without it.
            if exc.code == 400:
                try:
                    body = self._post_chat(base_payload)
                except urllib.error.HTTPError as exc2:
                    detail2 = ""
                    try:
                        detail2 = exc2.read().decode("utf-8", errors="replace")[:200]
                    except Exception:
                        pass
                    self.last_error = f"HTTP {exc2.code}: {detail2}"
                    return None
                except Exception as exc2:
                    self.last_error = f"request error after 400 fallback: {exc2}"
                    return None
            else:
                self.last_error = f"HTTP {exc.code}: {detail}"
                return None
        except Exception as exc:
            self.last_error = f"request error: {exc}"
            return None

        try:
            choice0 = body["choices"][0]
            msg = choice0["message"]
            usage_body = body.get("usage") if isinstance(body.get("usage"), dict) else None
            self.last_response_meta = {
                "server_model": str(body.get("model") or "").strip() or None,
                "system_fingerprint": str(body.get("system_fingerprint") or "").strip() or None,
                "response_id": str(body.get("id") or "").strip() or None,
                "cached_tokens": extract_cached_tokens(usage_body),
                "prompt_tokens": int((usage_body or {}).get("prompt_tokens") or 0),
                "completion_tokens": int((usage_body or {}).get("completion_tokens") or 0),
                "finish_reason": choice0.get("finish_reason"),
            }
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
            content_str = str(content or "")
            parsed = extract_json_object(content_str)
            if parsed is not None:
                return parsed
            reasoning_str = str(msg.get("reasoning_content") or "")
            if reasoning_str:
                parsed_reasoning = extract_json_object(reasoning_str)
                if parsed_reasoning is not None:
                    return parsed_reasoning
            snippet = (content_str or reasoning_str).strip()[:200]
            self.last_error = f"JSON parse failed; snippet={snippet!r}"
            return None
        except Exception as exc:
            self.last_error = f"response envelope error: {exc}"
            return None

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.1,
    ) -> dict[str, Any] | None:
        """Multi-turn chat completion supporting OpenAI `tools` and DeepSeek DSML fallback."""
        self.last_error = None
        if not self.is_configured():
            self.last_error = "provider is not configured"
            return None

        base_payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": messages,
        }
        if max_tokens is not None:
            base_payload["max_tokens"] = int(max_tokens)
        req_payload = dict(base_payload)
        if tools:
            req_payload["tools"] = tools
            req_payload["tool_choice"] = "auto"

        try:
            body = self._post_chat(req_payload)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            if exc.code == 400 and "tool_choice" in req_payload:
                try:
                    no_tc_payload = {k: v for k, v in req_payload.items() if k != "tool_choice"}
                    body = self._post_chat(no_tc_payload)
                except urllib.error.HTTPError as exc2:
                    detail2 = ""
                    try:
                        detail2 = exc2.read().decode("utf-8", errors="replace")[:200]
                    except Exception:
                        pass
                    self.last_error = f"HTTP {exc2.code}: {detail2}"
                    return None
                except Exception as exc2:
                    self.last_error = f"request error after tool_choice fallback: {exc2}"
                    return None
            else:
                self.last_error = f"HTTP {exc.code}: {detail}"
                return None
        except Exception as exc:
            self.last_error = f"request error: {exc}"
            return None

        try:
            choice = body["choices"][0]
            msg = choice["message"]
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
            content_str = str(content or "")
            reasoning_str = str(msg.get("reasoning_content") or "")
            raw_tcs = msg.get("tool_calls") or []
            norm_tcs: list[dict[str, Any]] = []
            if isinstance(raw_tcs, list):
                for idx, tc in enumerate(raw_tcs, 1):
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") or {}
                    norm_tcs.append(
                        {
                            "id": str(tc.get("id") or f"call_{idx}"),
                            "type": "function",
                            "function": {
                                "name": str(fn.get("name") or ""),
                                "arguments": str(fn.get("arguments") or "{}"),
                            },
                        }
                    )
            if not norm_tcs and content_str:
                norm_tcs = parse_dsml_tool_calls(content_str)
            usage_body = body.get("usage") if isinstance(body.get("usage"), dict) else None
            server_model = str(body.get("model") or "").strip() or None
            system_fingerprint = str(body.get("system_fingerprint") or "").strip() or None
            cached_tokens = extract_cached_tokens(usage_body)
            self.last_response_meta = {
                "server_model": server_model,
                "system_fingerprint": system_fingerprint,
                "response_id": str(body.get("id") or "").strip() or None,
                "cached_tokens": cached_tokens,
                "prompt_tokens": int((usage_body or {}).get("prompt_tokens") or 0),
                "completion_tokens": int((usage_body or {}).get("completion_tokens") or 0),
                "finish_reason": choice.get("finish_reason"),
            }
            return {
                "content": content_str,
                "reasoning_content": reasoning_str,
                "tool_calls": norm_tcs,
                "usage": usage_body,
                "finish_reason": choice.get("finish_reason"),
                "server_model": server_model,
                "system_fingerprint": system_fingerprint,
                "cached_tokens": cached_tokens,
            }
        except Exception as exc:
            self.last_error = f"response envelope error: {exc}"
            return None
