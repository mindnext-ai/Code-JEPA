"""Optional Anthropic Messages API provider."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from .base import LLMProvider, extract_json_object


class AnthropicCompatProvider(LLMProvider):
    """Calls Anthropic /v1/messages endpoint."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.anthropic.com",
        model: str = "claude-3-5-haiku-latest",
        timeout_sec: float = 20.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip()
        self.timeout_sec = timeout_sec

    def is_configured(self) -> bool:
        return bool(self.api_key and self.base_url)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        if not self.is_configured():
            return None
        url = f"{self.base_url}/v1/messages"
        payload = {
            "model": self.model,
            "max_tokens": int(max_tokens) if max_tokens is not None else 1024,
            "temperature": 0.1,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            blocks = body.get("content", [])
            text = "".join(
                str(block.get("text", ""))
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            )
            return extract_json_object(text)
        except Exception:
            return None
