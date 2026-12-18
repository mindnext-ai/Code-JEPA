"""Optional Google Gemini generateContent API provider."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any

from .base import LLMProvider, extract_json_object


class GeminiCompatProvider(LLMProvider):
    """Calls Gemini generateContent REST endpoint."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        model: str = "gemini-2.5-flash",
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
        query = urllib.parse.urlencode({"key": self.api_key})
        url = f"{self.base_url}/models/{self.model}:generateContent?{query}"
        gen_cfg: dict[str, Any] = {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        }
        if max_tokens is not None:
            gen_cfg["maxOutputTokens"] = int(max_tokens)
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            parts = body["candidates"][0]["content"]["parts"]
            text = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))
            return extract_json_object(text)
        except Exception:
            return None
