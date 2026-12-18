"""Base interface and JSON extraction utilities for pluggable LLM providers."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model output, stripping <think> and markdown fences if needed."""
    text = _THINK_RE.sub("", raw_text).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class LLMProvider(ABC):
    """Abstract semantic prediction provider for HybridPredictor."""

    name: str = "base"
    last_error: str | None = None

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when credentials/endpoint are ready for remote inference."""

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        """Request a structured JSON object response, or return None on failure."""

    def list_models(self) -> list[str]:
        """Return available model IDs from the provider endpoint, if supported."""
        return []
