"""Offline deterministic fallback provider."""

from __future__ import annotations

from typing import Any

from .base import LLMProvider


class HeuristicProvider(LLMProvider):
    """Zero-network provider used when offline or when no API key is configured."""

    def __init__(self, reason: str = "heuristic mode") -> None:
        self.name = "heuristic"
        self.reason = reason

    def is_configured(self) -> bool:
        return False

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        return None
