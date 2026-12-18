"""Factory for selectable LLM semantic prediction providers."""

from __future__ import annotations

import logging

from ..config import LLMConfig
from .anthropic_compat import AnthropicCompatProvider
from .base import LLMProvider
from .gemini_compat import GeminiCompatProvider
from .heuristic import HeuristicProvider
from .openai_compat import OpenAICompatProvider

logger = logging.getLogger(__name__)


def create_llm_provider(config: LLMConfig) -> LLMProvider:
    """Instantiate the selected LLM provider, falling back cleanly if unconfigured."""
    name = (config.provider or "openai").strip().lower()
    if name == "heuristic":
        return HeuristicProvider(reason="explicit heuristic provider")

    provider: LLMProvider
    if name in ("openai", "openai-compatible", "deepseek"):
        provider = OpenAICompatProvider(
            api_key=config.api_key,
            base_url=config.base_url,
            model=config.model,
            timeout_sec=config.timeout_sec,
        )
    elif name == "anthropic":
        provider = AnthropicCompatProvider(
            api_key=config.api_key,
            base_url=config.base_url,
            model=config.model,
            timeout_sec=config.timeout_sec,
        )
    elif name == "gemini":
        provider = GeminiCompatProvider(
            api_key=config.api_key,
            base_url=config.base_url,
            model=config.model,
            timeout_sec=config.timeout_sec,
        )
    else:
        logger.warning("Unknown JEPA_LLM_PROVIDER=%r; falling back to heuristic", name)
        return HeuristicProvider(reason=f"unknown provider {name}")

    if not provider.is_configured():
        logger.info("Provider %s has no API key configured; using heuristic fallback", provider.name)
        return HeuristicProvider(reason=f"{provider.name} missing API key")
    return provider


__all__ = [
    "AnthropicCompatProvider",
    "GeminiCompatProvider",
    "HeuristicProvider",
    "LLMProvider",
    "OpenAICompatProvider",
    "create_llm_provider",
]
