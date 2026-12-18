"""Configuration loading with .env support and sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv_file(path: str | Path) -> dict[str, str]:
    """Parse a simple .env file and populate unset environment variables."""
    env_path = Path(path)
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            loaded[key] = value
            if key not in os.environ:
                os.environ[key] = value
    return loaded


@dataclass
class LLMConfig:
    provider: str = "openai"  # openai | anthropic | gemini | heuristic
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "DeepSeek-V4.1-Flash"
    timeout_sec: float = 45.0

    @classmethod
    def from_env(cls) -> LLMConfig:
        provider = (os.environ.get("JEPA_LLM_PROVIDER") or "openai").strip().lower()
        api_key = (os.environ.get("JEPA_API_KEY") or "").strip()
        if not api_key:
            fallback_env = {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "gemini": "GEMINI_API_KEY",
            }.get(provider, "OPENAI_API_KEY")
            api_key = (os.environ.get(fallback_env) or "").strip()

        default_base_urls = {
            "openai": "https://api.openai.com/v1",
            "anthropic": "https://api.anthropic.com",
            "gemini": "https://generativelanguage.googleapis.com/v1beta",
            "heuristic": "",
        }
        default_models = {
            "openai": "DeepSeek-V4.1-Flash",
            "anthropic": "claude-3-5-haiku-latest",
            "gemini": "gemini-2.5-flash",
            "heuristic": "heuristic",
        }
        base_url = (os.environ.get("JEPA_BASE_URL") or default_base_urls.get(provider, "")).strip().rstrip("/")
        model = (os.environ.get("JEPA_MODEL") or default_models.get(provider, "DeepSeek-V4.1-Flash")).strip()
        timeout_raw = os.environ.get("JEPA_TIMEOUT_SEC") or "45"
        try:
            timeout_sec = max(1.0, float(timeout_raw))
        except ValueError:
            timeout_sec = 45.0

        return cls(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout_sec=timeout_sec,
        )


@dataclass
class GateConfig:
    w_safety: float = 0.40
    w_blast: float = 0.20
    w_goal: float = 0.20
    w_uncertainty: float = 0.20
    safety_deny: float = 0.75
    uncertainty_probe: float = 0.65
    energy_ask: float = 0.60
    surprise_replan: float = 0.40
    surprise_rollback: float = 0.70


@dataclass
class WorldModelConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    max_indexed_files: int = 500
    use_llm_predictor: bool = False
    llm: LLMConfig = field(default_factory=LLMConfig)
    gate: GateConfig = field(default_factory=GateConfig)

    @classmethod
    def from_env(cls, dotenv_path: str | Path | None = None) -> WorldModelConfig:
        if dotenv_path is not None:
            load_dotenv_file(dotenv_path)
        else:
            load_dotenv_file(Path.cwd() / ".env")

        host = (os.environ.get("JEPA_WORLD_MODEL_HOST") or "127.0.0.1").strip()
        port_raw = os.environ.get("JEPA_WORLD_MODEL_PORT") or "8765"
        try:
            port = int(port_raw)
        except ValueError:
            port = 8765
        use_llm_raw = (os.environ.get("JEPA_USE_LLM_PREDICTOR") or "false").strip().lower()
        use_llm_predictor = use_llm_raw in ("1", "true", "yes", "on")
        return cls(
            host=host,
            port=port,
            use_llm_predictor=use_llm_predictor,
            llm=LLMConfig.from_env(),
            gate=GateConfig(),
        )
