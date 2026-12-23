"""Build the configured LLM client."""

from __future__ import annotations

from app.config.settings import Settings
from app.llm.base import LLMClient


def build_llm(settings: Settings) -> LLMClient:
    provider = settings.resolved_llm_provider
    if provider == "gemini":
        from app.llm.gemini import GeminiClient

        key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
        return GeminiClient(key, settings.gemini_model, settings.llm_timeout_s, settings.llm_max_retries)
    from app.llm.ollama import OllamaClient

    return OllamaClient(settings.ollama_base_url, settings.ollama_model, settings.llm_timeout_s, settings.llm_max_retries)
