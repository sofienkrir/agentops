"""Choose the LLM provider from settings.

* LLM_PROVIDER=demo                -> DemoProvider
* LLM_PROVIDER=groq                -> Groq (needs LLM_API_KEY; otherwise demo fallback)
* LLM_PROVIDER=openai_compatible   -> any OpenAI-compatible server (needs LLM_BASE_URL;
                                      key optional, e.g. for a local Ollama server)
"""

from __future__ import annotations

from app.core.config import Settings
from app.providers.base import LLMProvider
from app.providers.demo import DemoProvider
from app.providers.openai_compatible import OpenAICompatibleProvider

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def build_provider(settings: Settings) -> LLMProvider:
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    if settings.llm_provider == "groq":
        if not key:
            return DemoProvider(reason="LLM_PROVIDER=groq but LLM_API_KEY is empty.")
        extra: dict = {}
        if settings.llm_model.startswith("openai/gpt-oss"):
            # Documented by Groq for gpt-oss models: less reasoning = fewer tokens per call.
            extra = {"reasoning_effort": settings.llm_reasoning_effort or "low", "include_reasoning": False}
        return OpenAICompatibleProvider(
            name="groq", base_url=settings.llm_base_url or GROQ_BASE_URL, model=settings.llm_model,
            api_key=key, temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds, max_retries=settings.llm_max_retries,
            extra_body=extra,
        )
    if settings.llm_provider == "openai_compatible":
        if not settings.llm_base_url:
            return DemoProvider(reason="LLM_PROVIDER=openai_compatible but LLM_BASE_URL is empty.")
        return OpenAICompatibleProvider(
            name="openai_compatible", base_url=settings.llm_base_url, model=settings.llm_model,
            api_key=key, temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds, max_retries=settings.llm_max_retries,
            extra_body={"reasoning_effort": settings.llm_reasoning_effort}
            if settings.llm_reasoning_effort else {},
        )
    return DemoProvider()
