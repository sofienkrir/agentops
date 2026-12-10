"""Demo provider: no network, no model.

When this provider is active, the research agent runs its deterministic engine
(keyword task analysis, template planning, extractive synthesis). Reports and the
UI are labelled "Demo mode" so deterministic text is never mistaken for LLM output.
"""

from __future__ import annotations

from app.core.errors import ProviderError
from app.providers.base import LLMProvider, LLMResult, ProviderInfo


class DemoProvider(LLMProvider):
    name = "demo"
    model = None
    is_demo = True

    def __init__(self, reason: str | None = None) -> None:
        self.reason = reason

    def info(self) -> ProviderInfo:
        if self.reason:
            return ProviderInfo(
                name="demo", model=None, is_demo=True, base_url=None, status="demo_fallback",
                message=f"Demo mode (fallback): {self.reason}",
            )
        return ProviderInfo(
            name="demo", model=None, is_demo=True, base_url=None, status="demo",
            message=(
                "Demo mode: deterministic, extractive engine. No language model is called; "
                "retrieval, tools and verification are real."
            ),
        )

    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        raise ProviderError("The demo provider does not generate text; use the deterministic engine.")
