"""LLM provider interface.

The workflow only needs one capability from a language model: given a system
message and a user message, return a JSON object. Keeping the interface that
small makes providers easy to add and easy to fake in tests.

The demo provider deliberately does NOT implement `complete_json`: in demo mode
the agent uses its deterministic engine instead, so nothing is ever presented
as LLM output when no LLM was called.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResult:
    data: dict[str, Any]
    model: str
    latency_ms: float
    usage: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1


@dataclass
class ProviderInfo:
    name: str
    model: str | None
    is_demo: bool
    base_url: str | None
    status: str          # "ready" | "demo" | "demo_fallback"
    message: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class LLMProvider(ABC):
    name: str
    model: str | None = None
    is_demo: bool = False

    @abstractmethod
    def info(self) -> ProviderInfo: ...

    @abstractmethod
    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        """Return a parsed JSON object. Raise ProviderError on failure."""
