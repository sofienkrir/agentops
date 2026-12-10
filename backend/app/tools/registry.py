"""Tool registry and executor.

A tool is a plain Python function with a Pydantic model describing its
arguments. The planner (LLM or demo engine) produces tool calls as
`{"tool": name, "args": {...}}`; the executor:

1. rejects any tool name that is not registered (no dynamic code, no shell),
2. validates the arguments against the tool's Pydantic model,
3. runs the function, timing it and catching errors,
4. returns a `ToolResult` with an id (T1, T2, ...) that findings can cite.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from app.db.database import Database
from app.rag.context import EvidencePool
from app.rag.retriever import Retriever


@dataclass
class ToolContext:
    retriever: Retriever
    db: Database
    pool: EvidencePool
    document_ids: list[str]
    documents: dict[str, dict]           # id -> document row (+ "entity")
    figures: list[dict] = field(default_factory=list)
    retrieval_mode: str = "hybrid"
    # Set by the workflow when a language model is configured: returns checked model figures
    # (or None when the model is unavailable). Called at most once per run.
    figure_extractor: Callable[[], list[dict] | None] | None = None


@dataclass
class ToolResult:
    id: str
    tool: str
    args: dict[str, Any]
    ok: bool
    output: dict[str, Any] | None
    error: str | None
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[[ToolContext, BaseModel], dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "parameters": self.args_model.model_json_schema()}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered.")
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> list[dict[str, Any]]:
        return [self._tools[n].schema() for n in self.names()]

    def call_key(self, name: str, args: dict[str, Any] | None) -> str | None:
        """Identity of a call after validation (defaults filled in), or None if invalid.
        Two calls with the same key would compute the same result."""
        spec = self._tools.get(name)
        if spec is None:
            return None
        try:
            parsed = spec.args_model.model_validate(args or {})
        except ValidationError:
            return None
        return name + ":" + json.dumps(parsed.model_dump(), sort_keys=True, default=str)

    def execute(self, ctx: ToolContext, call_id: str, name: str, args: dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(call_id, name, args, False, None,
                              f"Unknown tool '{name}'. Allowed: {', '.join(self.names())}.", 0.0)
        try:
            parsed = spec.args_model.model_validate(args or {})
        except ValidationError as exc:
            errors = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return ToolResult(call_id, name, args, False, None, f"Invalid arguments: {errors}",
                              (time.perf_counter() - started) * 1000)
        try:
            output = spec.func(ctx, parsed)
            ok, error = True, None
        except Exception as exc:  # a failing tool must not crash the workflow
            output, ok, error = None, False, f"{exc.__class__.__name__}: {exc}"
        return ToolResult(call_id, name, parsed.model_dump(), ok, output, error,
                          round((time.perf_counter() - started) * 1000, 2))
