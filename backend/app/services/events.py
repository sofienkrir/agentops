"""Workflow observability: concise, persisted execution events.

Events describe WHAT happened (step started, tool called, passages retrieved,
claims verified, retries, errors) with short, structured data. They never contain
prompts, hidden reasoning or full documents.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from app.db.database import Database

EVENT_TYPES = (
    "task_started", "node_started", "node_completed", "node_failed", "decision", "retrieval",
    "tool_call", "llm_call", "fallback", "verification", "warning", "error", "task_completed",
)


def _truncate(value: Any, limit: int = 400) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[: limit - 1] + "…"
    if isinstance(value, dict):
        return {k: _truncate(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_truncate(v, limit) for v in value[:50]]
    return value


class EventRecorder:
    def __init__(self, db: Database, task_id: str) -> None:
        self.db = db
        self.task_id = task_id
        self.current_node: str | None = None

    def emit(self, type_: str, message: str, data: dict[str, Any] | None = None, *,
             node: str | None = None, duration_ms: float | None = None) -> None:
        self.db.add_event(self.task_id, {
            "ts": time.time(),
            "node": node or self.current_node,
            "type": type_,
            "message": _truncate(message, 300),
            "data": _truncate(data or {}),
            "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
        })

    def sink(self, type_: str, message: str, data: dict[str, Any]) -> None:
        """Callback signature used by the research agent."""
        self.emit(type_, message, data)

    @contextmanager
    def node(self, name: str, label: str) -> Iterator[None]:
        self.current_node = name
        self.db.update_task(self.task_id, current_step=name)
        self.emit("node_started", f"{label} started", node=name)
        started = time.perf_counter()
        try:
            yield
        except Exception as exc:
            self.emit("node_failed", f"{label} failed: {exc.__class__.__name__}: {exc}",
                      {"error": str(exc)}, node=name,
                      duration_ms=(time.perf_counter() - started) * 1000)
            raise
        self.emit("node_completed", f"{label} completed", node=name,
                  duration_ms=(time.perf_counter() - started) * 1000)
        self.current_node = None
