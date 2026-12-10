"""Research tasks: validate, run the LangGraph workflow in the background, store results."""

from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from app.agents.research_agent import ResearchAgent
from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError, ValidationFailed
from app.db.database import Database
from app.providers.base import LLMProvider
from app.rag.embeddings import Embedder
from app.rag.retriever import Retriever
from app.reporting.markdown import report_to_markdown
from app.services.events import EventRecorder
from app.tools.registry import ToolRegistry
from app.workflows.graph import build_research_graph
from app.workflows.state import WORKFLOW_STEPS

logger = logging.getLogger(__name__)


class ResearchService:
    def __init__(self, settings: Settings, db: Database, retriever: Retriever,
                 registry: ToolRegistry, provider: LLMProvider, embedder: Embedder) -> None:
        self.settings = settings
        self.db = db
        self.retriever = retriever
        self.registry = registry
        self.provider = provider
        self.embedder = embedder
        self._pool = ThreadPoolExecutor(max_workers=settings.research_workers,
                                        thread_name_prefix="research")
        self._futures: dict[str, Future] = {}

    @property
    def embedder_info(self) -> dict[str, Any]:
        return {"id": self.embedder.id, "is_semantic": self.embedder.is_semantic,
                "description": self.embedder.description, "dimensions": self.embedder.dimensions}

    # ---- start ----------------------------------------------------------------------
    def start(self, task: str, document_ids: list[str]) -> dict:
        task = " ".join(task.split())
        if len(task) < 10:
            raise ValidationFailed("Describe the research task in at least 10 characters.")
        ids = list(dict.fromkeys(document_ids))
        if not ids:
            raise ValidationFailed("Select at least one document.")
        documents = []
        for doc_id in ids:
            doc = self.db.get_document(doc_id)
            if not doc:
                raise NotFoundError(f"Document '{doc_id}' was not found.")
            if doc["status"] != "ready":
                raise ConflictError(f"'{doc['filename']}' is not ready (status: {doc['status']}).")
            documents.append(doc)
        info = self.provider.info()
        task_id = uuid.uuid4().hex[:12]
        self.db.insert_task({
            "id": task_id, "task": task, "document_ids": ids, "status": "queued",
            "provider": info.name if not info.is_demo else "demo", "is_demo": int(info.is_demo),
            "created_at": time.time(),
        })
        self._futures[task_id] = self._pool.submit(self.run, task_id)
        return self.get(task_id)

    # ---- run --------------------------------------------------------------------------
    def run(self, task_id: str) -> None:
        task = self.db.get_task(task_id)
        if not task:
            return
        recorder = EventRecorder(self.db, task_id)
        started = time.perf_counter()
        self.db.update_task(task_id, status="running", started_at=time.time())
        info = self.provider.info()
        recorder.emit("task_started", "Research started", {
            "documents": len(task["document_ids"]),
            "engine": "deterministic demo engine" if info.is_demo else f"{info.name}/{info.model}",
            "retrieval_mode": self.settings.retrieval_mode, "embeddings": self.embedder.id,
        })
        try:
            documents = [self.db.get_document(d) for d in task["document_ids"]]
            documents = [d for d in documents if d and d["status"] == "ready"]
            if not documents:
                raise RuntimeError("None of the selected documents is available any more.")
            agent = ResearchAgent(self.provider, self.registry.describe(),
                                  self.settings.max_sub_questions)
            graph = build_research_graph(
                settings=self.settings, retriever=self.retriever, registry=self.registry,
                agent=agent, recorder=recorder, provider_info=info.to_dict(),
                embedder_info=self.embedder_info,
            )
            final = graph.invoke(
                {"task_id": task_id, "task": task["task"],
                 "document_ids": [d["id"] for d in documents], "documents": documents},
                config={"recursion_limit": 30},
            )
            report = final["report"]
            duration = (time.perf_counter() - started) * 1000
            report["duration_ms"] = round(duration, 1)
            self.db.save_report(task_id, report)
            self.db.update_task(task_id, status="completed", current_step=None,
                                finished_at=time.time(), duration_ms=duration)
            recorder.emit("task_completed", "Research completed", {
                "findings": report["quality"]["findings_reported"],
                "contradictions": len(report["contradictions"]),
            }, node=None, duration_ms=duration)
        except Exception as exc:
            logger.exception("Research task %s failed", task_id)
            duration = (time.perf_counter() - started) * 1000
            recorder.emit("error", f"Research failed: {exc.__class__.__name__}: {exc}",
                          {"error": str(exc)}, node=None)
            self.db.update_task(task_id, status="failed", error=str(exc)[:500],
                                finished_at=time.time(), duration_ms=duration)

    def wait(self, task_id: str, timeout: float = 300) -> None:
        future = self._futures.get(task_id)
        if future:
            future.result(timeout=timeout)

    # ---- read -------------------------------------------------------------------------
    def get(self, task_id: str) -> dict:
        task = self.db.get_task(task_id)
        if not task:
            raise NotFoundError(f"Research task '{task_id}' was not found.")
        events = self.db.list_events(task_id)
        step_state = {s["id"]: "pending" for s in WORKFLOW_STEPS}
        for ev in events:
            node = ev.get("node")
            if node not in step_state:
                continue
            if ev["type"] == "node_started":
                step_state[node] = "running"
            elif ev["type"] == "node_completed":
                step_state[node] = "completed"
            elif ev["type"] == "node_failed":
                step_state[node] = "failed"
        # A node visited twice (retrieval loop) shows as completed once its last run ends.
        steps = [{**s, "status": step_state[s["id"]],
                  "runs": sum(1 for e in events if e.get("node") == s["id"]
                              and e["type"] == "node_started")} for s in WORKFLOW_STEPS]
        done = sum(1 for s in steps if s["status"] == "completed")
        last = next((e for e in reversed(events) if e["type"] not in ("node_completed",)), None)
        return {
            **task,
            "steps": steps,
            "progress": round(done / len(steps), 3) if task["status"] != "completed" else 1.0,
            "last_message": last["message"] if last else None,
            "has_report": self.db.get_report(task_id) is not None,
        }

    def list(self) -> list[dict]:
        tasks = self.db.list_tasks()
        for t in tasks:
            report = self.db.get_report(t["id"]) if t["status"] == "completed" else None
            t["summary"] = {
                "findings": report["quality"]["findings_reported"],
                "contradictions": len(report["contradictions"]),
                "verified": report["verification"]["verified"],
                "title": report["title"],
            } if report else None
        return tasks

    def report(self, task_id: str) -> dict:
        self.get(task_id)
        report = self.db.get_report(task_id)
        if not report:
            raise NotFoundError("The report is not available yet (task not completed).")
        return report

    def report_markdown(self, task_id: str) -> str:
        return report_to_markdown(self.report(task_id))

    def events(self, task_id: str, after: int = 0) -> list[dict]:
        self.get(task_id)
        return self.db.list_events(task_id, after)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
