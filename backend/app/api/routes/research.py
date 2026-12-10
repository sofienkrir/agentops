"""Research task endpoints: start, status, report, events."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from fastapi.responses import PlainTextResponse

from app.api.deps import get_container
from app.schemas.api import ResearchRequest
from app.services.container import Container

router = APIRouter(prefix="/research", tags=["research"])


@router.post("", status_code=202, summary="Start a research task (runs in the background)")
def start(body: ResearchRequest, c: Container = Depends(get_container)) -> dict:
    return c.research.start(body.task, body.document_ids)


@router.get("", summary="List research tasks")
def list_tasks(c: Container = Depends(get_container)) -> list[dict]:
    return c.research.list()


@router.get("/{task_id}", summary="Task status, workflow step states and progress")
def get_task(task_id: str, c: Container = Depends(get_container)) -> dict:
    return c.research.get(task_id)


@router.get("/{task_id}/report", summary="Structured report (JSON)")
def report(task_id: str, c: Container = Depends(get_container)) -> dict:
    return c.research.report(task_id)


@router.get("/{task_id}/report.md", response_class=PlainTextResponse,
            summary="Report exported as Markdown")
def report_markdown(task_id: str, c: Container = Depends(get_container)) -> PlainTextResponse:
    return PlainTextResponse(
        c.research.report_markdown(task_id), media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="agentops-report-{task_id}.md"'},
    )


@router.get("/{task_id}/events", summary="Workflow execution events (observability)")
def events(task_id: str, after: int = Query(0, ge=0, description="Return events with seq > after"),
           c: Container = Depends(get_container)) -> list[dict]:
    return c.research.events(task_id, after)
