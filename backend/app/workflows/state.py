"""LangGraph state for one research run, and the list of workflow steps.

LangGraph passes this dictionary from node to node. Each node returns only the
keys it changes; LangGraph merges them into the state.
"""

from __future__ import annotations

from typing import Any, TypedDict

from app.rag.context import EvidencePool
from app.schemas.research import (
    ResearchPlan,
    SynthesisOutput,
    TaskAnalysis,
    VerifiedFinding,
)
from app.tools.registry import ToolResult


class ResearchState(TypedDict, total=False):
    task_id: str
    task: str
    document_ids: list[str]
    documents: list[dict[str, Any]]
    analysis: TaskAnalysis
    plan: ResearchPlan
    pool: EvidencePool
    retrieval_round: int
    gaps: list[str]               # question ids still lacking evidence
    missing_documents: list[str]  # document ids with no evidence yet
    tool_results: list[ToolResult]
    computations: list[dict[str, Any]]
    synthesis: SynthesisOutput
    verified: list[VerifiedFinding]
    verification_summary: dict[str, Any]
    report: dict[str, Any]


WORKFLOW_STEPS: list[dict[str, str]] = [
    {"id": "analyze_task", "label": "Task analysis",
     "description": "Identify the objective, focus areas and the metrics the task needs."},
    {"id": "plan_research", "label": "Research planning",
     "description": "Break the task into research questions and choose tool calls."},
    {"id": "retrieve_evidence", "label": "Evidence retrieval",
     "description": "Search the selected documents for each question (hybrid search)."},
    {"id": "assess_coverage", "label": "Coverage check",
     "description": "Count evidence per question and document; search again for gaps."},
    {"id": "run_tools", "label": "Tool execution",
     "description": "Extract figures, compare documents, compute changes, scan risks."},
    {"id": "synthesize_findings", "label": "Findings synthesis",
     "description": "Turn evidence and tool outputs into cited findings."},
    {"id": "verify_findings", "label": "Evidence verification",
     "description": "Check every claim against its cited passages; reject unsupported ones."},
    {"id": "generate_report", "label": "Report generation",
     "description": "Assemble the structured report with citations and limitations."},
]
STEP_LABELS = {s["id"]: s["label"] for s in WORKFLOW_STEPS}
