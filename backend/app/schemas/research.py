"""Pydantic models for the research workflow.

They serve two purposes: typed data inside the workflow, and strict validation of
anything an LLM returns (unknown fields are ignored, wrong types are rejected).

Size limits *clip* values instead of rejecting them: a long task, a long sentence in a
document or a run over many documents must never fail a whole research run because a
list or a string is one item too long. Wrong types and empty values are still rejected.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

MAX_FINDINGS = 120
MAX_MISSING = 30


def _clip(limit: int) -> BeforeValidator:
    """Cut a string or list to `limit` (strings get an ellipsis) instead of failing."""
    def clip(value: Any) -> Any:
        if isinstance(value, str) and len(value) > limit:
            return value[: limit - 1].rstrip() + "…"
        if isinstance(value, list) and len(value) > limit:
            return value[:limit]
        return value
    return BeforeValidator(clip)


def Clipped(tp: Any, limit: int) -> Any:  # noqa: N802 - reads like a type
    return Annotated[tp, _clip(limit)]

FindingKind = Literal["fact", "analysis", "interpretation"]
FindingCategory = Literal[
    "overview", "financial", "risk", "comparison", "operational", "general"
]
VerificationStatus = Literal["verified", "partially_supported", "unsupported"]


class _Loose(BaseModel):
    model_config = ConfigDict(extra="ignore")


class TaskAnalysis(_Loose):
    objective: Clipped(str, 600)
    focus_areas: Clipped(list[str], 8) = Field(default_factory=list)
    needs_risk_analysis: bool = False
    needs_financial_metrics: bool = False
    needs_comparison: bool = False
    needs_contradiction_check: bool = False
    metrics_of_interest: Clipped(list[str], 10) = Field(default_factory=list)
    evidence_needed: Clipped(list[str], 10) = Field(default_factory=list)


class ResearchQuestion(_Loose):
    id: str = Field(max_length=10)
    question: Clipped(str, 300) = Field(min_length=3)
    search_queries: Clipped(list[str], 6) = Field(default_factory=list)
    category: FindingCategory = "general"
    needs_evidence: bool = True

    @field_validator("search_queries")
    @classmethod
    def _non_empty(cls, value: list[str]) -> list[str]:
        return [q.strip()[:200] for q in value if q and q.strip()]


class ToolCall(_Loose):
    tool: str = Field(max_length=50)
    args: dict[str, Any] = Field(default_factory=dict)
    reason: Clipped(str | None, 300) = None


class ResearchPlan(_Loose):
    questions: Clipped(list[ResearchQuestion], 10) = Field(min_length=1)
    tool_calls: Clipped(list[ToolCall], 80) = Field(default_factory=list)


_KIND_ALIASES = {
    "facts": "fact", "evidence": "fact", "observation": "fact", "reported": "fact",
    "computed": "analysis", "calculation": "analysis", "comparison": "analysis", "analytical": "analysis",
    "interpretive": "interpretation", "inference": "interpretation", "assessment": "interpretation",
    "insight": "interpretation", "conclusion": "interpretation",
}
_CATEGORIES = {"overview", "financial", "risk", "comparison", "operational", "general"}


def _id_list(value: Any) -> Any:
    """Accept "E3", ["E3"], [3], "[E3]" ... from a model; keep ids as plain strings."""
    if value is None:
        return []
    if isinstance(value, (str, int)):
        value = [value]
    if isinstance(value, list):
        return [str(v).strip().strip("[]()").strip() for v in value if str(v).strip()]
    return value


class Finding(_Loose):
    id: str = Field(default="", max_length=10)
    question_id: str | None = None
    category: FindingCategory = "general"
    kind: FindingKind = "fact"
    statement: Clipped(str, 800) = Field(min_length=5)
    evidence_ids: Clipped(list[str], 8) = Field(default_factory=list)
    tool_result_ids: Clipped(list[str], 5) = Field(default_factory=list)

    @field_validator("evidence_ids", "tool_result_ids", mode="before")
    @classmethod
    def _ids(cls, value: Any) -> Any:
        return _id_list(value)

    @field_validator("question_id", mode="before")
    @classmethod
    def _qid(cls, value: Any) -> Any:
        return None if value in (None, "") else str(value)

    @field_validator("kind", mode="before")
    @classmethod
    def _kind(cls, value: Any) -> Any:
        """Unknown kinds become "fact", which has the strictest verification threshold."""
        text = str(value or "fact").strip().lower()
        text = _KIND_ALIASES.get(text, text)
        return text if text in ("fact", "analysis", "interpretation") else "fact"

    @field_validator("category", mode="before")
    @classmethod
    def _category(cls, value: Any) -> Any:
        text = str(value or "general").strip().lower()
        if text in _CATEGORIES:
            return text
        return next((c for c in ("risk", "financial", "comparison", "operational", "overview")
                     if c in text), "general")


class SynthesisOutput(_Loose):
    findings: list[Finding] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    dropped_findings: int = 0

    @model_validator(mode="after")
    def _limit(self) -> SynthesisOutput:
        """Keep the report readable: cap findings and de-duplicate missing information.
        The number of findings left out is recorded and shown in the report."""
        if len(self.findings) > MAX_FINDINGS:
            self.dropped_findings += len(self.findings) - MAX_FINDINGS
            self.findings = self.findings[:MAX_FINDINGS]
        missing = list(dict.fromkeys(m.strip() for m in self.missing_information if m and m.strip()))
        self.missing_information = [m[:400] for m in missing[:MAX_MISSING]]
        return self


class Citation(BaseModel):
    evidence_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    quote: str


class VerifiedFinding(Finding):
    status: VerificationStatus
    support_score: float
    issues: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class NarrativeOutput(_Loose):
    executive_summary: Clipped(str, 3000)
    conclusion: Clipped(str, 2000)
    generated_by_llm: bool = False  # set by AgentOps, never trusted from model output
