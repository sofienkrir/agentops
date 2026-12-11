"""Assemble the structured research report from verified workflow outputs.

The report is plain JSON (stored in SQLite, rendered by the frontend, exported to
Markdown). Sections:

    executive_summary, main_findings, risks, comparisons, contradictions,
    missing_information, limitations, conclusion, evidence (citations index),
    rejected_claims, verification, quality (completeness metrics), metadata
"""

from __future__ import annotations

import time
from typing import Any

from app.rag.context import EvidencePool
from app.rag.text import fold
from app.schemas.research import (
    NarrativeOutput,
    ResearchPlan,
    TaskAnalysis,
    VerifiedFinding,
)
from app.tools.figures import metrics_named
from app.tools.registry import ToolResult

REQUIRED_SECTIONS = [
    "executive_summary", "main_findings", "evidence", "risks", "comparisons",
    "contradictions", "missing_information", "limitations", "conclusion",
]


MAX_UNDATED_VALUES = 3


def _readable(doc: dict) -> dict:
    """Keep the comparison table useful: figures with a stated period first; at most a few
    undated ones (long reports yield dozens of segment and detail figures without a period)."""
    values = doc["values"]
    dated = [v for v in values if v.get("period")]
    undated = [v for v in values if not v.get("period")]
    shown = dated + (undated[:MAX_UNDATED_VALUES] if len(dated) < 2 else [])
    return {**doc, "values": shown, "hidden_values": len(values) - len(shown)}


def build_report(
    *,
    task_id: str,
    task: str,
    documents: list[dict],
    analysis: TaskAnalysis,
    plan: ResearchPlan,
    pool: EvidencePool,
    tool_results: list[ToolResult],
    verified: list[VerifiedFinding],
    verification_summary: dict[str, Any],
    missing: list[str],
    missing_documents: list[str],
    narrative: NarrativeOutput,
    provider_info: dict[str, Any],
    embedder_info: dict[str, Any],
    retrieval_rounds: int,
) -> dict[str, Any]:
    kept = [f for f in verified if f.status != "unsupported"]
    rejected = [f for f in verified if f.status == "unsupported"]

    comparisons, contradictions = [], []
    seen_metrics: set[str] = set()
    seen_contradictions: set[tuple] = set()
    for result in tool_results:
        if result.ok and result.tool == "compare_metric":
            out = result.output
            if out["metric"] in seen_metrics:
                continue  # the same metric compared twice gives the same table
            seen_metrics.add(out["metric"])
            if out.get("by_document"):
                comparisons.append({
                    "metric": out["metric"], "metric_label": out["metric_label"],
                    "tool_result_id": result.id, "by_document": [_readable(d) for d in out["by_document"]],
                    "documents_without_value": out.get("documents_without_value", []),
                })
            for c in out["contradictions"]:
                key = (c["metric"], c.get("entity"), c.get("period"), c.get("unit"),
                       tuple(sorted((v["document_id"], v["value"]) for v in c["values"])))
                if key not in seen_contradictions:
                    seen_contradictions.add(key)
                    contradictions.append({**c, "tool_result_id": result.id})

    found: set[tuple[str, str]] = set()  # (metric, document_id) with at least one figure
    for cmp in comparisons:
        for d in cmp["by_document"]:
            if d.get("values") or d.get("hidden_values"):
                found.add((cmp["metric"], d["document_id"]))
    for f in kept:
        for metric in metrics_named(f.statement):
            found.update((metric, c.document_id) for c in f.citations)
    not_found = metrics_not_found(tool_results, documents)
    missing, contradicted = drop_contradicted_missing(missing, found, documents, not_found)

    cited_ids = {e for f in kept for e in f.evidence_ids}
    for c in contradictions:
        cited_ids.update(v["evidence_id"] for v in c["values"])
    evidence_index = [e.to_dict() for e in pool.all() if e.id in cited_ids]

    flagged = [e for e in pool.all() if e.passage.injection_flag]
    limitations = []
    if provider_info.get("is_demo"):
        limitations.append(
            "Demo mode: no language model was used. Findings are extracted sentences, figures "
            "and tool outputs; the summary and conclusion are deterministic templates.")
    limitations.append(
        "Verification is lexical: it checks that cited passages contain the claim's numbers and "
        "key terms. It does not prove a claim is true and can miss negations or paraphrases.")
    if not embedder_info.get("is_semantic"):
        limitations.append(
            "Retrieval used local hashing embeddings plus BM25 (lexical matching). Passages that "
            "express the same idea in different words may have been missed.")
    sources = [r.output.get("sources", {}) for r in tool_results if r.ok and r.tool == "extract_figures"]
    if any("model_checked" in src for src in sources):
        limitations.append(
            "Figures were proposed by the language model and kept only when the quoted text, the "
            "number and the period were found in the cited passage; a figure whose period the "
            "passage does not state is shown without one. Figures only in passages that were not "
            "retrieved are missing.")
    else:
        limitations.append(
            "Figures are extracted with patterns for common report phrasing; figures in tables or "
            "unusual wording may be missing from comparisons.")
    if any(r.ok and r.tool == "compare_metric" and r.output.get("inconsistent_values")
           for r in tool_results):
        limitations.append(
            "Several values for the same metric and period in one document; some may be segment "
            "figures. They are listed as inconsistent values, not as the company's figure.")
    for ev in flagged:
        limitations.append(
            f"{ev.passage.source_label} ({ev.id}) contains text addressed to AI systems or "
            "instructions; it was treated as data and not used for findings.")
    if contradicted:
        limitations.append(
            f"{len(contradicted)} missing-information note(s) from the language model were removed "
            "because figures for those metrics were found in those documents.")
    if missing_documents:
        names = [d["filename"] for d in documents if d["id"] in missing_documents]
        limitations.append("No relevant evidence was retrieved from: " + ", ".join(names) + ".")
    if rejected:
        limitations.append(f"{len(rejected)} drafted claim(s) failed verification and were "
                           "excluded from the findings (see Rejected claims).")

    def finding_dict(f: VerifiedFinding) -> dict:
        return f.model_dump()

    risks = [finding_dict(f) for f in kept if f.category == "risk"]
    main = [finding_dict(f) for f in kept if f.category != "risk"]

    report = {
        "task_id": task_id,
        "task": task,
        "created_at": time.time(),
        "title": _title(task),
        "provider": provider_info,
        "embedding": embedder_info,
        "documents": [
            {"id": d["id"], "filename": d["filename"], "pages": d.get("page_count"),
             "entity": d.get("entity")} for d in documents
        ],
        "analysis": analysis.model_dump(),
        "questions": [q.model_dump() for q in plan.questions],
        "executive_summary": narrative.executive_summary,
        "main_findings": main,
        "risks": risks,
        "comparisons": comparisons,
        "contradictions": contradictions,
        "missing_information": list(dict.fromkeys(missing)),
        "limitations": limitations,
        "conclusion": narrative.conclusion,
        "evidence": evidence_index,
        "rejected_claims": [finding_dict(f) for f in rejected],
        "verification": verification_summary,
        "retrieval": {"rounds": retrieval_rounds, "evidence_collected": len(pool),
                      "flagged_passages": len(flagged)},
    }
    report["quality"] = report_quality(report)
    return report


def report_quality(report: dict[str, Any]) -> dict[str, Any]:
    """Completeness and citation metrics computed from the report itself."""
    present = []
    for section in REQUIRED_SECTIONS:
        value = report.get(section)
        # An empty list is a valid, explicit answer ("no contradictions found").
        present.append(section if value is not None and value != "" else None)
    findings = report["main_findings"] + report["risks"]
    cited = [f for f in findings if f["citations"] or f["tool_result_ids"]]
    return {
        "sections_present": sum(1 for p in present if p),
        "sections_required": len(REQUIRED_SECTIONS),
        "completeness": round(sum(1 for p in present if p) / len(REQUIRED_SECTIONS), 3),
        "findings_reported": len(findings),
        "findings_with_citation": len(cited),
        "citation_coverage": round(len(cited) / len(findings), 3) if findings else None,
    }


def _title(task: str) -> str:
    text = " ".join(task.split())
    return text if len(text) <= 90 else text[:87].rsplit(" ", 1)[0] + "…"


_NOT_FOUND_LINE = " was not found in: "  # written by AgentOps from the extraction tool itself


def metrics_not_found(tool_results: list[ToolResult], documents: list[dict]) -> set[tuple[str, str]]:
    """(metric, document_id) pairs the comparison tool looked for and did not find."""
    by_name = {d["filename"]: d["id"] for d in documents}
    out = set()
    for r in tool_results:
        if r.ok and r.tool == "compare_metric":
            for name in r.output.get("documents_without_value", []):
                if name in by_name:
                    out.add((r.output["metric"], by_name[name]))
    return out


def gap_sentence(tool_results: list[ToolResult], documents: list[dict]) -> str | None:
    """One sentence on what was not found, written from the tool results, not by the model."""
    missing = metrics_not_found(tool_results, documents)
    if not missing:
        return None
    labels = {r.output["metric"]: r.output["metric_label"] for r in tool_results
              if r.ok and r.tool == "compare_metric"}
    parts = []
    for d in documents:
        names = [label for m, label in labels.items() if (m, d["id"]) in missing]  # tool order
        if names:
            names = [n if n.isupper() or n.startswith("EBITDA") else n[:1].lower() + n[1:] for n in names]
            joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            parts.append(f"{joined} for {d.get('entity') or d['filename']}")
    return "Not found in the retrieved passages: " + "; ".join(parts) + "." if parts else None


def drop_contradicted_missing(missing: list[str], found: set[tuple[str, str]],
                              documents: list[dict], not_found: set[tuple[str, str]] | None = None,
                              ) -> tuple[list[str], list[str]]:
    """Remove model-written "missing" notes that the extracted figures prove wrong.

    "Revenue, EBITDA ... for Amadeus" is dropped when a revenue figure was found in the Amadeus
    document. A note names metrics (by their keywords) and, optionally, companies (by entity);
    without a company it applies to every document. AgentOps' own "X was not found in: ..."
    lines come from the same figures and are always kept; a model note that only repeats
    them (same metrics, same companies) is left out.
    """
    kept, dropped = [], []
    for item in missing:
        metrics = metrics_named(item)
        if _NOT_FOUND_LINE in item or not metrics:
            kept.append(item)
            continue
        text = fold(item)
        named = [d["id"] for d in documents
                 if d.get("entity") and fold(d["entity"]) in text]
        targets = named or [d["id"] for d in documents]
        if any((m, doc) in found for m in metrics for doc in targets):
            dropped.append(item)
        elif not_found and all((m, doc) in not_found for m in metrics for doc in targets):
            continue  # says again what an AgentOps "X was not found in: ..." line already says
        else:
            kept.append(item)
    return kept, dropped
