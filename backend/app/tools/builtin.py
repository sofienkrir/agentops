"""The built-in tools available to the research workflow.

    search_documents    retrieve more passages (adds them to the evidence pool)
    document_statistics pages, words, chunks, flagged passages per document
    extract_figures     pull financial/operational figures out of the evidence
    calculate           deterministic arithmetic (percent change, ratio, CAGR, ...)
    compare_metric      compare one metric across documents; flag contradictions
    scan_risks          group evidence sentences into risk categories
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.security import scan_for_injection
from app.rag.text import is_prose, split_sentences
from app.tools.calculator import FORMULAS, calculate, relative_difference
from app.tools.figures import METRICS, extract_figures_from_text
from app.tools.llm_figures import merge_figures
from app.tools.registry import ToolContext, ToolRegistry, ToolSpec
from app.tools.risks import RISK_LEXICON, match_risk_categories, reads_as_risk


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- search_documents ------------------------------------------------------------------
class SearchArgs(_Args):
    query: str = Field(min_length=2, max_length=300)
    top_k: int = Field(default=4, ge=1, le=10)
    document_ids: list[str] | None = None
    question_id: str = Field(default="tools", max_length=20)


def search_documents(ctx: ToolContext, args: SearchArgs) -> dict:
    allowed = [d for d in (args.document_ids or ctx.document_ids) if d in ctx.document_ids]
    passages = ctx.retriever.search(args.query, args.top_k, allowed, ctx.retrieval_mode)
    added = [ctx.pool.add(p, args.question_id) for p in passages]
    return {
        "query": args.query,
        "results": [
            {"evidence_id": e.id, "source": e.passage.source_label, "score": e.passage.score}
            for e in added
        ],
    }


# ---- document_statistics --------------------------------------------------------------
class StatsArgs(_Args):
    document_ids: list[str] | None = None


def document_statistics(ctx: ToolContext, args: StatsArgs) -> dict:
    ids = [d for d in (args.document_ids or ctx.document_ids) if d in ctx.documents]
    rows = []
    for doc_id in ids:
        doc = ctx.documents[doc_id]
        rows.append({
            "document_id": doc_id,
            "filename": doc["filename"],
            "entity": doc.get("entity"),
            "pages": doc.get("page_count"),
            "words": doc.get("word_count"),
            "chunks": doc.get("chunk_count"),
            "flagged_passages": doc.get("injection_flags") or 0,
        })
    return {"documents": rows, "total_pages": sum(r["pages"] or 0 for r in rows)}


# ---- extract_figures -------------------------------------------------------------------
class FiguresArgs(_Args):
    metrics: list[str] | None = Field(default=None, description=f"Subset of {sorted(METRICS)}")


def extract_figures(ctx: ToolContext, args: FiguresArgs) -> dict:
    found: list[dict] = []
    seen = set()
    for ev in ctx.pool.all():
        doc = ctx.documents.get(ev.passage.document_id, {})
        for fig in extract_figures_from_text(ev.passage.text, doc.get("entity")):
            key = (ev.passage.document_id, fig.metric, fig.value, fig.unit, fig.period, fig.is_change,
                   fig.is_forecast, fig.is_segment, fig.is_comparative)
            if key in seen:
                continue
            seen.add(key)
            fig.evidence_id = ev.id
            fig.document_id = ev.passage.document_id
            fig.filename = ev.passage.filename
            fig.page_number = ev.passage.page_number
            fig.entity = doc.get("entity")
            found.append(fig.to_dict())
    sources = {"pattern": len(found)}
    model_figures = ctx.figure_extractor() if ctx.figure_extractor else None
    if model_figures is not None:
        found = merge_figures(model_figures, found)
        sources = {"model_checked": len(model_figures),
                   "pattern_fill_in": sum(1 for f in found if f.get("source") == "pattern")}
    ctx.figures = found
    wanted = set(args.metrics or [])
    selected = [f for f in found if not wanted or f["metric"] in wanted]
    return {"count": len(selected), "sources": sources, "figures": selected}


# ---- calculate -------------------------------------------------------------------------
class CalcArgs(_Args):
    operation: Literal["percent_change", "difference", "ratio", "sum", "average", "cagr", "share"]
    values: list[float] = Field(min_length=1, max_length=50)
    periods: int | None = Field(default=None, ge=1, le=100)
    label: str | None = Field(default=None, max_length=200)


def calculate_tool(ctx: ToolContext, args: CalcArgs) -> dict:
    result = calculate(args.operation, args.values, args.periods)
    return {"operation": args.operation, "values": args.values, "periods": args.periods,
            "result": result, "formula": FORMULAS[args.operation], "label": args.label}


# ---- compare_metric --------------------------------------------------------------------
class CompareArgs(_Args):
    metric: str
    tolerance: float = Field(default=0.005, ge=0, le=0.5)


def compare_metric(ctx: ToolContext, args: CompareArgs) -> dict:
    if args.metric not in METRICS:
        raise ValueError(f"Unknown metric '{args.metric}'. Known: {', '.join(sorted(METRICS))}.")
    if not ctx.figures:
        extract_figures(ctx, FiguresArgs())
    levels = [f for f in ctx.figures if f["metric"] == args.metric and not f["is_change"]
              and not f.get("is_forecast") and not f.get("is_segment") and not f.get("is_comparative")]

    # One document, one metric, one period, one unit, and two values that do not agree: none
    # of them can be shown as the company's figure, because one may be a segment's, written in
    # prose that does not name the segment. They are reported as the disagreement they are.
    within: dict[tuple, list[dict]] = defaultdict(list)
    for f in levels:
        if f["period"]:
            within[(f["document_id"], f["period"], f["unit"])].append(f)
    inconsistent, disagreeing = [], set()
    for key, figs in within.items():
        values = sorted({f["value"] for f in figs})
        gap = relative_difference(values[0], values[-1]) if len(values) > 1 else 0.0
        if gap <= args.tolerance:
            continue
        disagreeing.add(key)
        inconsistent.append({
            "metric": args.metric,
            "metric_label": METRICS[args.metric]["label"],
            "document_id": key[0],
            "filename": figs[0]["filename"],
            "entity": figs[0]["entity"],
            "period": key[1],
            "unit": key[2],
            "relative_difference_pct": round(gap * 100, 2),
            "values": [
                {"value": f["value"], "page_number": f["page_number"],
                 "evidence_id": f["evidence_id"], "sentence": f["sentence"]}
                for f in sorted(figs, key=lambda x: x["value"])
            ],
        })

    # Documents that gave a value keep their place in the answer even when it is withheld here.
    documents_with_value = {f["document_id"] for f in levels}
    shown = [f for f in levels
             if not (f["period"] and (f["document_id"], f["period"], f["unit"]) in disagreeing)]

    by_document: dict[str, list[dict]] = defaultdict(list)
    for f in shown:
        by_document[f["document_id"]].append(f)

    contradictions = []
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for f in levels:
        if f["period"] and f["entity"]:
            groups[(f["entity"], f["period"], f["unit"])].append(f)
    for (entity, period, unit), figs in groups.items():
        docs = {f["document_id"] for f in figs}
        if len(docs) < 2:
            continue
        values = sorted({f["value"] for f in figs})
        if len(values) < 2:
            continue
        gap = relative_difference(values[0], values[-1])
        if gap > args.tolerance:
            contradictions.append({
                "metric": args.metric,
                "metric_label": METRICS[args.metric]["label"],
                "entity": entity,
                "period": period,
                "unit": unit,
                "relative_difference_pct": round(gap * 100, 2),
                "values": [
                    {"document_id": f["document_id"], "filename": f["filename"], "value": f["value"],
                     "page_number": f["page_number"], "evidence_id": f["evidence_id"],
                     "sentence": f["sentence"]}
                    for f in sorted(figs, key=lambda x: x["value"])
                ],
            })

    # Same document, same unit, two periods of the same kind ("2024"/"2025" or
    # "H1 2024"/"H1 2025"): a trend the workflow computes with the `calculate` tool
    # (the arithmetic is never done here or by an LLM).
    trends = []
    for doc_id, figs in by_document.items():
        groups_by_kind: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
        for f in figs:
            if not f["period"]:
                continue
            *prefix, year = f["period"].split()
            groups_by_kind[(f["unit"], " ".join(prefix))].setdefault(int(year), f)
        for (unit, _prefix), periods in groups_by_kind.items():
            years = sorted(periods)
            if len(years) >= 2:
                old, new = periods[years[-2]], periods[years[-1]]
                trends.append({
                    "document_id": doc_id, "filename": new["filename"], "entity": new["entity"],
                    "unit": unit, "from_period": old["period"], "to_period": new["period"],
                    "from_value": old["value"], "to_value": new["value"],
                    "evidence_ids": sorted({old["evidence_id"], new["evidence_id"]}),
                })

    return {
        "metric": args.metric,
        "metric_label": METRICS[args.metric]["label"],
        "by_document": [
            {"document_id": d, "filename": figs[0]["filename"], "entity": figs[0]["entity"],
             "values": [{"value": f["value"], "unit": f["unit"], "period": f["period"],
                         "evidence_id": f["evidence_id"], "page_number": f["page_number"]}
                        for f in figs]}
            for d, figs in by_document.items()
        ],
        "contradictions": contradictions,
        "inconsistent_values": inconsistent,
        "trend_candidates": trends,
        "documents_without_value": [
            ctx.documents[d]["filename"] for d in ctx.document_ids
            if d in ctx.documents and d not in documents_with_value
        ],
    }


# ---- scan_risks ------------------------------------------------------------------------
class RiskArgs(_Args):
    categories: list[str] | None = None


def scan_risks(ctx: ToolContext, args: RiskArgs) -> dict:
    wanted = set(args.categories or RISK_LEXICON)
    found: dict[str, dict] = {}
    for ev in ctx.pool.all():
        sentences = split_sentences(ev.passage.text)
        for index, sentence in enumerate(sentences):
            if len(sentence) < 40 or not is_prose(sentence):
                continue  # headings ("Foreign exchange risk."), table rows and PDF fragments
            if not reads_as_risk(sentence, sentences[index - 1] if index else None):
                continue  # mentions "hedging" or "costs" without describing a risk
            if scan_for_injection(sentence).flagged:
                continue  # text addressed to an AI system is never used as evidence
            for category, term in match_risk_categories(sentence):
                if category not in wanted:
                    continue
                entry = found.setdefault(category, {
                    "category": category, "label": RISK_LEXICON[category]["label"],
                    "documents": set(), "evidence": [],
                })
                if any(x["sentence"] == sentence for x in entry["evidence"]):
                    continue
                entry["documents"].add(ev.passage.filename)
                entry["evidence"].append({"evidence_id": ev.id, "sentence": sentence, "term": term,
                                          "filename": ev.passage.filename,
                                          "page_number": ev.passage.page_number})
    categories = []
    for entry in found.values():
        entry["documents"] = sorted(entry["documents"])
        entry["evidence"] = entry["evidence"][:6]
        categories.append(entry)
    categories.sort(key=lambda c: (-len(c["documents"]), -len(c["evidence"]), c["category"]))
    return {"categories": categories}


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSpec("search_documents",
                               "Retrieve more passages for a query from the selected documents.",
                               SearchArgs, search_documents))
    registry.register(ToolSpec("document_statistics",
                               "Pages, words, chunks and flagged passages per document.",
                               StatsArgs, document_statistics))
    registry.register(ToolSpec("extract_figures",
                               "Extract financial/operational figures (with citations) from the "
                               "collected evidence.", FiguresArgs, extract_figures))
    registry.register(ToolSpec("calculate",
                               "Deterministic arithmetic: percent_change, difference, ratio, sum, "
                               "average, cagr, share.", CalcArgs, calculate_tool))
    registry.register(ToolSpec("compare_metric",
                               "Compare one metric across documents; report trends and "
                               "contradictions.", CompareArgs, compare_metric))
    registry.register(ToolSpec("scan_risks",
                               "Group evidence sentences into risk categories.", RiskArgs, scan_risks))
    return registry
