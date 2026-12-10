"""The LangGraph research workflow.

    START
      -> analyze_task         what does the task need?
      -> plan_research        research questions + tool calls
      -> retrieve_evidence    hybrid search per question, provenance kept
      -> assess_coverage      enough evidence per question and document?
           |-- gaps and rounds left --> retrieve_evidence (targeted second round)
           '-- otherwise ------------> run_tools
      -> run_tools            figures, comparisons, calculations, risk scan
      -> synthesize_findings  cited findings (LLM or deterministic engine)
      -> verify_findings      deterministic claim-vs-evidence check
      -> generate_report      structured report
    END

Planning comes BEFORE retrieval (unlike a fixed "retrieve then plan" pipeline):
the research questions decide what to search for, so retrieval is targeted.

The only branch, after `assess_coverage`, is decided by plain Python counting
evidence; no model decides when the research is "done".
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.research_agent import ResearchAgent
from app.core.config import Settings
from app.rag.context import EvidencePool
from app.rag.retriever import Retriever
from app.rag.text import extract_numbers
from app.reporting.report_builder import build_report, gap_sentence
from app.services.events import EventRecorder
from app.tools.llm_figures import preceding_text_lookup
from app.tools.registry import ToolContext, ToolRegistry, ToolResult
from app.verification.verifier import (
    EvidenceVerifier,
    absence_sentences,
    filter_unsupported_sentences,
    label_and_dedupe,
    unnamed_figure_sentences,
)
from app.workflows.state import STEP_LABELS, ResearchState

MIN_EVIDENCE_PER_QUESTION = 2


def build_research_graph(
    *,
    settings: Settings,
    retriever: Retriever,
    registry: ToolRegistry,
    agent: ResearchAgent,
    recorder: EventRecorder,
    provider_info: dict[str, Any],
    embedder_info: dict[str, Any],
):
    def node(name: str) -> Callable[[Callable], Callable]:
        def wrap(func: Callable[[ResearchState], dict]) -> Callable[[ResearchState], dict]:
            def run(state: ResearchState) -> dict:
                with recorder.node(name, STEP_LABELS[name]):
                    return func(state)
            run.__name__ = name
            return run
        return wrap

    # ---- nodes -----------------------------------------------------------------------
    @node("analyze_task")
    def analyze_task(state: ResearchState) -> dict:
        analysis = agent.analyze_task(state["task"], state["documents"], recorder.sink)
        recorder.emit("decision", "Task analysed: " + ", ".join(analysis.focus_areas), {
            "focus_areas": analysis.focus_areas,
            "metrics_of_interest": analysis.metrics_of_interest,
            "needs_comparison": analysis.needs_comparison,
            "needs_contradiction_check": analysis.needs_contradiction_check,
            "engine": "llm" if agent.uses_llm else "deterministic (demo)",
        })
        return {"analysis": analysis}

    @node("plan_research")
    def plan_research(state: ResearchState) -> dict:
        plan = agent.plan(state["task"], state["analysis"], state["documents"], recorder.sink)
        recorder.emit("decision", f"Planned {len(plan.questions)} question(s) and "
                                  f"{len(plan.tool_calls)} tool call(s)", {
            "questions": [{"id": q.id, "question": q.question, "category": q.category}
                          for q in plan.questions],
            "tools": [c.tool for c in plan.tool_calls],
        })
        return {"plan": plan, "pool": EvidencePool(), "retrieval_round": 0}

    @node("retrieve_evidence")
    def retrieve_evidence(state: ResearchState) -> dict:
        pool: EvidencePool = state["pool"]
        round_no = state.get("retrieval_round", 0) + 1
        doc_ids = state["document_ids"]
        top_k = settings.evidence_per_question

        def search(query: str, question_id: str, k: int, docs: list[str]) -> None:
            passages = retriever.search(query, k, docs, settings.retrieval_mode,
                                        settings.retrieval_min_score)
            added = [pool.add(p, question_id) for p in passages]
            recorder.emit("retrieval", f"{question_id}: '{query[:80]}' -> {len(added)} passage(s)", {
                "question_id": question_id, "query": query, "round": round_no,
                "results": [{"evidence_id": e.id, "source": e.passage.source_label,
                             "score": e.passage.score, "flagged": e.passage.injection_flag}
                            for e in added],
            })

        if round_no == 1:
            for q in state["plan"].questions:
                if not q.needs_evidence:
                    continue
                queries = q.search_queries or [q.question]
                if q.category == "overview":  # every document must be represented
                    for doc_id in doc_ids:
                        search(queries[0], q.id, 2, [doc_id])
                else:
                    for query in queries[:6]:
                        search(query, q.id, top_k, doc_ids)
        else:
            questions = {q.id: q for q in state["plan"].questions}
            for qid in state.get("gaps", []):
                q = questions[qid]
                search(f"{q.question} {state['task'][:120]}", qid, top_k * 2, doc_ids)
            general = next((q.id for q in questions.values() if q.category == "general"), "Q2")
            for doc_id in state.get("missing_documents", []):
                search(state["task"][:200], general, 3, [doc_id])
        return {"retrieval_round": round_no}

    @node("assess_coverage")
    def assess_coverage(state: ResearchState) -> dict:
        pool: EvidencePool = state["pool"]
        counts = {q.id: len(pool.for_question(q.id)) for q in state["plan"].questions
                  if q.needs_evidence}
        gaps = [qid for qid, n in counts.items() if n < MIN_EVIDENCE_PER_QUESTION]
        represented = {e.passage.document_id for e in pool.all()}
        missing_docs = [d for d in state["document_ids"] if d not in represented]
        can_retry = state["retrieval_round"] < settings.max_retrieval_rounds
        retry = bool(gaps or missing_docs) and can_retry
        recorder.emit("decision", (
            "Coverage gaps found; searching again" if retry else
            "Coverage sufficient; moving to tools" if not (gaps or missing_docs) else
            "Gaps remain but the retrieval round limit was reached; they will be reported"
        ), {"evidence_per_question": counts, "gaps": gaps,
            "documents_without_evidence": missing_docs, "round": state["retrieval_round"],
            "max_rounds": settings.max_retrieval_rounds, "total_evidence": len(pool)})
        return {"gaps": gaps, "missing_documents": missing_docs}

    def route_after_coverage(state: ResearchState) -> str:
        if (state.get("gaps") or state.get("missing_documents")) and \
                state["retrieval_round"] < settings.max_retrieval_rounds:
            return "retrieve_evidence"
        return "run_tools"

    @node("run_tools")
    def run_tools(state: ResearchState) -> dict:
        ctx = ToolContext(
            retriever=retriever, db=retriever.db, pool=state["pool"],
            document_ids=state["document_ids"],
            documents={d["id"]: d for d in state["documents"]},
            retrieval_mode=settings.retrieval_mode,
        )
        results: list[ToolResult] = []
        computations: list[dict] = []
        if agent.uses_llm and settings.llm_figure_extraction:
            cache: dict[str, list[dict] | None] = {}

            def model_figures() -> list[dict] | None:
                if "figures" not in cache:  # extract_figures may run more than once
                    cache["figures"] = agent.extract_figures_llm(state["pool"], state["documents"],
                                                                 recorder.sink, preceding_text_lookup(ctx.db))
                return cache["figures"]

            ctx.figure_extractor = model_figures

        seen: dict[str, str] = {}

        def execute(name: str, args: dict, reason: str | None = None) -> ToolResult | None:
            key = registry.call_key(name, args)
            if key is not None and key in seen:
                # The LLM plan and the required deterministic calls can overlap with
                # differently written arguments; the same computation runs only once.
                recorder.emit("decision", f"Skipped duplicate {name} call (same as {seen[key]})",
                              {"tool": name, "args": args, "same_as": seen[key]})
                return None
            result = registry.execute(ctx, f"T{len(results) + 1}", name, args)
            if key is not None:
                seen[key] = result.id
            results.append(result)
            recorder.emit("tool_call", f"{name} {'ok' if result.ok else 'failed'}"
                          + (f": {result.error}" if result.error else ""), {
                "tool_result_id": result.id, "tool": name, "args": result.args, "ok": result.ok,
                "error": result.error, "reason": reason, "summary": _summarize(result),
            }, duration_ms=result.duration_ms)
            return result

        def follow_up(result: ToolResult | None) -> None:
            if result is not None and result.ok and result.tool == "compare_metric":
                for trend in result.output.get("trend_candidates", []):
                    label = f"{trend['entity'] or trend['filename']}: " \
                            f"{result.output['metric_label'].lower()}"
                    calc = execute("calculate", {
                        "operation": "percent_change",
                        "values": [trend["from_value"], trend["to_value"]],
                        "label": label,
                    }, f"Change in {label} from {trend['from_period']} to {trend['to_period']}")
                    if calc is not None and calc.ok:
                        computations.append({
                            "tool_result_id": calc.id, "label": label,
                            "from_period": trend["from_period"], "to_period": trend["to_period"],
                            "evidence_ids": trend["evidence_ids"],
                        })

        for call in state["plan"].tool_calls:
            follow_up(execute(call.tool, call.args, call.reason))

        # Data-driven consistency check: whatever the plan asked for, every metric that
        # two or more selected documents report is compared, so a contradiction is not
        # missed because the task wording did not name that metric.
        analysis = state["analysis"]
        if len(state["document_ids"]) > 1 and (analysis.needs_comparison
                                              or analysis.needs_contradiction_check):
            compared = {r.args.get("metric") for r in results if r.tool == "compare_metric"}
            docs_per_metric: dict[str, set[str]] = {}
            for fig in ctx.figures:
                if not (fig.get("is_change") or fig.get("is_forecast") or fig.get("is_segment")):
                    docs_per_metric.setdefault(fig["metric"], set()).add(fig["document_id"])
            extra = sorted(m for m, docs in docs_per_metric.items()
                           if len(docs) > 1 and m not in compared)
            if extra:
                recorder.emit("decision", f"Comparing {len(extra)} more metric(s) reported by several "
                              "documents", {"metrics": extra})
            for metric in extra:
                follow_up(execute("compare_metric", {"metric": metric},
                                  "Reported by more than one selected document"))
        return {"tool_results": results, "computations": computations}

    @node("synthesize_findings")
    def synthesize_findings(state: ResearchState) -> dict:
        synthesis = agent.synthesize(state["task"], state["plan"], state["pool"],
                                     state["tool_results"], state["documents"],
                                     state.get("computations", []), recorder.sink)
        for i, f in enumerate(synthesis.findings, start=1):
            f.id = f"F{i}"
        kinds: dict[str, int] = {}
        for f in synthesis.findings:
            kinds[f.kind] = kinds.get(f.kind, 0) + 1
        recorder.emit("decision", f"Drafted {len(synthesis.findings)} finding(s)",
                      {"by_kind": kinds, "missing_information": len(synthesis.missing_information)})
        if synthesis.dropped_findings:
            recorder.emit("warning", f"{synthesis.dropped_findings} lower-priority finding(s) left out "
                          f"(limit {len(synthesis.findings)})", {"dropped": synthesis.dropped_findings})
            synthesis.missing_information.append(
                f"{synthesis.dropped_findings} further finding(s) were left out to keep the report readable; "
                "narrow the task or the document selection to see them.")
        return {"synthesis": synthesis}

    @node("verify_findings")
    def verify_findings(state: ResearchState) -> dict:
        context = {d["id"]: " ".join(str(d.get(k) or "") for k in ("filename", "title", "entity"))
                   for d in state["documents"]}
        verifier = EvidenceVerifier(state["pool"], state["tool_results"], context)
        verified, summary = verifier.verify_all(state["synthesis"].findings)
        labelled = label_and_dedupe(verified, state["documents"])
        if len(labelled) < len(verified):
            dropped = [f for f in verified if all(f.id != g.id for g in labelled)]
            for f in dropped:  # the counts describe the findings the report shows
                summary.total -= 1
                if f.status == "verified":
                    summary.verified -= 1
                elif f.status == "partially_supported":
                    summary.partially_supported -= 1
                if f.citations:
                    summary.with_valid_citation -= 1
            recorder.emit("warning", f"Removed {len(dropped)} duplicate finding(s) that repeat the "
                                     "same figures from the same document",
                          {"removed": [f.statement for f in dropped][:5]})
        verified = labelled
        recorder.emit("verification", (
            f"{summary.verified} verified, {summary.partially_supported} partially supported, "
            f"{summary.unsupported} unsupported"), {
            "summary": summary.to_dict(),
            "findings": [{"id": f.id, "status": f.status, "support": f.support_score,
                          "kind": f.kind, "issues": f.issues[:2]} for f in verified],
        })
        return {"verified": verified, "verification_summary": summary.to_dict()}

    @node("generate_report")
    def generate_report(state: ResearchState) -> dict:
        contradictions = [c for r in state["tool_results"] if r.ok and r.tool == "compare_metric"
                          for c in r.output.get("contradictions", [])]
        kept = [f for f in state["verified"] if f.status != "unsupported"]
        narrative = agent.narrative(state["task"], state["verified"], contradictions,
                                    state["synthesis"].missing_information, state["documents"],
                                    recorder.sink)
        if narrative.generated_by_llm:  # the deterministic text only uses verified numbers
            # Only fully verified findings: a partially supported or period-ambiguous figure
            # must not be restated as fact in the summary.
            allowed = [n for f in kept if f.status == "verified" for n in extract_numbers(f.statement)]
            allowed += [n for c in contradictions for v in c["values"] for n in [v["value"]]]
            allowed += [float(len(state["documents"])), float(len(kept))]
            for field in ("executive_summary", "conclusion"):
                text, dropped = filter_unsupported_sentences(getattr(narrative, field), allowed)
                if dropped:
                    recorder.emit("warning", f"Removed {len(dropped)} narrative sentence(s) with "
                                             "numbers not found in verified findings",
                                  {"field": field, "removed": dropped})
                setattr(narrative, field, text)
            for field in ("executive_summary", "conclusion"):
                text, dropped = absence_sentences(getattr(narrative, field))
                if dropped:
                    recorder.emit("warning", f"Removed {len(dropped)} narrative sentence(s) claiming that "
                                             "data is absent (see Missing information instead)",
                                  {"field": field, "removed": dropped})
                setattr(narrative, field, text)
            entities = [d.get("entity") for d in state["documents"] if d.get("entity")]
            if len(state["documents"]) > 1 and entities:
                for field in ("executive_summary", "conclusion"):
                    text, dropped = unnamed_figure_sentences(getattr(narrative, field), entities)
                    if dropped:
                        recorder.emit("warning", f"Removed {len(dropped)} narrative sentence(s) giving "
                                                 "figures without naming the company",
                                      {"field": field, "removed": dropped})
                    setattr(narrative, field, text)
            if not narrative.executive_summary.strip():
                fallback = agent.deterministic_narrative(state["task"], state["verified"], contradictions,
                                                         state["synthesis"].missing_information,
                                                         state["documents"])
                narrative.executive_summary = fallback.executive_summary
            gaps = gap_sentence(state["tool_results"], state["documents"])
            if gaps:  # what is missing comes from the tools, never from the model's impression
                narrative.conclusion = (narrative.conclusion.strip() + " " + gaps).strip()
            if not narrative.conclusion.strip():
                fallback = agent.deterministic_narrative(state["task"], state["verified"], contradictions,
                                                         state["synthesis"].missing_information,
                                                         state["documents"])
                narrative.conclusion = fallback.conclusion
        report = build_report(
            task_id=state["task_id"], task=state["task"], documents=state["documents"],
            analysis=state["analysis"], plan=state["plan"], pool=state["pool"],
            tool_results=state["tool_results"], verified=state["verified"],
            verification_summary=state["verification_summary"],
            missing=state["synthesis"].missing_information,
            missing_documents=state.get("missing_documents", []),
            narrative=narrative, provider_info=provider_info, embedder_info=embedder_info,
            retrieval_rounds=state["retrieval_round"],
        )
        return {"report": report}

    # ---- wiring ----------------------------------------------------------------------
    graph = StateGraph(ResearchState)
    for fn in (analyze_task, plan_research, retrieve_evidence, assess_coverage, run_tools,
               synthesize_findings, verify_findings, generate_report):
        graph.add_node(fn.__name__, fn)
    graph.add_edge(START, "analyze_task")
    graph.add_edge("analyze_task", "plan_research")
    graph.add_edge("plan_research", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "assess_coverage")
    graph.add_conditional_edges("assess_coverage", route_after_coverage,
                                {"retrieve_evidence": "retrieve_evidence", "run_tools": "run_tools"})
    graph.add_edge("run_tools", "synthesize_findings")
    graph.add_edge("synthesize_findings", "verify_findings")
    graph.add_edge("verify_findings", "generate_report")
    graph.add_edge("generate_report", END)
    return graph.compile()


def _summarize(result: ToolResult) -> dict[str, Any]:
    if not result.ok or not result.output:
        return {}
    out = result.output
    if result.tool == "search_documents":
        return {"results": len(out.get("results", [])),
                "sources": [r["source"] for r in out.get("results", [])][:4]}
    if result.tool == "extract_figures":
        return {"figures": out.get("count")}
    if result.tool == "compare_metric":
        return {"metric": out.get("metric"), "documents_with_value": len(out.get("by_document", [])),
                "contradictions": len(out.get("contradictions", [])),
                "trend_candidates": len(out.get("trend_candidates", []))}
    if result.tool == "scan_risks":
        return {"categories": [c["label"] for c in out.get("categories", [])]}
    if result.tool == "calculate":
        return {"result": out.get("result"), "formula": out.get("formula")}
    if result.tool == "document_statistics":
        return {"documents": len(out.get("documents", [])), "pages": out.get("total_pages")}
    return {}
