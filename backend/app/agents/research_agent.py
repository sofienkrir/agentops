"""The research agent: the "thinking" steps of the workflow.

Four steps need judgement: analysing the task, planning, synthesising findings and
writing the narrative. Each has two implementations behind one method:

* **LLM mode** — the configured provider returns JSON, validated by Pydantic.
  If the call fails or returns invalid output, the step falls back to the
  deterministic engine and the fallback is recorded as a workflow event.
* **Demo mode** — a deterministic engine: keyword task analysis, template
  planning, extractive synthesis from retrieved sentences and tool outputs.

Retrieval, tools and verification are identical in both modes. Only the wording
of findings and narrative differs.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from app.agents import prompts
from app.core.errors import ProviderError
from app.core.security import fence_untrusted, scan_for_injection
from app.providers.base import LLMProvider
from app.rag.context import EvidencePool, build_prompt_context
from app.rag.text import content_terms, fold, is_prose, split_sentences
from app.schemas.research import (
    Finding,
    NarrativeOutput,
    ResearchPlan,
    ResearchQuestion,
    SynthesisOutput,
    TaskAnalysis,
    ToolCall,
    VerifiedFinding,
)
from app.tools.figures import METRICS
from app.tools.llm_figures import verify_llm_figures
from app.tools.registry import ToolResult
from app.tools.risks import RISK_LEXICON
from app.verification.verifier import ABSENCE_RE

logger = logging.getLogger(__name__)

EventSink = Callable[[str, str, dict[str, Any]], None]  # (type, message, data)

DEFAULT_FINANCIAL_METRICS = ["revenue", "net_income", "ebitda_margin", "net_debt", "leverage", "cash"]
RISK_METRICS = ["customer_concentration", "fuel_hedge_ratio"]

RISK_QUERIES = [
    "principal risks and uncertainties risk factors",
    "liquidity refinancing debt maturity covenant",
    "customer concentration largest customers share of revenue",
    "cyber security incident ransomware disruption",
    "fuel price commodity foreign exchange currency exposure",
    "regulation emissions trading compliance climate drought",
]


def _has(text: str, words: list[str]) -> bool:
    return any(w in text for w in words)


NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def _fmt_value(value: float, unit: str) -> str:
    if float(value).is_integer() and abs(value) >= 1000:
        number = f"{value:,.0f}"
    elif abs(value) >= 1000 and unit not in ("%", "x"):
        number = f"{value:,.1f}"
    else:
        number = f"{value:g}"
    if unit == "%":
        return f"{number}%"
    if unit == "x":
        return f"{number}x"
    if unit.endswith(" million"):
        return f"{unit.split()[0]} {number} million"
    if unit in ("count",):
        return number
    return f"{number} {unit}"


# Passages read per document and metric when extracting figures. A metric word often
# appears on several pages (e.g. "revenue" in a risk section) before the page with the
# figure itself, so 2 was too few; 4 keeps the prompt small and finds the figure.
FIGURE_PASSAGES_PER_DOCUMENT = 4
FIGURE_PROMPT_CHARS = 12000  # per call: keeps each call within free-tier token limits
FIGURE_BATCHES = 2

_ID_GROUP = re.compile(r"\s*[(\[](?:\s*(?:[FET]\d+)(?:\s*[-\u2010-\u2015]\s*[FET]?\d+)?\s*[,;]?)+\s*[)\]]")


def strip_internal_ids(text: str) -> str:
    """Remove parenthesised finding/evidence/tool ids such as "(F10, F14, F19-F22)" or "[E2]"."""
    cleaned = _ID_GROUP.sub("", text)
    return re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()


def _validation_summary(exc: ValidationError) -> str:
    """Short, readable reason (first error only), e.g. "findings.3.statement: field required"."""
    errors = exc.errors()
    first = errors[0] if errors else {"loc": (), "msg": "invalid"}
    loc = ".".join(str(x) for x in first.get("loc", ()))
    more = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
    return f"output failed validation: {loc}: {first.get('msg')}{more}"


def _in_sentence(label: str) -> str:
    """'Net debt to EBITDA' -> 'net debt to EBITDA'; acronyms such as 'EBITDA margin' keep case."""
    first = label.split(" ", 1)[0]
    return label if first.isupper() else label[:1].lower() + label[1:]


class ResearchAgent:
    def __init__(self, provider: LLMProvider, tool_descriptions: list[dict], max_questions: int = 6):
        self.provider = provider
        self.tool_descriptions = tool_descriptions
        self.max_questions = max_questions

    @property
    def uses_llm(self) -> bool:
        return not self.provider.is_demo

    # ---- LLM plumbing ---------------------------------------------------------------
    def _llm(self, purpose: str, user: str, model_cls, emit: EventSink):
        result = self.provider.complete_json(prompts.SYSTEM_BASE, user, purpose=purpose)
        emit("llm_call", f"LLM call for {purpose}", {
            "purpose": purpose, "model": result.model, "latency_ms": round(result.latency_ms, 1),
            "attempts": result.attempts, "usage": result.usage,
        })
        return model_cls.model_validate(result.data)

    def _try_llm(self, purpose: str, user: str, model_cls, emit: EventSink):
        try:
            return self._llm(purpose, user, model_cls, emit)
        except (ProviderError, ValidationError) as exc:
            message = exc.message if isinstance(exc, ProviderError) else _validation_summary(exc)
            emit("fallback", f"{purpose}: LLM unavailable or invalid ({message}); "
                             "used the deterministic engine for this step.",
                 {"purpose": purpose, "reason": message})
            return None

    def _synthesis_from_llm(self, user: str, emit: EventSink) -> SynthesisOutput | None:
        """Validate the model's findings one by one: a single malformed item must not
        discard every other finding (it is dropped and reported instead)."""
        try:
            result = self.provider.complete_json(prompts.SYSTEM_BASE, user, purpose="findings_synthesis")
        except ProviderError as exc:
            emit("fallback", f"findings_synthesis: LLM unavailable or invalid ({exc.message}); "
                             "used the deterministic engine for this step.",
                 {"purpose": "findings_synthesis", "reason": exc.message})
            return None
        emit("llm_call", "LLM call for findings_synthesis", {
            "purpose": "findings_synthesis", "model": result.model,
            "latency_ms": round(result.latency_ms, 1), "attempts": result.attempts, "usage": result.usage,
        })
        raw = result.data.get("findings") if isinstance(result.data, dict) else None
        raw = raw if isinstance(raw, list) else []
        findings, errors = [], []
        for i, item in enumerate(raw):
            try:
                findings.append(Finding.model_validate(item))
            except ValidationError as exc:
                errors.append(f"#{i}: {_validation_summary(exc).removeprefix('output failed validation: ')}")
        if not findings:
            reason = "no usable findings in the model output" + (f" ({errors[0]})" if errors else "")
            emit("fallback", f"findings_synthesis: {reason}; used the deterministic engine for this step.",
                 {"purpose": "findings_synthesis", "reason": reason})
            return None
        if errors:
            emit("warning", f"Dropped {len(errors)} malformed finding(s) from the model output",
                 {"errors": errors[:5]})
        missing = result.data.get("missing_information") if isinstance(result.data, dict) else None
        missing = [str(m) for m in missing] if isinstance(missing, list) else []
        # "The report does not provide X" is not a finding: no passage can cite an absence.
        absent = [f for f in findings if f.category != "risk" and _ABSENCE_RE.search(f.statement)]
        if absent:
            findings = [f for f in findings if f not in absent]
            missing += [f.statement for f in absent]
            emit("warning", f"Moved {len(absent)} statement(s) about missing data from findings to "
                            "missing information", {"statements": [f.statement for f in absent][:5]})
        if not findings:
            emit("fallback", "findings_synthesis: the model only reported missing data; used the "
                             "deterministic engine for this step.",
                 {"purpose": "findings_synthesis", "reason": "only absence statements"})
            return None
        return SynthesisOutput(findings=findings, missing_information=missing)

    # ---- 1. Task analysis --------------------------------------------------------------
    def extract_figures_llm(self, pool: EvidencePool, documents: list[dict], emit: EventSink,
                            preceding=None) -> list[dict] | None:
        """Figures proposed by the model and checked by `verify_llm_figures`; None on failure."""
        if not self.uses_llm:
            return None
        keywords = re.compile(r"\b(" + "|".join(re.escape(k) for spec in METRICS.values()
                                                for k in spec["keywords"]) + r"|profit|margin)\b", re.I)
        evidence = [e for e in pool.all() if not e.passage.injection_flag
                    and keywords.search(e.passage.text) and re.search(r"\d", e.passage.text)]
        if not evidence:
            return []
        # Pool order is retrieval order (most relevant first). Passages are sent in up to
        # FIGURE_BATCHES calls of FIGURE_PROMPT_CHARS each, so the tables and later pages a long
        # report keeps further down are read too, while each call stays within free-tier limits.
        batches: list[list] = [[]]
        used = 0
        for ev in evidence:
            size = len(fence_untrusted(ev.id, ev.passage.source_label, ev.passage.text)) + 2
            if batches[-1] and used + size > FIGURE_PROMPT_CHARS:
                if len(batches) == FIGURE_BATCHES:
                    break
                batches.append([])
                used = 0
            batches[-1].append(ev)
            used += size
        items: list = []
        for batch in batches:
            user = prompts.EXTRACT_FIGURES.format(
                metrics="; ".join(f"{name}: {spec['label']}" for name, spec in METRICS.items()),
                evidence=build_prompt_context(batch, max_chars=FIGURE_PROMPT_CHARS + 2000),
            )
            try:
                result = self.provider.complete_json(prompts.SYSTEM_BASE, user, purpose="figure_extraction")
            except ProviderError as exc:
                emit("fallback", f"figure_extraction: LLM unavailable ({exc.message}); figures come from "
                                 "the pattern extractor only.", {"purpose": "figure_extraction",
                                                                 "reason": exc.message})
                if not items:
                    return None
                break
            emit("llm_call", "LLM call for figure_extraction", {
                "purpose": "figure_extraction", "model": result.model, "passages": len(batch),
                "latency_ms": round(result.latency_ms, 1), "attempts": result.attempts, "usage": result.usage,
            })
            found = result.data.get("figures") if isinstance(result.data, dict) else None
            items.extend(found if isinstance(found, list) else [])
        accepted, rejected = verify_llm_figures(items, pool, {d["id"]: d for d in documents}, preceding)
        emit("verification", f"Model figures: {len(accepted)} accepted, {len(rejected)} rejected by the "
                             "figure check", {"accepted": len(accepted),
                                              "rejected": [r["reason"] for r in rejected][:20]})
        return accepted

    def analyze_task(self, task: str, documents: list[dict], emit: EventSink) -> TaskAnalysis:
        if self.uses_llm:
            user = prompts.ANALYZE_TASK.format(
                task=task, documents=", ".join(d["filename"] for d in documents),
                metrics=", ".join(sorted(METRICS)),
            )
            analysis = self._try_llm("task_analysis", user, TaskAnalysis, emit)
            if analysis:
                analysis.metrics_of_interest = [m for m in analysis.metrics_of_interest if m in METRICS]
                # What the task literally asks for is never dropped by the model's reading of it:
                # "main risks" always runs the risk scan, "compare" the comparisons, and so on.
                rules = self._analyze_deterministic(task, documents)
                analysis.needs_risk_analysis = analysis.needs_risk_analysis or rules.needs_risk_analysis
                analysis.needs_comparison = analysis.needs_comparison or rules.needs_comparison
                analysis.needs_contradiction_check = (analysis.needs_contradiction_check
                                                      or rules.needs_contradiction_check)
                if not analysis.metrics_of_interest:
                    analysis.metrics_of_interest = rules.metrics_of_interest
                return analysis
        return self._analyze_deterministic(task, documents)

    def _analyze_deterministic(self, task: str, documents: list[dict]) -> TaskAnalysis:
        text = fold(task)
        risk = _has(text, ["risk", "threat", "exposure", "vulnerab", "uncertaint", "danger"])
        financial = _has(text, ["financ", "revenue", "profit", "income", "margin", "debt", "cash",
                                "ebitda", "leverage", "figure", "metric", "number", "performance",
                                "sales", "earnings"])
        comparison = _has(text, ["compar", "contrast", "differ", "versus", " vs", "across",
                                 "between", "each document", "benchmark"])
        contradiction = _has(text, ["contradict", "inconsisten", "discrepan", "conflict",
                                    "disagree", "mismatch", "consistent"])
        metrics = [m for m, spec in METRICS.items()
                   if any(fold(kw) in text for kw in spec["keywords"])]
        if (financial or contradiction) and not metrics:
            metrics = list(DEFAULT_FINANCIAL_METRICS)
        if risk:
            metrics += [m for m in RISK_METRICS if m not in metrics]
        focus = [name for name, flag in (("risks", risk), ("financial metrics", financial),
                                         ("cross-document comparison", comparison),
                                         ("contradictions", contradiction)) if flag]
        evidence_needed = ["document scope and subject"]
        if risk:
            evidence_needed.append("risk statements with their source")
        if metrics:
            evidence_needed.append("reported figures with period and unit: "
                                   + ", ".join(METRICS[m]["label"] for m in metrics))
        if comparison or contradiction or len(documents) > 1:
            evidence_needed.append("the same metric reported by more than one document")
        return TaskAnalysis(
            objective=task.strip()[:600],
            focus_areas=focus or ["general question answering"],
            needs_risk_analysis=risk,
            needs_financial_metrics=bool(metrics),
            needs_comparison=comparison or len(documents) > 1,
            needs_contradiction_check=contradiction or (comparison and bool(metrics)),
            metrics_of_interest=metrics[:10],
            evidence_needed=evidence_needed,
        )

    # ---- 2. Planning ------------------------------------------------------------------
    def plan(self, task: str, analysis: TaskAnalysis, documents: list[dict],
             emit: EventSink) -> ResearchPlan:
        if self.uses_llm:
            user = prompts.PLAN_RESEARCH.format(
                task=task, analysis=analysis.model_dump_json(), max_questions=self.max_questions,
                documents="; ".join(f"{d['id']}: {d['filename']}" for d in documents),
                tools=json.dumps(self.tool_descriptions, indent=1)[:6000],
            )
            plan = self._try_llm("research_planning", user, ResearchPlan, emit)
            if plan:
                plan.questions = plan.questions[: self.max_questions]
                # The workflow always adds the deterministic tool calls it relies on.
                plan.tool_calls = self._merge_tool_calls(
                    plan.tool_calls, self._deterministic_tool_calls(analysis, documents))
                return plan
        return self._plan_deterministic(task, analysis, documents)

    def _deterministic_tool_calls(self, analysis: TaskAnalysis, documents: list[dict]) -> list[ToolCall]:
        calls = [ToolCall(tool="document_statistics", args={}, reason="Document sizes for context")]
        metrics = analysis.metrics_of_interest[:8]
        for metric in metrics:
            spec = METRICS[metric]
            query = f"{spec['label']} " + " ".join(spec["keywords"][:2])
            for doc in documents:
                calls.append(ToolCall(
                    tool="search_documents",
                    args={"query": query, "top_k": FIGURE_PASSAGES_PER_DOCUMENT, "document_ids": [doc["id"]],
                          "question_id": "Q-FIG"},
                    reason=f"Find {spec['label']} in {doc['filename']}",
                ))
        if metrics:
            calls.append(ToolCall(tool="extract_figures", args={"metrics": metrics},
                                  reason="Pull reported figures out of the evidence"))
            for metric in metrics:
                calls.append(ToolCall(tool="compare_metric", args={"metric": metric},
                                      reason=f"Compare {METRICS[metric]['label']} across documents"))
        if analysis.needs_risk_analysis:
            calls.append(ToolCall(tool="scan_risks", args={}, reason="Group risk statements"))
        return calls

    @staticmethod
    def _merge_tool_calls(primary: list[ToolCall], required: list[ToolCall]) -> list[ToolCall]:
        seen = {(c.tool, json.dumps(c.args, sort_keys=True)) for c in primary}
        merged = list(primary)
        for call in required:
            key = (call.tool, json.dumps(call.args, sort_keys=True))
            if key not in seen:
                merged.append(call)
                seen.add(key)
        # extract_figures must run before compare_metric
        merged.sort(key=lambda c: {"search_documents": 0, "document_statistics": 1,
                                   "extract_figures": 2, "compare_metric": 3}.get(c.tool, 4))
        return merged[:80]

    def _plan_deterministic(self, task: str, analysis: TaskAnalysis,
                            documents: list[dict]) -> ResearchPlan:
        questions = [
            ResearchQuestion(id="Q1", question="What does each document cover, and which "
                             "organisation is it about?", category="overview",
                             search_queries=["overview purpose of this report company profile",
                                             "summary highlights of the year"]),
            ResearchQuestion(id="Q2", question=task.strip()[:300], category="general",
                             search_queries=[task.strip()[:200]]),
        ]
        if analysis.needs_risk_analysis:
            questions.append(ResearchQuestion(
                id=f"Q{len(questions) + 1}", question="Which risks do the documents identify, and "
                "how do they describe them?", category="risk", search_queries=RISK_QUERIES))
        if analysis.metrics_of_interest:
            labels = [METRICS[m]["label"] for m in analysis.metrics_of_interest[:8]]
            questions.append(ResearchQuestion(
                id=f"Q{len(questions) + 1}",
                question="Which figures are reported for " + ", ".join(labels) + "?",
                category="financial",
                search_queries=[f"{label} 2025 reported" for label in labels][:6]))
        if analysis.needs_comparison and len(documents) > 1:
            questions.append(ResearchQuestion(
                id=f"Q{len(questions) + 1}",
                question="Where do the documents agree or disagree?", category="comparison",
                search_queries=["estimates differ from reported figures", "compared with",
                                "our view outlook expectations"]))
        return ResearchPlan(questions=questions[: self.max_questions],
                            tool_calls=self._deterministic_tool_calls(analysis, documents))

    # ---- 3. Synthesis -----------------------------------------------------------------
    def synthesize(self, task: str, plan: ResearchPlan, pool: EvidencePool,
                   tool_results: list[ToolResult], documents: list[dict],
                   computations: list[dict], emit: EventSink) -> SynthesisOutput:
        deterministic = self._synthesize_deterministic(plan, pool, tool_results, documents,
                                                       computations)
        if not self.uses_llm:
            return deterministic
        evidence = [e for e in pool.all() if not e.passage.injection_flag]
        user = prompts.SYNTHESIZE.format(
            task=task,
            questions=json.dumps([q.model_dump(include={"id", "question"}) for q in plan.questions]),
            tool_results=json.dumps(_compact_tool_results(tool_results), default=str)[:5000],
            evidence=build_prompt_context(evidence, max_chars=9000),
        )
        llm = self._synthesis_from_llm(user, emit)
        if not llm:
            return deterministic
        # Tool-derived findings (figures, trends, contradictions) are always kept: they
        # are computed, not written, and the LLM may summarise them less precisely.
        tool_findings = [f for f in deterministic.findings
                         if f.kind == "analysis" or f.category == "financial"]
        if not any(f.category == "risk" for f in llm.findings):
            # The task asked for risks but the model wrote none: keep the risk statements the
            # risk-scan tool found in the evidence (each is a cited sentence).
            tool_findings += [f for f in deterministic.findings if f.category == "risk"]
        statements = {f.statement.strip().lower() for f in llm.findings}
        merged = llm.findings + [f for f in tool_findings if f.statement.lower() not in statements]
        return SynthesisOutput(findings=merged,
                               missing_information=llm.missing_information + deterministic.missing_information)

    def _synthesize_deterministic(self, plan: ResearchPlan, pool: EvidencePool,
                                  tool_results: list[ToolResult], documents: list[dict],
                                  computations: list[dict] | None = None) -> SynthesisOutput:
        computations = computations or []
        findings: list[Finding] = []
        missing: list[str] = []
        used_sentences: set[str] = set()
        by_tool: dict[str, list[ToolResult]] = {}
        for result in tool_results:
            if result.ok:
                by_tool.setdefault(result.tool, []).append(result)
        doc_entities = {d["id"]: d.get("entity") for d in documents}

        def add(finding: Finding) -> None:
            if finding.statement.lower() in {f.statement.lower() for f in findings}:
                return
            findings.append(finding)

        # Overview: the most descriptive sentence of each document's retrieved text.
        overview_q = next((q for q in plan.questions if q.category == "overview"), None)
        for doc in documents:
            evidence = [e for e in pool.all() if e.passage.document_id == doc["id"]]
            if not evidence:
                missing.append(f"No relevant passage was retrieved from {doc['filename']}.")
                continue
            first = sorted(evidence, key=lambda e: (e.passage.page_number, e.passage.chunk_index))[0]
            sentence = _best_sentence(first.passage.text, ["report", "provides", "covers", "is a",
                                                           "operates", "summar", "note", "update"])
            if sentence:
                used_sentences.add(sentence)
                add(Finding(question_id=overview_q.id if overview_q else None, category="overview",
                            kind="fact", statement=sentence, evidence_ids=[first.id]))

        # Figures reported in the evidence (from extract_figures).
        figure_result = (by_tool.get("extract_figures") or [None])[-1]
        if figure_result:
            fin_q = next((q for q in plan.questions if q.category == "financial"), None)
            seen_keys = set()
            for fig in figure_result.output.get("figures", []):
                if fig["is_change"] or fig.get("is_forecast") or fig.get("is_segment") \
                        or fig.get("is_comparative") or not fig["period"]:
                    continue
                key = (fig["document_id"], fig["metric"], fig["period"], fig["unit"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                subject = fig.get("entity") or doc_entities.get(fig["document_id"]) or "The document"
                template = METRICS[fig["metric"]].get(
                    "template", "{subject}: {label} {verb} {value} {when}.")
                label = _in_sentence(fig["metric_label"])
                statement = template.format(
                    subject=subject, label=label, verb="were" if label.endswith("s") else "was",
                    when=(f"at {fig['period']}" if re.fullmatch(r"\d{1,2} [A-Z][a-z]{2} \d{4}", fig["period"])
                          else f"in {fig['period']}"),
                    keyword=fig["keyword"],
                    value=_fmt_value(fig["value"], fig["unit"]), period=fig["period"])
                add(Finding(question_id=fin_q.id if fin_q else None, category="financial",
                            kind="fact", statement=statement, evidence_ids=[fig["evidence_id"]]))

            # Figures whose period the sentence does not state ("Revenue amounted to USD 14.2bn
            # (USD 15.8bn)" under a "Review Q3 2025" heading) are quoted as written, one sentence
            # per document and metric, so no period is invented. The earliest page wins: reports
            # open with the group headline figures, segments and year-to-date tables come later.
            undated: dict[tuple, dict] = {}
            segment_sentences = {f.get("sentence") for f in figure_result.output.get("figures", [])
                                 if f.get("is_segment")}  # "Ocean's EBITDA ... and the margin ..."
            for fig in figure_result.output.get("figures", []):
                if fig["period"] or fig["is_change"] or fig.get("is_forecast") or fig.get("is_segment") \
                        or fig.get("is_comparative"):
                    continue
                if any(k[0] == fig["document_id"] and k[1] == fig["metric"] for k in seen_keys):
                    continue  # a dated figure already covers this metric for this document
                sentence = fig.get("sentence") or ""
                if not (40 <= len(sentence) <= 400 and is_prose(sentence)) or sentence in used_sentences \
                        or sentence in segment_sentences:
                    continue
                key = (fig["document_id"], fig["metric"])
                best = undated.get(key)
                if best is None or fig["page_number"] < best["page_number"]:
                    undated[key] = fig
            for fig in undated.values():
                used_sentences.add(fig["sentence"])
                add(Finding(question_id=fin_q.id if fin_q else None, category="financial",
                            kind="fact", statement=fig["sentence"], evidence_ids=[fig["evidence_id"]]))

        # Trends computed by the calculate tool (inputs and evidence recorded by the workflow).
        calc_by_id = {c.id: c for c in by_tool.get("calculate", [])}
        for comp in computations:
            calc = calc_by_id.get(comp["tool_result_id"])
            if not calc:
                continue
            out = calc.output or {}
            values = out["values"]
            direction = "increased" if out["result"] > 0 else "decreased"
            add(Finding(category="financial", kind="analysis",
                        statement=f"{comp['label']} {direction} by {abs(out['result']):.2f}% "
                                  f"from {comp['from_period']} to {comp['to_period']} "
                                  f"({values[0]:g} to {values[1]:g}).",
                        evidence_ids=comp["evidence_ids"], tool_result_ids=[calc.id]))

        # Contradictions and consistency checks from compare_metric.
        for comp in by_tool.get("compare_metric", []):
            out = comp.output or {}
            for c in out.get("contradictions", []):
                parts = [f"{_fmt_value(v['value'], c['unit'])} ({v['filename']})" for v in c["values"]]
                add(Finding(category="comparison", kind="analysis",
                            statement=f"Sources disagree on {c['entity']} "
                                      f"{_in_sentence(c['metric_label'])} for {c['period']}: "
                                      + " vs ".join(parts) + ".",
                            evidence_ids=sorted({v["evidence_id"] for v in c["values"]}),
                            tool_result_ids=[comp.id]))
            absent = out.get("documents_without_value", [])
            if absent:  # one line per metric, not one per document and metric
                missing.append(f"{out.get('metric_label')} was not found in: {', '.join(absent)}.")

        # Risks grouped by scan_risks.
        risk_q = next((q for q in plan.questions if q.category == "risk"), None)
        scans = [r for r in by_tool.get("scan_risks", []) if r.ok]
        if scans and not any(r.output.get("categories") for r in scans):
            missing.append("No risk statements were found in the retrieved passages.")
        for scan in scans:
            for cat in scan.output.get("categories", []):
                per_doc: dict[str, dict] = {}
                for ev in cat["evidence"]:
                    per_doc.setdefault(ev["filename"], ev)
                for ev in list(per_doc.values())[:2]:
                    if ev["sentence"] in used_sentences:
                        continue
                    used_sentences.add(ev["sentence"])
                    add(Finding(question_id=risk_q.id if risk_q else None, category="risk",
                                kind="fact", statement=ev["sentence"], evidence_ids=[ev["evidence_id"]]))
                if len(per_doc) >= 2:
                    # Cite one passage per document, so the count matches the citations.
                    ids = [ev["evidence_id"] for ev in per_doc.values()][:8]
                    terms = sorted({ev["term"] for ev in cat["evidence"]})[:3]
                    count = NUMBER_WORDS.get(len(per_doc), "several")
                    add(Finding(question_id=risk_q.id if risk_q else None, category="risk",
                                kind="interpretation",
                                statement=f"{cat['label']} is discussed in {count} of the selected "
                                          f"documents ({', '.join(terms)}).",
                                evidence_ids=ids))


        # The task question itself: best remaining sentences.
        task_q = next((q for q in plan.questions if q.category == "general"), None)
        if task_q:
            evidence = pool.for_question(task_q.id)[:3]
            query_terms = set(content_terms(task_q.question))
            for ev in evidence:
                sentence = _best_sentence(ev.passage.text, list(query_terms))
                if sentence and sentence not in used_sentences:
                    used_sentences.add(sentence)
                    add(Finding(question_id=task_q.id, category="general", kind="fact",
                                statement=sentence, evidence_ids=[ev.id]))

        for q in plan.questions:
            if q.needs_evidence and not pool.for_question(q.id):
                missing.append(f"No evidence was retrieved for: {q.question}")

        for i, finding in enumerate(findings, start=1):
            finding.id = f"F{i}"
        return SynthesisOutput(findings=findings, missing_information=list(dict.fromkeys(missing)))

    # ---- 4. Narrative ------------------------------------------------------------------
    def narrative(self, task: str, findings: list[VerifiedFinding], contradictions: list[dict],
                  missing: list[str], documents: list[dict], emit: EventSink) -> NarrativeOutput:
        deterministic = self._narrative_deterministic(task, findings, contradictions, missing, documents)
        if not self.uses_llm:
            return deterministic
        user = prompts.NARRATIVE.format(
            task=task,
            findings=json.dumps([{"id": f.id, "kind": f.kind, "status": f.status,
                                  "statement": f.statement} for f in findings
                                 if f.status != "unsupported"])[:4500],
            contradictions=json.dumps(contradictions, default=str)[:2000],
            missing=json.dumps(missing)[:1500],
        )
        result = self._try_llm("report_narrative", user, NarrativeOutput, emit)
        if not result:
            return self._narrative_deterministic(task, findings, contradictions, missing, documents,
                                                 llm_fallback=True)
        # Internal ids mean nothing to a reader; remove them if the model wrote them anyway.
        result.generated_by_llm = True
        result.executive_summary = strip_internal_ids(result.executive_summary)
        result.conclusion = strip_internal_ids(result.conclusion)
        return result

    def deterministic_narrative(self, task, findings, contradictions, missing, documents) -> NarrativeOutput:
        """Template summary used when the model's summary had to be removed."""
        return self._narrative_deterministic(task, findings, contradictions, missing, documents,
                                             llm_fallback=self.uses_llm)

    @staticmethod
    def _narrative_deterministic(task, findings, contradictions, missing, documents,
                                 llm_fallback: bool = False) -> NarrativeOutput:
        kept = [f for f in findings if f.status != "unsupported"]
        verified = [f for f in kept if f.status == "verified"]
        risks = sorted({_risk_label(f.statement) for f in kept if f.category == "risk"} - {None})
        names = ", ".join(d["filename"] for d in documents)
        summary = [
            f"This report addresses the task \"{task.strip()[:200]}\" using {len(documents)} "
            f"document(s): {names}.",
            f"{len(kept)} finding(s) passed evidence verification ({len(verified)} fully verified).",
        ]
        if risks:
            summary.append("Risk themes supported by cited passages: " + ", ".join(risks) + ".")
        if contradictions:
            summary.append(
                f"{len(contradictions)} contradiction(s) between sources were detected, on: "
                + ", ".join(sorted({f"{_in_sentence(c['metric_label'])} ({c['period']})"
                                    for c in contradictions})) + ".")
        if missing:
            summary.append(f"{len(missing)} item(s) of requested information could not be found.")
        if llm_fallback:
            summary.append("The language model did not return a usable summary for this run, so this "
                           "text was assembled deterministically from the verified findings.")
        else:
            summary.append("Demo mode: this text was assembled deterministically from verified "
                           "findings; no language model wrote it.")
        conclusion = [
            "Every statement above cites the retrieved passage it comes from; findings that failed "
            "verification are listed separately and are not part of the analysis.",
        ]
        if contradictions:
            conclusion.append("The contradicting figures should be reconciled with the issuing "
                              "organisation before they are relied on.")
        if missing:
            conclusion.append("The missing information listed above limits how complete this "
                              "analysis can be.")
        return NarrativeOutput(executive_summary=" ".join(summary), conclusion=" ".join(conclusion))


# ---- helpers -------------------------------------------------------------------------------
_ABSENCE_RE = ABSENCE_RE


def _best_sentence(text: str, cue_words: list[str]) -> str | None:
    """The sentence with most cue words (ties: the longer one), ignoring headings."""
    best, best_score = None, -1.0
    cues = [fold(c) for c in cue_words if c]
    for sentence in split_sentences(text):
        if len(sentence) < 40 or len(sentence) > 400 or not is_prose(sentence) \
                or scan_for_injection(sentence).flagged:
            continue
        lowered = fold(sentence)
        score = sum(1 for c in cues if c and c in lowered) + min(len(sentence), 200) / 1000
        if score > best_score:
            best, best_score = sentence, score
    return best


def _risk_label(statement: str) -> str | None:
    lowered = statement.lower()
    for spec in RISK_LEXICON.values():
        if any(term in lowered for term in spec["terms"]):
            return spec["label"].lower()
    return None


def _compact_tool_results(results: list[ToolResult]) -> list[dict]:
    compact = []
    for r in results:
        if not r.ok or r.tool == "search_documents":
            continue
        out = r.output or {}
        if r.tool == "extract_figures":
            out = {"figures": [{k: f.get(k) for k in ("metric", "value", "unit", "period", "is_change",
                                                        "is_comparative", "evidence_id", "filename")}
                               for f in out.get("figures", [])][:40]}
        compact.append({"id": r.id, "tool": r.tool, "output": out})
    return compact
