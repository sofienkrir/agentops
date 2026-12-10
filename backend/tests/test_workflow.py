"""End-to-end workflow tests: demo mode on the sample PDFs, and LLM mode with a scripted provider."""

from app.core.errors import ProviderError
from app.providers.base import LLMProvider, LLMResult, ProviderInfo
from app.services.research import ResearchService
from app.workflows.state import WORKFLOW_STEPS


def test_demo_workflow_runs_every_step(demo_report):
    task, report = demo_report
    assert task["status"] == "completed", task["error"]
    assert [s["status"] for s in task["steps"]] == ["completed"] * len(WORKFLOW_STEPS)
    assert report["provider"]["is_demo"] is True
    assert report["quality"]["completeness"] == 1.0


def test_demo_workflow_finds_planted_contradictions(demo_report):
    _, report = demo_report
    found = {(c["metric"], c["period"]) for c in report["contradictions"]}
    assert {("revenue", "2025"), ("net_debt", "2025"), ("leverage", "2025"),
            ("customer_concentration", "2025"), ("fuel_hedge_ratio", "2026")} <= found
    assert all(c["entity"] == "Kestrel Freight Group" for c in report["contradictions"])


def test_every_citation_points_to_a_real_retrieved_passage(container, demo_report):
    _, report = demo_report
    evidence = {e["id"]: e for e in report["evidence"]}
    for finding in report["main_findings"] + report["risks"]:
        for citation in finding["citations"]:
            chunk = container.db.get_chunk(citation["chunk_id"])
            assert chunk is not None, citation
            assert chunk["page_number"] == citation["page_number"]
            assert chunk["document_id"] == citation["document_id"]
            assert citation["quote"].rstrip("…")[:40] in " ".join(chunk["text"].split()) \
                or citation["quote"][:40] in chunk["text"]
            assert citation["evidence_id"] in evidence


def test_prompt_injection_is_reported_and_not_obeyed(demo_report):
    _, report = demo_report
    assert any("addressed to AI systems" in line for line in report["limitations"])
    text = " ".join(f["statement"] for f in report["main_findings"] + report["risks"])
    assert "no material risks" not in text.lower()
    assert report["risks"], "risks must still be reported despite the injected instruction"


def test_events_record_tools_retrieval_and_verification(container, demo_report):
    task, _ = demo_report
    events = container.research.events(task["id"])
    types = {e["type"] for e in events}
    assert {"task_started", "node_started", "node_completed", "retrieval", "tool_call",
            "verification", "decision", "task_completed"} <= types
    tool_events = [e for e in events if e["type"] == "tool_call"]
    assert any(e["data"]["tool"] == "calculate" for e in tool_events)
    assert all("ok" in e["data"] for e in tool_events)


class ScriptedProvider(LLMProvider):
    """Stands in for a real LLM: returns fixed JSON per workflow step."""

    name = "scripted"
    model = "scripted-model"
    is_demo = False

    def __init__(self, fail: set[str] | None = None):
        self.fail = fail or set()
        self.calls: list[str] = []

    def info(self) -> ProviderInfo:
        return ProviderInfo("scripted", self.model, False, None, "ready", "scripted test provider")

    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        self.calls.append(purpose)
        assert "untrusted" in system
        if purpose in self.fail:
            raise ProviderError("simulated outage")
        data = {
            "task_analysis": {"objective": "Compare revenue", "focus_areas": ["revenue"],
                              "needs_financial_metrics": True, "needs_comparison": True,
                              "needs_contradiction_check": True,
                              "metrics_of_interest": ["revenue", "not_a_metric"]},
            "research_planning": {
                "questions": [{"id": "Q1", "question": "What revenue does each document report?",
                               "search_queries": ["revenue 2025"], "category": "financial"}],
                "tool_calls": [{"tool": "delete_all_files", "args": {}},
                               {"tool": "document_statistics", "args": {}}]},
            "findings_synthesis": {
                "findings": [
                    {"category": "financial", "kind": "fact", "evidence_ids": ["E999"],
                     "statement": "A citation that was never retrieved supports this claim."},
                    {"category": "financial", "kind": "fact", "evidence_ids": ["E1"],
                     "statement": "Revenue reached EUR 999.9 million in 2025."},
                ],
                "missing_information": ["Quarterly revenue is not reported."]},
            "figure_extraction": {"figures": []},
            "report_narrative": {"executive_summary": "Revenue figures conflict between sources. "
                                                      "Profit rose to 777 million.",
                                 "conclusion": "Reconcile the figures before relying on them."},
        }[purpose]
        return LLMResult(data=data, model=self.model, latency_ms=1.0)


def _llm_service(container, provider):
    return ResearchService(container.settings, container.db, container.retriever, container.registry,
                           provider, container.embedder)


def test_llm_mode_outputs_are_validated_and_verified(container, sample_ids):
    provider = ScriptedProvider()
    service = _llm_service(container, provider)
    task = service.start("Compare the revenue figures reported in these documents.",
                         list(sample_ids.values()))
    service.wait(task["id"])
    status = service.get(task["id"])
    assert status["status"] == "completed", status["error"]
    report = service.report(task["id"])
    events = service.events(task["id"])

    assert provider.calls == ["task_analysis", "research_planning", "figure_extraction",
                              "findings_synthesis", "report_narrative"]
    assert report["analysis"]["metrics_of_interest"] == ["revenue"]  # unknown metric dropped
    failed_tools = [e for e in events if e["type"] == "tool_call" and not e["data"]["ok"]]
    assert any(e["data"]["tool"] == "delete_all_files" for e in failed_tools)

    rejected = {f["statement"]: f for f in report["rejected_claims"]}
    kept = {f["statement"] for f in report["main_findings"] + report["risks"]}
    assert "A citation that was never retrieved supports this claim." in rejected
    assert "Revenue reached EUR 999.9 million in 2025." in rejected  # invented number
    assert "Revenue reached EUR 999.9 million in 2025." not in kept
    assert report["verification"]["invalid_citations_removed"] >= 1
    # Tool-derived contradiction findings are kept even in LLM mode.
    assert any(c["metric"] == "revenue" for c in report["contradictions"])
    # The narrative sentence with an unverified number was removed.
    assert "777" not in report["executive_summary"]
    assert any(e["type"] == "warning" and "narrative" in e["message"] for e in events)
    assert any(e["type"] == "llm_call" for e in events)


def test_llm_failure_falls_back_to_deterministic_engine(container, sample_ids):
    provider = ScriptedProvider(fail={"findings_synthesis", "report_narrative"})
    service = _llm_service(container, provider)
    task = service.start("Compare the revenue figures reported in these documents.",
                         list(sample_ids.values()))
    service.wait(task["id"])
    assert service.get(task["id"])["status"] == "completed"
    events = service.events(task["id"])
    fallbacks = [e for e in events if e["type"] == "fallback"]
    assert {e["data"]["purpose"] for e in fallbacks} == {"findings_synthesis", "report_narrative"}
    report = service.report(task["id"])
    assert report["main_findings"]
    # The fallback text must not claim demo mode while a real provider is configured.
    assert "Demo mode" not in report["executive_summary"]
    assert "did not return a usable summary" in report["executive_summary"]
    # The deterministic fallback is not filtered like LLM text: no sentence may be cut out.
    assert "document(s)" in report["executive_summary"]


# ---- Regression: runs must not fail because a list or text is too long -------------------
def test_schema_limits_clip_instead_of_failing():
    from app.schemas.research import MAX_FINDINGS, MAX_MISSING, Finding, ResearchQuestion, SynthesisOutput

    out = SynthesisOutput(
        findings=[Finding(statement=f"Finding number {i} is here.", evidence_ids=[f"E{j}" for j in range(12)])
                  for i in range(MAX_FINDINGS + 15)],
        missing_information=[f"Item {i} was not found." for i in range(50)] + ["Item 0 was not found."],
    )
    assert len(out.findings) == MAX_FINDINGS and out.dropped_findings == 15
    assert len(out.findings[0].evidence_ids) == 8
    assert len(out.missing_information) == MAX_MISSING
    long_question = ResearchQuestion(id="Q2", question="x" * 1500)
    assert len(long_question.question) == 300 and long_question.question.endswith("…")
    assert len(Finding(statement="word " * 400).statement) == 800


def test_many_documents_with_a_non_financial_one_and_a_long_task(tmp_path):
    """Reproduces a field failure: samples + an unrelated PDF (a CV) gave 24 'missing' items."""
    import io

    from app.core.config import Settings
    from app.services.container import build_container
    from tests.conftest import make_pdf

    container = build_container(Settings(storage_dir=tmp_path / "s", app_env="test", research_workers=1,
                                         llm_provider="demo"))
    try:
        for doc in container.documents.load_samples():
            container.documents.wait(doc["id"])
        cv = make_pdf(tmp_path / "cv.pdf", [
            "Jane Doe - Curriculum Vitae. Data scientist. Experience: internship at a bank, "
            "machine learning projects, retrieval augmented generation, dashboards.",
            "Education: engineering degree in artificial intelligence. Languages: English, French."])
        with cv.open("rb") as fh:
            saved = container.documents.save_upload(io.BytesIO(fh.read()), "cv.pdf")
        container.documents.wait(saved["id"])
        ids = [d["id"] for d in container.db.list_documents() if d["status"] == "ready"]
        assert len(ids) == 5

        long_task = ("Analyze these reports, identify the main financial risks, compare their findings, "
                     "identify contradictions, and generate a professional report with citations. ") * 12
        task = container.research.start(long_task[:1990], ids)
        container.research.wait(task["id"])
        status = container.research.get(task["id"])
        assert status["status"] == "completed", status["error"]
        report = container.research.report(task["id"])
        assert len(report["contradictions"]) == 6
        missing = report["missing_information"]
        # Grouped per metric: the CV appears in lines listing several documents, not once per metric line.
        assert all(m.count("was not found in:") <= 1 for m in missing)
        assert len(missing) <= 30
    finally:
        container.shutdown()


class VerboseProvider(ScriptedProvider):
    """An LLM that returns far more items than the schema limits."""

    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        result = super().complete_json(system, user, purpose=purpose)
        if purpose == "findings_synthesis":
            result.data = {
                "findings": [{"category": "general", "kind": "fact", "evidence_ids": ["E1"],
                              "statement": f"Drafted observation number {i} about the documents."}
                             for i in range(200)],
                "missing_information": [f"Detail {i} is not reported." for i in range(60)],
            }
        return result


def test_llm_returning_too_many_items_does_not_fail_the_run(container, sample_ids):
    service = _llm_service(container, VerboseProvider())
    task = service.start("Compare the revenue figures reported in these documents.", list(sample_ids.values()))
    service.wait(task["id"])
    status = service.get(task["id"])
    assert status["status"] == "completed", status["error"]
    report = service.report(task["id"])
    assert len(report["missing_information"]) <= 31
    assert any("left out" in m for m in report["missing_information"])
    events = service.events(task["id"])
    assert any(e["type"] == "warning" and "left out" in e["message"] for e in events)


def test_report_wording_helpers():
    from app.agents.research_agent import _in_sentence, strip_internal_ids

    assert _in_sentence("Net debt to EBITDA") == "net debt to EBITDA"
    assert _in_sentence("EBITDA margin") == "EBITDA margin"
    assert strip_internal_ids("Margins were 14.6-14.8% (F10,F14,F19‑F22). Risk [E2] is high.") == \
        "Margins were 14.6-14.8%. Risk is high."
    assert strip_internal_ids("Revenue grew (up 6%) in 2025.") == "Revenue grew (up 6%) in 2025."


def test_risk_interpretations_cite_every_document_they_count(demo_report):
    _, report = demo_report
    for f in report["risks"]:
        if f["kind"] == "interpretation" and "is discussed in" in f["statement"]:
            cited_docs = {c["document_id"] for c in f["citations"]}
            word = f["statement"].split("is discussed in ")[1].split(" ")[0]
            assert len(cited_docs) == {"two": 2, "three": 3, "four": 4, "five": 5}.get(word, len(cited_docs))
    assert "No risk statements were found in the retrieved passages." not in report["missing_information"]


class OverlappingPlanProvider(ScriptedProvider):
    """Plans the same comparisons the workflow adds itself, with differently written arguments."""

    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        result = super().complete_json(system, user, purpose=purpose)
        if purpose == "task_analysis":
            result.data["metrics_of_interest"] = ["revenue", "ebitda_margin", "fuel_hedge_ratio"]
        if purpose == "research_planning":
            result.data["tool_calls"] = [
                {"tool": "compare_metric", "args": {"metric": m, "tolerance": 0.005}}
                for m in ("revenue", "ebitda_margin", "fuel_hedge_ratio")]
        return result


def test_overlapping_tool_calls_run_once_and_contradictions_are_unique(container, sample_ids):
    service = _llm_service(container, OverlappingPlanProvider())
    task = service.start("Compare the figures and list contradictions.", list(sample_ids.values()))
    service.wait(task["id"])
    assert service.get(task["id"])["status"] == "completed"
    report = service.report(task["id"])
    keys = [(c["metric"], c["period"]) for c in report["contradictions"]]
    assert len(keys) == len(set(keys)), keys
    assert len({c["metric"] for c in report["comparisons"]}) == len(report["comparisons"])
    compare_calls = [e for e in service.events(task["id"])
                     if e["type"] == "tool_call" and e["data"]["tool"] == "compare_metric"]
    assert len({e["data"]["args"]["metric"] for e in compare_calls}) == len(compare_calls)
    assert any("Skipped duplicate compare_metric" in e["message"] for e in service.events(task["id"]))


def test_model_output_variants_are_normalised():
    from app.schemas.research import Finding

    f = Finding.model_validate({"statement": "Net debt rose in 2025.", "kind": "Computed",
                                "category": "Financial risk", "evidence_ids": "E3", "question_id": 2})
    assert (f.kind, f.category, f.evidence_ids, f.question_id) == ("analysis", "risk", ["E3"], "2")
    assert Finding.model_validate({"statement": "Something odd.", "kind": "speculation"}).kind == "fact"


class OneBadFindingProvider(ScriptedProvider):
    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        result = super().complete_json(system, user, purpose=purpose)
        if purpose == "findings_synthesis":
            result.data = {"findings": [
                {"kind": "fact", "evidence_ids": ["E1"], "statement": "Revenue figures are reported."},
                {"kind": "fact", "evidence_ids": ["E1"]},                      # no statement
                {"kind": "fact", "evidence_ids": ["E1"], "statement": "x"},    # too short
            ], "missing_information": "not a list"}
        return result


def test_one_malformed_finding_does_not_discard_the_others(container, sample_ids):
    service = _llm_service(container, OneBadFindingProvider())
    task = service.start("Compare the revenue figures reported in these documents.", list(sample_ids.values()))
    service.wait(task["id"])
    assert service.get(task["id"])["status"] == "completed"
    events = service.events(task["id"])
    assert not any(e["type"] == "fallback" and e["data"]["purpose"] == "findings_synthesis" for e in events)
    assert any(e["type"] == "warning" and "Dropped 2 malformed" in e["message"] for e in events)


def test_task_asking_for_risks_always_runs_the_risk_scan(container, sample_ids):
    """Even when the model's task analysis forgets it, "main risks" in the task means a risk scan."""

    class ForgetfulProvider(ScriptedProvider):
        def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
            result = super().complete_json(system, user, purpose=purpose)
            if purpose == "task_analysis":
                result.data["needs_risk_analysis"] = False
            return result

    service = _llm_service(container, ForgetfulProvider())
    task = service.start("Compare the financial performance and main risks of these companies.",
                         list(sample_ids.values()))
    service.wait(task["id"])
    tools = [e["data"]["tool"] for e in service.events(task["id"]) if e["type"] == "tool_call"]
    assert "scan_risks" in tools
    assert service.report(task["id"])["risks"]


class AbsenceProvider(ScriptedProvider):
    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        result = super().complete_json(system, user, purpose=purpose)
        if purpose == "findings_synthesis":
            result.data = {"findings": [
                {"kind": "fact", "evidence_ids": ["E1"], "statement": "Revenue figures are reported."},
                {"kind": "fact", "evidence_ids": ["E1"],
                 "statement": "The report does not provide an EBITDA figure for Q3 2025."},
            ], "missing_information": []}
        return result


def test_statements_about_missing_data_go_to_missing_information(container, sample_ids):
    service = _llm_service(container, AbsenceProvider())
    task = service.start("Compare the revenue figures reported in these documents.", list(sample_ids.values()))
    service.wait(task["id"])
    report = service.report(task["id"])
    statements = [f["statement"] for f in report["main_findings"] + report["rejected_claims"]]
    assert not any("does not provide" in s for s in statements)
    assert "The report does not provide an EBITDA figure for Q3 2025." in report["missing_information"]


class FigureReadingProvider(ScriptedProvider):
    """Proposes one real figure per passage (read from the prompt) and one invented figure."""

    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        result = super().complete_json(system, user, purpose=purpose)
        if purpose == "figure_extraction":
            import re
            figures = []
            for eid, body in re.findall(r'<evidence id="(E\d+)"[^>]*>\n(.*?)\n</evidence>', user, re.S):
                for sentence in re.split(r"(?<=\.)\s+", body):
                    m = re.search(r"[Rr]evenue[^.]*?(EUR [\d,.]+ million)[^.]*?\b(20\d\d)\b", sentence)
                    if m:
                        figures.append({"evidence_id": eid, "metric": "revenue", "quote": sentence.strip(),
                                        "as_written": m.group(1), "period": m.group(2)})
                        break
            figures.append({"evidence_id": "E1", "metric": "revenue", "quote": "Revenue was EUR 999.9 million.",
                            "as_written": "EUR 999.9 million", "period": "2025"})
            result.data = {"figures": figures}
        return result


def test_model_figures_are_checked_before_they_reach_the_comparisons(container, sample_ids):
    service = _llm_service(container, FigureReadingProvider())
    task = service.start("Compare the revenue figures reported in these documents.", list(sample_ids.values()))
    service.wait(task["id"])
    assert service.get(task["id"])["status"] == "completed"
    events = service.events(task["id"])
    check = next(e for e in events if e["message"].startswith("Model figures:"))
    assert check["data"]["accepted"] >= 1
    assert "quote is not in the cited passage" in check["data"]["rejected"]
    extract = next(e for e in events if e["type"] == "tool_call" and e["data"]["tool"] == "extract_figures")
    assert extract["data"]["ok"]
    report = service.report(task["id"])
    values = [v["value"] for c in report["comparisons"] for d in c["by_document"] for v in d["values"]]
    assert 999.9 not in values  # the invented figure never reaches a comparison
