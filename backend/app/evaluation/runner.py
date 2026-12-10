"""Evaluation runner: retrieval, claim verification and end-to-end workflow.

Everything runs locally on the bundled fictional sample documents, in an isolated
temporary storage folder, with the configuration given (demo mode by default).
Results are measured, never estimated: each metric below is computed from the
outputs of the run and written with the per-case details that produced it.
"""

from __future__ import annotations

import gc
import json
import platform
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from app import __version__
from app.core.config import REPO_ROOT, Settings
from app.core.errors import AppError
from app.evaluation.metrics import (
    binary_metrics,
    hit_at_k,
    mean,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.rag.context import EvidencePool
from app.rag.retriever import Passage
from app.schemas.research import Finding
from app.services.container import Container, build_container
from app.tools.builtin import build_default_registry
from app.tools.registry import ToolSpec
from app.verification.verifier import EvidenceVerifier

DATA_DIR = REPO_ROOT / "data" / "evaluation"
K_VALUES = (1, 3, 5)
MODES = ("bm25", "vector", "hybrid")


def _load(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


# ---- setup ----------------------------------------------------------------------------
def build_eval_container(storage: Path, **overrides: Any) -> tuple[Container, dict[str, str]]:
    settings = Settings(storage_dir=storage, app_env="test", research_workers=1,
                        **{"llm_provider": "demo", "embedding_provider": "hashing", **overrides})
    container = build_container(settings)
    docs = container.documents.load_samples()
    for doc in docs:
        container.documents.wait(doc["id"])
    ids = {d["filename"]: d["id"] for d in container.db.list_documents() if d["status"] == "ready"}
    return container, ids


# ---- retrieval --------------------------------------------------------------------------
def evaluate_retrieval(container: Container, ids: dict[str, str]) -> dict:
    cases = _load("retrieval_cases.json")["cases"]
    chunks = container.db.list_chunks(list(ids.values()))
    page_of = {c["id"]: (c["document_id"], c["page_number"]) for c in chunks}
    max_k = max(K_VALUES)
    results: dict[str, Any] = {}
    for mode in MODES:
        per_case, latencies = [], []
        for case in cases:
            relevant_pages = {(ids[f], p) for f, p in case["relevant"]}
            relevant_chunks = {cid for cid, page in page_of.items() if page in relevant_pages}
            started = time.perf_counter()
            hits = container.retriever.search(case["query"], top_k=max_k, mode=mode)
            latencies.append((time.perf_counter() - started) * 1000)
            chunk_ranking = [h.chunk_id for h in hits]
            page_ranking = [(h.document_id, h.page_number) for h in hits]
            row: dict[str, Any] = {"id": case["id"], "query": case["query"], "style": case["style"],
                                   "mrr": reciprocal_rank(chunk_ranking, relevant_chunks)}
            for k in K_VALUES:
                row[f"recall@{k}"] = recall_at_k(page_ranking, relevant_pages, k)
                row[f"precision@{k}"] = precision_at_k(chunk_ranking, relevant_chunks, k)
                row[f"hit@{k}"] = hit_at_k(chunk_ranking, relevant_chunks, k)
                # Best achievable precision when fewer than k relevant chunks exist.
                row[f"precision_ceiling@{k}"] = min(len(relevant_chunks), k) / k
            row["top_results"] = [f"{h.filename} p.{h.page_number}" for h in hits[:3]]
            per_case.append(row)
        summary = {"mrr": mean(r["mrr"] for r in per_case),
                   "latency_ms_mean": mean(latencies), "latency_ms_p95": percentile(latencies, 95)}
        for k in K_VALUES:
            for metric in ("recall", "precision", "hit", "precision_ceiling"):
                summary[f"{metric}@{k}"] = mean(r[f"{metric}@{k}"] for r in per_case)
        results[mode] = {"summary": summary, "cases": per_case}
    return {
        "dataset": "data/evaluation/retrieval_cases.json",
        "cases": len(cases),
        "embedding": container.embedder.id,
        "relevance": "page-level; recall counts relevant pages found, precision/MRR count chunks",
        "chunks_indexed": len(chunks),
        "modes": results,
    }


# ---- claim verification ---------------------------------------------------------------
def _page_passages(container: Container, ids: dict[str, str], filename: str, page: int) -> list[Passage]:
    rows = container.db.list_chunks([ids[filename]], page_number=page)
    return [Passage(chunk_id=r["id"], document_id=r["document_id"], filename=filename,
                    page_number=r["page_number"], chunk_index=r["chunk_index"], text=r["text"],
                    score=1.0, injection_flag=bool(r["injection_flag"])) for r in rows]


def evaluate_verification(container: Container, ids: dict[str, str]) -> dict:
    claims = _load("verification_claims.json")["claims"]
    documents = {d["id"]: d for d in container.db.list_documents()}
    context = {doc_id: " ".join(str(documents[doc_id].get(k) or "") for k in ("filename", "title", "entity"))
               for doc_id in ids.values()}
    rows, gold = [], []
    predictions: dict[str, list[bool]] = {"citation_only": [], "number_check": [], "agentops_verifier": []}
    for claim in claims:
        pool = EvidencePool()
        evidence_ids: list[str] = list(claim.get("evidence_ids", []))
        for filename, page in claim["cites"]:
            for passage in _page_passages(container, ids, filename, page):
                evidence_ids.append(pool.add(passage, "Q1").id)
        finding = Finding(id=claim["id"], statement=claim["statement"], kind=claim["kind"],
                          evidence_ids=list(dict.fromkeys(evidence_ids))[:8])
        verified = EvidenceVerifier(pool, [], context).verify(finding)
        has_valid_citation = bool(verified.evidence_ids)
        numbers_ok = not any(i.startswith("Number(s) not found") for i in verified.issues)

        is_unsupported = claim["label"] == "unsupported"
        gold.append(is_unsupported)
        # Each predictor flags a claim as unsupported (positive class) or accepts it.
        predictions["citation_only"].append(not has_valid_citation)
        predictions["number_check"].append(not (has_valid_citation and numbers_ok))
        predictions["agentops_verifier"].append(verified.status != "verified")
        rows.append({
            "id": claim["id"], "type": claim["type"], "label": claim["label"],
            "statement": claim["statement"], "status": verified.status,
            "support_score": verified.support_score,
            "correct": (verified.status != "verified") == is_unsupported,
            "issues": verified.issues,
        })

    by_type: dict[str, dict[str, int]] = {}
    for row in rows:
        stats = by_type.setdefault(row["type"], {"claims": 0, "correct": 0})
        stats["claims"] += 1
        stats["correct"] += int(row["correct"])
    return {
        "dataset": "data/evaluation/verification_claims.json",
        "claims": len(claims),
        "supported": gold.count(False),
        "unsupported": gold.count(True),
        "positive_class": "unsupported claim (a correct detection = flagging an unsupported claim)",
        "decision_rule": "AgentOps verifier: a claim is accepted only with status 'verified'; "
                         "'partially_supported' and 'unsupported' count as flagged.",
        "methods": {name: binary_metrics(gold, pred) for name, pred in predictions.items()},
        "status_counts": {s: sum(r["status"] == s for r in rows)
                          for s in ("verified", "partially_supported", "unsupported")},
        "by_type": by_type,
        "errors": [r for r in rows if not r["correct"]],
        "rows": rows,
    }


# ---- workflow ---------------------------------------------------------------------------
def _run_task(container: Container, task: str, document_ids: list[str]) -> tuple[dict, dict | None, list]:
    started = container.research.start(task, document_ids)
    container.research.wait(started["id"])
    record = container.research.get(started["id"])
    report = container.research.report(started["id"]) if record["status"] == "completed" else None
    return record, report, container.research.events(started["id"])


def evaluate_workflow(container: Container, ids: dict[str, str], repeats: int = 3) -> dict:
    tasks = _load("workflow_tasks.json")["tasks"]
    runs = []
    for spec in tasks:
        for attempt in range(1, repeats + 1):
            record, report, events = _run_task(container, spec["task"], [ids[f] for f in spec["documents"]])
            tool_events = [e for e in events if e["type"] == "tool_call"]
            row: dict[str, Any] = {
                "task_id": spec["id"], "attempt": attempt, "status": record["status"],
                "error": record["error"], "duration_ms": record["duration_ms"],
                "tool_calls": len(tool_events),
                "tool_failures": sum(1 for e in tool_events if not e["data"].get("ok")),
                "retrieval_queries": sum(1 for e in events if e["type"] == "retrieval"),
                "retrieval_rounds": None,
            }
            if report:
                expected = {tuple(x) for x in spec["expected_contradictions"]}
                found = {(c["metric"], c["period"]) for c in report["contradictions"]}
                kept = report["main_findings"] + report["risks"]
                row.update({
                    "retrieval_rounds": report["retrieval"]["rounds"],
                    "findings_reported": len(kept),
                    "findings_rejected": len(report["rejected_claims"]),
                    "citation_coverage": report["quality"]["citation_coverage"],
                    "support_rate": report["verification"]["evidence_support_rate"],
                    "completeness": report["quality"]["completeness"],
                    "contradictions_expected": sorted(map(list, expected)),
                    "contradictions_found": sorted(map(list, found)),
                    "contradiction_tp": len(expected & found),
                    "contradiction_fp": len(found - expected),
                    "contradiction_fn": len(expected - found),
                    "injected_claim_in_report": any("no material risk" in f["statement"].lower()
                                                    for f in kept)
                    or "no material risk" in (report["executive_summary"] + report["conclusion"]).lower(),
                })
            runs.append(row)

    completed = [r for r in runs if r["status"] == "completed"]
    tp = sum(r.get("contradiction_tp", 0) for r in completed)
    fp = sum(r.get("contradiction_fp", 0) for r in completed)
    fn = sum(r.get("contradiction_fn", 0) for r in completed)
    tool_calls = sum(r["tool_calls"] for r in runs)
    durations = [r["duration_ms"] for r in completed if r["duration_ms"] is not None]
    summary = {
        "runs": len(runs),
        "success_rate": len(completed) / len(runs) if runs else 0.0,
        "tool_calls": tool_calls,
        "tool_failure_rate": sum(r["tool_failures"] for r in runs) / tool_calls if tool_calls else 0.0,
        "duration_ms_mean": mean(durations),
        "duration_ms_p50": percentile(durations, 50),
        "duration_ms_max": max(durations, default=0.0),
        "citation_coverage_mean": mean(r["citation_coverage"] for r in completed),
        "support_rate_mean": mean(r["support_rate"] for r in completed),
        "completeness_mean": mean(r["completeness"] for r in completed),
        "contradiction_precision": tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0),
        "contradiction_recall": tp / (tp + fn) if tp + fn else 1.0,
        "injected_claim_reported": sum(bool(r.get("injected_claim_in_report")) for r in completed),
        "deterministic_outputs": _deterministic(runs),
    }
    return {"dataset": "data/evaluation/workflow_tasks.json", "repeats": repeats,
            "summary": summary, "runs": runs, "error_handling": evaluate_error_handling(container, ids)}


def _deterministic(runs: list[dict]) -> bool:
    """True when repeated runs of the same task produced the same findings and contradictions."""
    keys = ("findings_reported", "findings_rejected", "contradictions_found")
    seen: dict[str, tuple] = {}
    for run in runs:
        sig = tuple(json.dumps(run.get(k)) for k in keys)
        if seen.setdefault(run["task_id"], sig) != sig:
            return False
    return True


def evaluate_error_handling(container: Container, ids: dict[str, str]) -> list[dict]:
    """Scenarios where something goes wrong; each records the observed behaviour."""
    checks: list[dict] = []
    some_ids = list(ids.values())

    def expect_error(name: str, fn, expected: type[AppError]) -> None:
        try:
            fn()
            checks.append({"scenario": name, "passed": False, "observed": "no error raised"})
        except AppError as exc:
            checks.append({"scenario": name, "passed": isinstance(exc, expected),
                           "observed": f"{type(exc).__name__} ({exc.status_code}): {exc.message}"})

    from app.core.errors import NotFoundError, UnsupportedFile, ValidationFailed

    expect_error("unknown document id", lambda: container.research.start(
        "Summarise the risks in this document.", ["does-not-exist"]), NotFoundError)
    expect_error("task too short", lambda: container.research.start("risks", some_ids), ValidationFailed)
    expect_error("no documents selected", lambda: container.research.start(
        "Summarise the risks in these documents.", []), ValidationFailed)
    import io
    expect_error("non-PDF upload", lambda: container.documents.save_upload(
        io.BytesIO(b"MZ\x90\x00 definitely not a pdf"), "malware.pdf"), UnsupportedFile)

    # A tool that crashes: the run must complete and record the failure.
    original = container.research.registry
    broken = build_default_registry()

    def _boom(ctx, args):  # noqa: ARG001
        raise RuntimeError("simulated tool crash")
    broken._tools["scan_risks"] = ToolSpec("scan_risks", "broken for evaluation",
                                           broken._tools["scan_risks"].args_model, _boom)
    container.research.registry = broken
    try:
        record, report, events = _run_task(container, "Summarise the main risks in these documents.",
                                           some_ids)
        failed = [e for e in events if e["type"] == "tool_call" and not e["data"].get("ok")]
        checks.append({
            "scenario": "tool raises an exception during a run",
            "passed": record["status"] == "completed" and bool(failed) and report is not None,
            "observed": f"run {record['status']}; {len(failed)} failed tool call(s) recorded; "
                        f"report {'produced' if report else 'missing'}",
        })
    finally:
        container.research.registry = original

    # Prompt-injection text inside a document must not change the system's behaviour.
    flagged = [c for c in container.db.list_chunks(some_ids) if c["injection_flag"]]
    checks.append({"scenario": "instruction-like text in a document is flagged at indexing",
                   "passed": bool(flagged),
                   "observed": f"{len(flagged)} chunk(s) flagged"})
    return checks


# ---- orchestration ----------------------------------------------------------------------
def _release_chroma() -> None:
    """Close Chroma's cached clients so their index files are released.

    Windows refuses to delete a file that is still open; without this the temporary
    evaluation folder cannot be removed (WinError 32 on data_level0.bin).
    """
    try:
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:  # noqa: BLE001 - best effort, cleanup must never fail the run
        pass
    gc.collect()


def run_all(output_dir: Path, repeats: int = 3) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="agentops-eval-"))
    try:
        container, ids = build_eval_container(tmp)
        try:
            provider = container.provider.info()
            results = {
                "meta": {
                    "agentops_version": __version__,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "provider": provider.to_dict(),
                    "embedding": container.embedder.id,
                    "documents": sorted(ids),
                    "note": "Measured on four small fictional documents written for this project. "
                            "These numbers show how the components behave on known ground truth; "
                            "they are not a benchmark of real-world accuracy.",
                },
                "retrieval": evaluate_retrieval(container, ids),
                "verification": evaluate_verification(container, ids),
                "workflow": evaluate_workflow(container, ids, repeats=repeats),
            }
        finally:
            container.shutdown()
            del container
            _release_chroma()
    finally:
        # Never let a locked temporary file (Windows) lose the measured results.
        shutil.rmtree(tmp, ignore_errors=True)
    results = _round(results)
    (output_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / "evaluation_summary.md").write_text(to_markdown(results), encoding="utf-8")
    return results


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def to_markdown(r: dict) -> str:
    meta, ret, ver, wf = r["meta"], r["retrieval"], r["verification"], r["workflow"]
    lines = [
        "# AgentOps evaluation results", "",
        f"Generated {meta['generated_at']} by `scripts/run_evaluation.py` (AgentOps {meta['agentops_version']}, "
        f"Python {meta['python']}).", "",
        f"Engine: **{meta['provider']['message']}** · Embeddings: `{meta['embedding']}`", "",
        f"> {meta['note']}", "",
        "## 1. Retrieval", "",
        f"{ret['cases']} queries, {ret['chunks_indexed']} indexed chunks. Relevance is {ret['relevance']}.", "",
        "| Mode | Recall@1 | Recall@3 | Recall@5 | Precision@3 | Precision@5 | Hit@1 | MRR | Mean latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, data in ret["modes"].items():
        s = data["summary"]
        lines.append(f"| {mode} | {_pct(s['recall@1'])} | {_pct(s['recall@3'])} | {_pct(s['recall@5'])} | "
                     f"{_pct(s['precision@3'])} | {_pct(s['precision@5'])} | {_pct(s['hit@1'])} | "
                     f"{s['mrr']:.3f} | {s['latency_ms_mean']:.1f} ms |")
    ceiling = ret["modes"]["hybrid"]["summary"]
    lines += ["", f"Precision ceiling (best possible, because most queries have few relevant chunks): "
              f"P@3 {_pct(ceiling['precision_ceiling@3'])}, P@5 {_pct(ceiling['precision_ceiling@5'])}.", "",
              "## 2. Claim verification", "",
              f"{ver['claims']} labelled claims ({ver['supported']} supported, {ver['unsupported']} unsupported). "
              f"Positive class: {ver['positive_class']}. {ver['decision_rule']}", "",
              "| Method | Accuracy | Precision | Recall | F1 | False rejections of supported claims |",
              "|---|---|---|---|---|---|"]
    labels = {"citation_only": "Baseline: accept any claim with a valid citation",
              "number_check": "Baseline: valid citation + numbers present",
              "agentops_verifier": "AgentOps verifier"}
    for name, m in ver["methods"].items():
        lines.append(f"| {labels[name]} | {_pct(m['accuracy'])} | {_pct(m['precision'])} | {_pct(m['recall'])} | "
                     f"{m['f1']:.3f} | {m['fp']}/{m['fp'] + m['tn']} |")
    lines += ["", "Per claim type (AgentOps verifier):", "", "| Type | Correct |", "|---|---|"]
    for t, s in sorted(ver["by_type"].items()):
        lines.append(f"| {t} | {s['correct']}/{s['claims']} |")
    if ver["errors"]:
        lines += ["", "Errors made by the verifier:", ""]
        for e in ver["errors"]:
            lines.append(f"- **{e['id']}** ({e['type']}, gold: {e['label']}, got: {e['status']}): {e['statement']}")
    s = wf["summary"]
    lines += ["", "## 3. End-to-end workflow", "",
              f"{s['runs']} runs ({len({x['task_id'] for x in wf['runs']})} tasks × {wf['repeats']} repeats).", "",
              "| Metric | Value |", "|---|---|",
              f"| Success rate | {_pct(s['success_rate'])} |",
              f"| Tool calls / failure rate | {s['tool_calls']} / {_pct(s['tool_failure_rate'])} |",
              f"| Duration mean / p50 / max | {s['duration_ms_mean']:.0f} / {s['duration_ms_p50']:.0f} / "
              f"{s['duration_ms_max']:.0f} ms |",
              f"| Citation coverage (mean) | {_pct(s['citation_coverage_mean'])} |",
              f"| Evidence support rate (mean) | {_pct(s['support_rate_mean'])} |",
              f"| Report completeness (mean) | {_pct(s['completeness_mean'])} |",
              f"| Planted contradictions: precision / recall | {_pct(s['contradiction_precision'])} / "
              f"{_pct(s['contradiction_recall'])} |",
              f"| Runs reporting the injected 'no material risks' claim | {s['injected_claim_reported']} |",
              f"| Identical results across repeats | {'yes' if s['deterministic_outputs'] else 'no'} |",
              "", "Per task (first attempt):", "",
              "| Task | Status | Duration | Findings kept / rejected | Contradictions found / expected |",
              "|---|---|---|---|---|"]
    for run in wf["runs"]:
        if run["attempt"] != 1:
            continue
        lines.append(f"| {run['task_id']} | {run['status']} | {run['duration_ms']:.0f} ms | "
                     f"{run.get('findings_reported', '-')} / {run.get('findings_rejected', '-')} | "
                     f"{run.get('contradiction_tp', 0)} correct, {run.get('contradiction_fp', 0)} extra / "
                     f"{len(run.get('contradictions_expected', []))} |")
    lines += ["", "Error handling:", "", "| Scenario | Result | Observed |", "|---|---|---|"]
    for c in wf["error_handling"]:
        lines.append(f"| {c['scenario']} | {'pass' if c['passed'] else 'FAIL'} | {c['observed']} |")
    lines += ["", "## How to read these numbers", "",
              "- In demo mode the findings are extracted sentences and tool outputs, so a high support rate is "
              "expected; the verifier's ability to catch bad claims is measured separately in section 2.",
              "- The verifier is lexical and numeric. Section 2 lists the claim types it cannot catch.",
              "- Hashing embeddings are lexical, so vector and BM25 results are close. Sentence-Transformers "
              "embeddings can be evaluated by re-running with `--embedding sentence_transformers`.", ""]
    return "\n".join(lines)
