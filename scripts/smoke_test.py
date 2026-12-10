"""End-to-end smoke test against a RUNNING AgentOps backend (default http://127.0.0.1:8000).

    python scripts/smoke_test.py
    python scripts/smoke_test.py --base http://127.0.0.1:8000

Uploads one sample PDF, checks extraction/page metadata/search, runs one research task,
checks the report and citations, and exercises error handling. Prints PASS/FAIL per check.
Uses only the bundled fictional sample documents.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "sample_documents"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def wait_for(fn, timeout: float = 120, interval: float = 0.5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(interval)
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    api = httpx.Client(base_url=args.base.rstrip("/") + "/api/v1", timeout=60)

    # 1. Health and system information
    try:
        health = api.get("/health")
    except httpx.ConnectError:
        print(f"Cannot reach the backend at {args.base}.\n"
              "Start it first in another terminal (from the backend folder, .venv active):\n"
              "    python -m uvicorn app.main:app --port 8000")
        return 2
    check("health endpoint", health.status_code == 200 and health.json()["status"] == "ok", health.text[:120])
    system = api.get("/system").json()
    check("system info", "provider" in system and "embedding" in system,
          f"provider={system['provider']['name']} demo={system['provider']['is_demo']} "
          f"embedding={system['embedding']['id']}")
    check("swagger docs", httpx.get(args.base.rstrip("/") + "/docs").status_code == 200)

    # 2. Upload one PDF (a duplicate of an existing upload is reported, not re-indexed)
    pdf = SAMPLES / "kestrel_annual_report_2025.pdf"
    with pdf.open("rb") as fh:
        up = api.post("/documents", files=[("files", (pdf.name, fh, "application/pdf"))])
    body = up.json()
    doc = (body.get("documents") or [None])[0]
    doc_id = doc["id"] if doc else None
    check("PDF upload", up.status_code in (200, 201) and bool(doc_id),
          f"status {up.status_code}, id {doc_id}" + (" (already uploaded)" if doc and doc.get("duplicate") else ""))
    if not doc_id:
        return summary()

    status = wait_for(lambda: (s := api.get(f"/documents/{doc_id}/status").json())["status"] in
                      ("ready", "failed") and s)
    check("processing finished", bool(status) and status["status"] == "ready", str(status)[:160])

    # 3. Extraction and page metadata
    detail = api.get(f"/documents/{doc_id}").json()
    check("text extraction", detail["page_count"] == 3 and detail["chunk_count"] > 0,
          f"{detail['page_count']} pages, {detail['chunk_count']} chunks")
    page2 = api.get(f"/documents/{doc_id}/pages/2").json()
    check("page metadata preserved", page2["page_number"] == 2 and "term loan" in page2["text"],
          "page 2 contains the term-loan paragraph")
    pdf_resp = api.get(f"/documents/{doc_id}/file")
    check("original PDF served", pdf_resp.status_code == 200 and pdf_resp.content[:5] == b"%PDF-")

    # 4. Indexing and retrieval in every mode
    for mode in ("vector", "bm25", "hybrid"):
        r = api.post("/search", json={"query": "When does the term loan mature?", "mode": mode,
                                      "top_k": 3, "document_ids": [doc_id]}).json()
        top = r["results"][0] if r["results"] else None
        check(f"retrieval ({mode})", bool(top) and top["page_number"] == 2,
              f"top hit: {top['filename']} p.{top['page_number']} score {top['score']:.3f}" if top else "none")

    # 5. Research workflow
    task = api.post("/research", json={
        "task": "Identify the main financial risks and the key figures in this report, with citations.",
        "document_ids": [doc_id]})
    check("research accepted", task.status_code == 202, task.text[:120])
    task_id = task.json()["id"]
    final = wait_for(lambda: (t := api.get(f"/research/{task_id}").json())["status"] in
                     ("completed", "failed") and t, timeout=300)
    check("LangGraph workflow completed", bool(final) and final["status"] == "completed",
          f"{len(final['steps'])} steps, {final['duration_ms']} ms" if final else "timeout")
    events = api.get(f"/research/{task_id}/events").json()
    tools = [e for e in events if e["type"] == "tool_call"]
    check("tool execution", bool(tools) and all(e["data"]["ok"] for e in tools), f"{len(tools)} tool calls")
    report = api.get(f"/research/{task_id}/report").json()
    v = report["verification"]
    check("evidence verification", v["total_findings"] > 0,
          f"{v['verified']} verified / {v['partially_supported']} partial / {v['unsupported']} unsupported")

    # 6. Every citation must point to text that exists on the cited page
    evidence = {e["id"]: e for e in report["evidence"]}
    cited = [c for f in report["main_findings"] + report["risks"] for c in f["citations"]]
    bad = []
    pages: dict[int, str] = {}
    for c in cited:
        if c["page_number"] not in pages:
            pages[c["page_number"]] = api.get(f"/documents/{c['document_id']}/pages/{c['page_number']}").json()["text"]
        passage = evidence[c["evidence_id"]]["text"]
        if c["evidence_id"] not in evidence or passage[:60] not in pages[c["page_number"]].replace("\n", " ") \
                and passage[:60] not in pages[c["page_number"]]:
            bad.append(c["evidence_id"])
    check("citations reference real passages", bool(cited) and not bad,
          f"{len(cited)} citations checked against page text" + (f"; mismatches {bad}" if bad else ""))
    sections = report["quality"]
    check("report generation", sections["sections_present"] == sections["sections_required"],
          f"{sections['sections_present']}/{sections['sections_required']} sections")
    md = api.get(f"/research/{task_id}/report.md")
    check("markdown export", md.status_code == 200 and md.text.startswith("# "))

    # 7. Error handling
    r = api.post("/documents", files=[("files", ("notes.pdf", b"hello", "application/pdf"))])
    check("non-PDF rejected (415)", r.status_code == 415, r.json()["error"]["message"])
    r = api.post("/documents", files=[("files", ("big.pdf", b"%PDF-1.4" + b"0" * (int(system["limits"]["max_upload_mb"])
                                                                          * 1024 * 1024 + 10), "application/pdf"))])
    check("oversized file rejected (413)", r.status_code == 413, r.json()["error"]["message"])
    r = api.post("/research", json={"task": "short", "document_ids": [doc_id]})
    check("invalid task rejected (422)", r.status_code == 422, r.json()["error"]["code"])
    r = api.get("/documents/doesnotexist")
    check("unknown document (404)", r.status_code == 404, r.json()["error"]["message"])
    r = api.get("/research/doesnotexist/report")
    check("unknown report (404)", r.status_code == 404)
    return summary()


def summary() -> int:
    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("Failed: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
