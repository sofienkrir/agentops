"""HTTP-level tests through FastAPI's TestClient (same code path as the frontend)."""

import io
import time

from tests.conftest import make_pdf


def test_health_and_system(client):
    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok" and health["demo_mode"] is True
    system = client.get("/api/v1/system").json()
    assert system["provider"]["is_demo"] is True
    assert system["vector_store"]["vectors"] > 0
    assert [s["id"] for s in system["workflow"]["steps"]][0] == "analyze_task"
    assert {t["name"] for t in system["tools"]} >= {"search_documents", "calculate", "compare_metric"}


def test_stats_reflect_stored_data(client):
    stats = client.get("/api/v1/stats").json()
    assert stats["documents"].get("ready", 0) >= 4
    assert stats["chunks_indexed"] > 0


def test_upload_valid_pdf_then_inspect_and_delete(client, container, tmp_path):
    pdf = make_pdf(tmp_path / "upload.pdf", ["Upload test page one about widgets.",
                                              "Second page mentions gadgets and revenue."])
    res = client.post("/api/v1/documents",
                      files=[("files", ("my report.pdf", pdf.read_bytes(), "application/pdf"))])
    assert res.status_code == 200, res.text
    doc = res.json()["documents"][0]
    container.documents.wait(doc["id"])
    status = client.get(f"/api/v1/documents/{doc['id']}/status").json()
    assert status["status"] == "ready" and status["page_count"] == 2

    detail = client.get(f"/api/v1/documents/{doc['id']}").json()
    assert [p["page_number"] for p in detail["pages"]] == [1, 2]
    assert "stored_path" not in detail

    page = client.get(f"/api/v1/documents/{doc['id']}/pages/2").json()
    assert "gadgets" in page["text"] and page["chunks"][0]["id"].endswith(":p2:c1")
    assert client.get(f"/api/v1/documents/{doc['id']}/pages/9").status_code == 404

    file_res = client.get(f"/api/v1/documents/{doc['id']}/file")
    assert file_res.status_code == 200 and file_res.content.startswith(b"%PDF")

    search = client.post("/api/v1/search", json={"query": "gadgets", "document_ids": [doc["id"]]}).json()
    assert search["results"][0]["page_number"] == 2

    assert client.delete(f"/api/v1/documents/{doc['id']}").status_code == 204
    assert client.get(f"/api/v1/documents/{doc['id']}").status_code == 404
    gone = client.post("/api/v1/search", json={"query": "gadgets"}).json()["results"]
    assert all(r["document_id"] != doc["id"] for r in gone)


def test_duplicate_upload_is_detected(client, tmp_path):
    pdf = make_pdf(tmp_path / "dup.pdf", ["Duplicate detection text."]).read_bytes()
    first = client.post("/api/v1/documents", files=[("files", ("a.pdf", pdf, "application/pdf"))]).json()
    second = client.post("/api/v1/documents", files=[("files", ("b.pdf", pdf, "application/pdf"))]).json()
    assert second["documents"][0]["duplicate"] is True
    assert second["documents"][0]["id"] == first["documents"][0]["id"]


def test_upload_rejects_non_pdf_and_oversized_files(client):
    fake = client.post("/api/v1/documents", files=[("files", ("x.pdf", b"MZ\x90 not a pdf", "application/pdf"))])
    assert fake.status_code == 415 and fake.json()["error"]["code"] == "unsupported_file"
    wrong_ext = client.post("/api/v1/documents", files=[("files", ("x.exe", b"%PDF-1.4", "application/pdf"))])
    assert wrong_ext.status_code == 415
    big = b"%PDF-1.4\n" + b"0" * (3 * 1024 * 1024)  # test settings: 2 MB limit
    too_big = client.post("/api/v1/documents", files=[("files", ("big.pdf", io.BytesIO(big), "application/pdf"))])
    assert too_big.status_code == 413
    empty = client.post("/api/v1/documents", files=[("files", ("e.pdf", b"", "application/pdf"))])
    assert empty.status_code == 422


def test_partial_upload_reports_per_file_errors(client, tmp_path):
    good = make_pdf(tmp_path / "good.pdf", ["Partial upload good file."]).read_bytes()
    res = client.post("/api/v1/documents", files=[
        ("files", ("good.pdf", good, "application/pdf")),
        ("files", ("bad.pdf", b"not a pdf", "application/pdf")),
    ]).json()
    assert len(res["documents"]) == 1 and res["errors"][0]["code"] == "unsupported_file"


def test_corrupt_pdf_is_marked_failed_with_message(client, container):
    res = client.post("/api/v1/documents", files=[("files", ("broken.pdf", b"%PDF-1.4 garbage", "application/pdf"))])
    doc = res.json()["documents"][0]
    container.documents.wait(doc["id"])
    status = client.get(f"/api/v1/documents/{doc['id']}/status").json()
    assert status["status"] == "failed" and status["error"]


def test_search_validation_and_modes(client):
    assert client.post("/api/v1/search", json={"query": "x"}).status_code == 422
    for mode in ("hybrid", "vector", "bm25"):
        body = client.post("/api/v1/search", json={"query": "term loan refinancing", "mode": mode}).json()
        assert body["mode"] == mode and body["results"]
        assert all({"filename", "page_number", "chunk_id", "score"} <= set(r) for r in body["results"])
    chunk_id = body["results"][0]["chunk_id"]
    assert client.get(f"/api/v1/chunks/{chunk_id}").json()["id"] == chunk_id
    assert client.get("/api/v1/chunks/nope").status_code == 404


def test_research_validation_errors(client, sample_ids, container):
    short = client.post("/api/v1/research", json={"task": "too short", "document_ids": ["x"]})
    assert short.status_code == 422 and short.json()["error"]["code"] == "validation_error"
    unknown = client.post("/api/v1/research", json={"task": "A long enough task text", "document_ids": ["nope"]})
    assert unknown.status_code == 404
    failed = [d for d in container.db.list_documents() if d["status"] == "failed"]
    if failed:
        not_ready = client.post("/api/v1/research", json={"task": "A long enough task text",
                                                          "document_ids": [failed[0]["id"]]})
        assert not_ready.status_code == 409


def test_research_lifecycle_over_http(client, sample_ids):
    ids = [sample_ids["kestrel_annual_report_2025.pdf"], sample_ids["meridian_analyst_note_kestrel_2025.pdf"]]
    started = client.post("/api/v1/research", json={
        "task": "Compare the revenue and net debt reported by these two documents and flag contradictions.",
        "document_ids": ids})
    assert started.status_code == 202
    task_id = started.json()["id"]
    for _ in range(100):
        status = client.get(f"/api/v1/research/{task_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert status["status"] == "completed", status
    assert status["progress"] == 1.0
    report = client.get(f"/api/v1/research/{task_id}/report").json()
    assert {c["metric"] for c in report["contradictions"]} >= {"revenue", "net_debt"}
    md = client.get(f"/api/v1/research/{task_id}/report.md")
    assert md.status_code == 200 and md.text.startswith("# ")
    assert "attachment" in md.headers["content-disposition"]
    events = client.get(f"/api/v1/research/{task_id}/events").json()
    assert events and events[0]["seq"] == 1
    later = client.get(f"/api/v1/research/{task_id}/events", params={"after": len(events) - 1}).json()
    assert len(later) == 1
    listed = client.get("/api/v1/research").json()
    assert any(t["id"] == task_id and t["summary"] for t in listed)


def test_unknown_routes_use_the_error_shape(client):
    res = client.get("/api/v1/research/does-not-exist")
    assert res.status_code == 404 and res.json()["error"]["code"] == "not_found"
    assert client.get("/api/v1/nothing-here").json()["error"]["code"] == "not_found"
