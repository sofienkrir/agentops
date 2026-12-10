"""SQLite persistence for documents, research tasks, workflow events and reports.

SQLite ships with Python, needs no server, and is plenty for a single-user local
workspace. Each call opens a short-lived connection; a process-wide lock keeps
writes from background threads (document processing, research runs) ordered.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    status TEXT NOT NULL,              -- queued | processing | ready | failed
    error TEXT,
    page_count INTEGER,
    chunk_count INTEGER,
    word_count INTEGER,
    title TEXT,
    author TEXT,
    entity TEXT,                       -- main organisation named in the document
    injection_flags INTEGER DEFAULT 0, -- chunks flagged as possible prompt injection
    is_sample INTEGER DEFAULT 0,
    embedding_id TEXT,
    created_at REAL NOT NULL,
    processed_at REAL
);
CREATE TABLE IF NOT EXISTS pages (
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    PRIMARY KEY (document_id, page_number)
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    injection_flag INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
CREATE TABLE IF NOT EXISTS research_tasks (
    id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    document_ids TEXT NOT NULL,        -- JSON list
    status TEXT NOT NULL,              -- queued | running | completed | failed
    current_step TEXT,
    provider TEXT NOT NULL,
    is_demo INTEGER NOT NULL,
    error TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    duration_ms REAL
);
CREATE TABLE IF NOT EXISTS events (
    task_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    ts REAL NOT NULL,
    node TEXT,
    type TEXT NOT NULL,
    message TEXT NOT NULL,
    data TEXT,                         -- JSON
    duration_ms REAL,
    PRIMARY KEY (task_id, seq)
);
CREATE TABLE IF NOT EXISTS reports (
    task_id TEXT PRIMARY KEY,
    report TEXT NOT NULL,              -- JSON
    created_at REAL NOT NULL
);
"""


class Database:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    # ---- documents ---------------------------------------------------------------
    def insert_document(self, row: dict[str, Any]) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self.connect() as conn:
            conn.execute(f"INSERT INTO documents ({cols}) VALUES ({marks})", tuple(row.values()))

    def update_document(self, document_id: str, **fields: Any) -> None:
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.connect() as conn:
            conn.execute(
                f"UPDATE documents SET {sets} WHERE id = ?", (*fields.values(), document_id)
            )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return dict(row) if row else None

    def find_document_by_hash(self, sha256: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? ORDER BY created_at LIMIT 1", (sha256,)
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, document_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    def replace_pages_and_chunks(
        self, document_id: str, pages: list[dict[str, Any]], chunks: list[dict[str, Any]]
    ) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
            conn.executemany(
                "INSERT INTO pages (document_id, page_number, text, char_count) VALUES (?,?,?,?)",
                [(document_id, p["page_number"], p["text"], len(p["text"])) for p in pages],
            )
            conn.executemany(
                "INSERT INTO chunks (id, document_id, page_number, chunk_index, text, char_start,"
                " char_end, injection_flag) VALUES (?,?,?,?,?,?,?,?)",
                [
                    (c["id"], document_id, c["page_number"], c["chunk_index"], c["text"],
                     c["char_start"], c["char_end"], int(c.get("injection_flag", False)))
                    for c in chunks
                ],
            )

    def get_page(self, document_id: str, page_number: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM pages WHERE document_id = ? AND page_number = ?",
                (document_id, page_number),
            ).fetchone()
        return dict(row) if row else None

    def list_chunks(
        self, document_ids: list[str] | None = None, page_number: int | None = None
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM chunks"
        params: list[Any] = []
        clauses = []
        if document_ids is not None:
            if not document_ids:
                return []
            clauses.append(f"document_id IN ({','.join('?' for _ in document_ids)})")
            params.extend(document_ids)
        if page_number is not None:
            clauses.append("page_number = ?")
            params.append(page_number)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY document_id, page_number, chunk_index"
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        return dict(row) if row else None

    # ---- research tasks ------------------------------------------------------------
    def insert_task(self, row: dict[str, Any]) -> None:
        row = {**row, "document_ids": json.dumps(row["document_ids"])}
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self.connect() as conn:
            conn.execute(f"INSERT INTO research_tasks ({cols}) VALUES ({marks})", tuple(row.values()))

    def update_task(self, task_id: str, **fields: Any) -> None:
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.connect() as conn:
            conn.execute(
                f"UPDATE research_tasks SET {sets} WHERE id = ?", (*fields.values(), task_id)
            )

    @staticmethod
    def _task(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["document_ids"] = json.loads(data["document_ids"])
        data["is_demo"] = bool(data["is_demo"])
        return data

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM research_tasks WHERE id = ?", (task_id,)).fetchone()
        return self._task(row) if row else None

    def list_tasks(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM research_tasks ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._task(r) for r in rows]

    def mark_interrupted_tasks(self) -> int:
        """Tasks left running by a previous server process can never finish."""
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE research_tasks SET status = 'failed', error = ? , finished_at = ?"
                " WHERE status IN ('queued', 'running')",
                ("Interrupted: the server stopped before the task finished.", time.time()),
            )
            return cur.rowcount

    # ---- events ----------------------------------------------------------------------
    def add_event(self, task_id: str, event: dict[str, Any]) -> int:
        with self.connect() as conn:
            seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE task_id = ?", (task_id,)
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO events (task_id, seq, ts, node, type, message, data, duration_ms)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (task_id, seq, event["ts"], event.get("node"), event["type"], event["message"],
                 json.dumps(event.get("data") or {}, default=str), event.get("duration_ms")),
            )
        return int(seq)

    def list_events(self, task_id: str, after_seq: int = 0) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE task_id = ? AND seq > ? ORDER BY seq",
                (task_id, after_seq),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["data"] = json.loads(d["data"]) if d["data"] else {}
            out.append(d)
        return out

    # ---- reports -------------------------------------------------------------------
    def save_report(self, task_id: str, report: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO reports (task_id, report, created_at) VALUES (?,?,?)",
                (task_id, json.dumps(report, default=str), time.time()),
            )

    def get_report(self, task_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT report FROM reports WHERE task_id = ?", (task_id,)).fetchone()
        return json.loads(row["report"]) if row else None

    # ---- stats -----------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            docs = {r["status"]: r["n"] for r in conn.execute(
                "SELECT status, COUNT(*) AS n FROM documents GROUP BY status")}
            tasks = {r["status"]: r["n"] for r in conn.execute(
                "SELECT status, COUNT(*) AS n FROM research_tasks GROUP BY status")}
            totals = conn.execute(
                "SELECT COALESCE(SUM(page_count),0) AS pages, COALESCE(SUM(chunk_count),0) AS chunks"
                " FROM documents WHERE status = 'ready'").fetchone()
            durations = conn.execute(
                "SELECT AVG(duration_ms) AS avg_ms, MAX(duration_ms) AS max_ms FROM research_tasks"
                " WHERE status = 'completed'").fetchone()
            tools = conn.execute(
                "SELECT COUNT(*) AS calls, SUM(CASE WHEN json_extract(data,'$.ok') = 0 THEN 1"
                " ELSE 0 END) AS failures FROM events WHERE type = 'tool_call'").fetchone()
        return {
            "documents": docs,
            "tasks": tasks,
            "pages_indexed": totals["pages"],
            "chunks_indexed": totals["chunks"],
            "avg_task_duration_ms": durations["avg_ms"],
            "max_task_duration_ms": durations["max_ms"],
            "tool_calls": tools["calls"] or 0,
            "tool_failures": tools["failures"] or 0,
        }
