"""Document workspace: upload, validate, process, index, inspect, delete.

Processing pipeline (runs in a background thread, status visible via the API):

    queued -> processing -> extract pages (PyMuPDF) -> clean text -> chunk per page
           -> screen chunks for prompt injection -> embed -> upsert into Chroma
           -> save pages and chunks to SQLite -> ready   (or failed + error message)
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

from app.core.config import Settings
from app.core.errors import (
    NotFoundError,
    PayloadTooLarge,
    UnsupportedFile,
    ValidationFailed,
)
from app.core.security import looks_like_pdf, safe_display_name, scan_for_injection
from app.db.database import Database
from app.document_processing.chunking import chunk_document
from app.document_processing.cleaning import clean_pages
from app.document_processing.extractor import ExtractionError, extract_pdf
from app.rag.embeddings import Embedder
from app.rag.retriever import Retriever
from app.rag.vector_store import ChromaVectorStore
from app.tools.figures import choose_entity

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        store: ChromaVectorStore,
        embedder: Embedder,
        retriever: Retriever,
    ) -> None:
        self.settings = settings
        self.db = db
        self.store = store
        self.embedder = embedder
        self.retriever = retriever
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="doc-proc")
        self._futures: dict[str, Future] = {}

    # ---- upload ---------------------------------------------------------------------
    def save_upload(self, stream: BinaryIO, filename: str | None, *, is_sample: bool = False) -> dict:
        """Validate and store one uploaded file; returns the document row (status queued).

        The file is streamed into a private temporary file with a size cap, checked
        for the PDF signature, then moved to `storage/uploads/<document_id>.pdf`.
        The user's filename is kept only as display text.
        """
        display_name = safe_display_name(filename)
        if filename and not filename.lower().endswith(".pdf"):
            raise UnsupportedFile(f"'{display_name}' is not a .pdf file.")

        self.settings.tmp_dir.mkdir(parents=True, exist_ok=True)
        hasher = hashlib.sha256()
        size = 0
        limit = self.settings.max_upload_bytes
        tmp = tempfile.NamedTemporaryFile(dir=self.settings.tmp_dir, suffix=".upload", delete=False)
        tmp_path = Path(tmp.name)
        try:
            with tmp:
                head = b""
                while True:
                    block = stream.read(1024 * 1024)
                    if not block:
                        break
                    if not head:
                        head = block[:1024]
                    size += len(block)
                    if size > limit:
                        raise PayloadTooLarge(
                            f"'{display_name}' is larger than {self.settings.max_upload_mb} MB."
                        )
                    hasher.update(block)
                    tmp.write(block)
            if size == 0:
                raise ValidationFailed(f"'{display_name}' is empty.")
            if not looks_like_pdf(head):
                raise UnsupportedFile(f"'{display_name}' does not look like a PDF file.")

            sha256 = hasher.hexdigest()
            duplicate = self.db.find_document_by_hash(sha256)
            if duplicate:
                tmp_path.unlink(missing_ok=True)
                return {**duplicate, "duplicate": True}

            document_id = uuid.uuid4().hex[:12]
            stored = self.settings.uploads_dir / f"{document_id}.pdf"
            stored.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp_path), stored)
        finally:
            tmp_path.unlink(missing_ok=True)

        row = {
            "id": document_id,
            "filename": display_name,
            "stored_path": str(stored.relative_to(self.settings.storage_dir)),
            "size_bytes": size,
            "sha256": sha256,
            "status": "queued",
            "is_sample": int(is_sample),
            "created_at": time.time(),
        }
        self.db.insert_document(row)
        self._futures[document_id] = self._pool.submit(self.process, document_id)
        return {**self.db.get_document(document_id), "duplicate": False}

    def load_samples(self) -> list[dict]:
        folder = self.settings.sample_documents_dir
        files = sorted(folder.glob("*.pdf"))
        if not files:
            raise NotFoundError(f"No sample PDFs found in {folder}.")
        results = []
        for path in files:
            with path.open("rb") as handle:
                results.append(self.save_upload(handle, path.name, is_sample=True))
        return results

    # ---- processing -----------------------------------------------------------------
    def process(self, document_id: str) -> None:
        doc = self.db.get_document(document_id)
        if not doc:
            return
        self.db.update_document(document_id, status="processing", error=None)
        started = time.perf_counter()
        try:
            extracted = extract_pdf(
                self.settings.storage_dir / doc["stored_path"],
                max_pages=self.settings.max_pages_per_document,
            )
            cleaned = clean_pages([p.text for p in extracted.pages])
            pages = [
                {"page_number": p.page_number, "text": text}
                for p, text in zip(extracted.pages, cleaned, strict=True)
            ]
            chunks = chunk_document(
                document_id,
                [(p["page_number"], p["text"]) for p in pages],
                chunk_size=self.settings.chunk_size_chars,
                overlap=self.settings.chunk_overlap_chars,
            )
            if not chunks:
                raise ExtractionError("The text extracted from this PDF is empty after cleaning.")

            chunk_rows = []
            flagged = 0
            for chunk in chunks:
                scan = scan_for_injection(chunk.text)
                flagged += int(scan.flagged)
                chunk_rows.append({**chunk.__dict__, "injection_flag": scan.flagged})

            vectors = self.embedder.embed_documents([c.text for c in chunks])
            self.store.delete_document(document_id)
            self.store.upsert(
                ids=[c.id for c in chunks],
                embeddings=vectors,
                texts=[c.text for c in chunks],
                metadatas=[
                    {
                        "document_id": document_id,
                        "filename": doc["filename"],
                        "page_number": c.page_number,
                        "chunk_index": c.chunk_index,
                        "injection_flag": bool(r["injection_flag"]),
                    }
                    for c, r in zip(chunks, chunk_rows, strict=True)
                ],
            )
            self.db.replace_pages_and_chunks(document_id, pages, chunk_rows)
            words = sum(len(p["text"].split()) for p in pages)
            error = "; ".join(extracted.warnings) or None
            self.db.update_document(
                document_id,
                status="ready",
                error=error,
                page_count=extracted.page_count,
                chunk_count=len(chunks),
                word_count=words,
                title=extracted.title,
                author=extracted.author,
                entity=choose_entity(" ".join(p["text"] for p in pages), extracted.title, doc["filename"]),
                injection_flags=flagged,
                embedding_id=self.embedder.id,
                processed_at=time.time(),
            )
            self.retriever.invalidate()
            logger.info(
                "Indexed document %s: %d pages, %d chunks in %.0f ms",
                document_id, extracted.page_count, len(chunks),
                (time.perf_counter() - started) * 1000,
            )
        except ExtractionError as exc:
            self.db.update_document(document_id, status="failed", error=str(exc))
            logger.warning("Document %s failed extraction: %s", document_id, exc)
        except Exception as exc:  # unexpected: record it, keep the server alive
            logger.exception("Document %s failed processing", document_id)
            self.db.update_document(
                document_id, status="failed",
                error=f"Processing error ({exc.__class__.__name__}). See server log.",
            )

    def wait(self, document_id: str, timeout: float = 120) -> None:
        future = self._futures.get(document_id)
        if future:
            future.result(timeout=timeout)

    def reindex_if_needed(self) -> int:
        """Re-embed ready documents indexed with another embedder (after a config change)."""
        count = 0
        for doc in self.db.list_documents():
            if doc["status"] == "ready" and doc.get("embedding_id") != self.embedder.id:
                self._futures[doc["id"]] = self._pool.submit(self.process, doc["id"])
                count += 1
        return count

    # ---- read / delete --------------------------------------------------------------
    def get(self, document_id: str) -> dict:
        doc = self.db.get_document(document_id)
        if not doc:
            raise NotFoundError(f"Document '{document_id}' was not found.")
        return doc

    def file_path(self, document_id: str) -> Path:
        doc = self.get(document_id)
        path = (self.settings.storage_dir / doc["stored_path"]).resolve()
        if not path.is_file() or self.settings.storage_dir.resolve() not in path.parents:
            raise NotFoundError("The stored PDF file is missing.")
        return path

    def delete(self, document_id: str) -> None:
        doc = self.get(document_id)
        self.store.delete_document(document_id)
        self.db.delete_document(document_id)
        (self.settings.storage_dir / doc["stored_path"]).unlink(missing_ok=True)
        self.retriever.invalidate()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
