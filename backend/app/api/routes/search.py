"""Retrieval testing endpoints."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends

from app.api.deps import get_container
from app.core.errors import NotFoundError
from app.schemas.api import SearchRequest, SearchResponse
from app.services.container import Container

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse,
             summary="Search indexed documents and inspect scores")
def search(body: SearchRequest, c: Container = Depends(get_container)) -> dict:
    started = time.perf_counter()
    passages = c.retriever.search(body.query, body.top_k, body.document_ids, body.mode,
                                  body.min_score)
    return {
        "query": body.query, "mode": body.mode, "embedding": c.embedder.id,
        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        "results": [p.to_dict() for p in passages],
    }


@router.get("/chunks/{chunk_id}", summary="One indexed chunk with its provenance")
def chunk(chunk_id: str, c: Container = Depends(get_container)) -> dict:
    row = c.db.get_chunk(chunk_id)
    if not row:
        raise NotFoundError(f"Chunk '{chunk_id}' was not found.")
    doc = c.db.get_document(row["document_id"]) or {}
    return {**row, "filename": doc.get("filename"), "page_count": doc.get("page_count")}
