"""Health, system/provider information and dashboard statistics."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends

from app import __version__
from app.api.deps import get_container
from app.schemas.api import HealthResponse
from app.services.container import Container
from app.workflows.state import WORKFLOW_STEPS

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
def health(c: Container = Depends(get_container)) -> dict:
    info = c.provider.info()
    return {"status": "ok", "app": c.settings.app_name, "version": __version__,
            "demo_mode": info.is_demo, "provider": info.name, "embedding": c.embedder.id,
            "time": time.time()}


@router.get("/system", summary="Provider, embeddings, vector store, limits, workflow and tools")
def system_info(c: Container = Depends(get_container)) -> dict:
    s = c.settings
    warnings = [w for w in [c.embedding_warning] if w]
    info = c.provider.info()
    if info.status == "demo_fallback":
        warnings.append(info.message)
    return {
        "app": {"name": s.app_name, "version": __version__, "environment": s.app_env},
        "provider": info.to_dict(),
        "embedding": {"id": c.embedder.id, "provider": s.embedding_provider,
                      "is_semantic": c.embedder.is_semantic, "description": c.embedder.description,
                      "dimensions": c.embedder.dimensions},
        "vector_store": {"engine": "ChromaDB (persistent, local)",
                         "collection": c.store.collection_name, "vectors": c.store.count()},
        "retrieval": {"mode": s.retrieval_mode, "top_k": s.retrieval_top_k,
                      "chunk_size_chars": s.chunk_size_chars,
                      "chunk_overlap_chars": s.chunk_overlap_chars},
        "limits": {"max_upload_mb": s.max_upload_mb, "max_files_per_upload": s.max_files_per_upload,
                   "max_pages_per_document": s.max_pages_per_document},
        "workflow": {"steps": WORKFLOW_STEPS, "max_retrieval_rounds": s.max_retrieval_rounds,
                     "max_sub_questions": s.max_sub_questions},
        "tools": [{"name": t["name"], "description": t["description"]} for t in c.registry.describe()],
        "warnings": warnings,
    }


@router.get("/stats", summary="Workspace statistics computed from stored data")
def stats(c: Container = Depends(get_container)) -> dict:
    data = c.db.stats()
    recent = [
        {"id": t["id"], "task": t["task"], "status": t["status"], "created_at": t["created_at"],
         "duration_ms": t["duration_ms"], "is_demo": t["is_demo"],
         "document_count": len(t["document_ids"])}
        for t in c.db.list_tasks(limit=5)
    ]
    return {**data, "recent_tasks": recent}
