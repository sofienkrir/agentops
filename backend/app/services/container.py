"""Builds and holds every service once, at application start-up.

The API routes receive this container through a FastAPI dependency. Tests build
their own container with a temporary storage folder.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.core.config import Settings
from app.db.database import Database
from app.providers.base import LLMProvider
from app.providers.factory import build_provider
from app.rag.embeddings import Embedder, HashingEmbedder, build_embedder
from app.rag.retriever import Retriever
from app.rag.vector_store import ChromaVectorStore
from app.services.documents import DocumentService
from app.services.research import ResearchService
from app.tools.builtin import build_default_registry
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    db: Database
    embedder: Embedder
    embedding_warning: str | None
    store: ChromaVectorStore
    retriever: Retriever
    documents: DocumentService
    provider: LLMProvider
    registry: ToolRegistry
    research: ResearchService

    def shutdown(self) -> None:
        self.documents.shutdown()
        self.research.shutdown()


def build_container(settings: Settings) -> Container:
    settings.ensure_directories()
    db = Database(settings.database_path)
    interrupted = db.mark_interrupted_tasks()
    if interrupted:
        logger.warning("Marked %d unfinished research task(s) as interrupted", interrupted)

    warning = None
    try:
        embedder = build_embedder(settings.embedding_provider, settings.embedding_model,
                                  settings.hashing_dimensions)
    except Exception as exc:  # e.g. optional package missing or model download blocked
        warning = (f"Could not load '{settings.embedding_provider}' embeddings ({exc}); using local "
                   "hashing embeddings instead.")
        logger.warning(warning)
        embedder = HashingEmbedder(settings.hashing_dimensions)

    store = ChromaVectorStore(settings.chroma_dir, embedder.id)
    retriever = Retriever(db, store, embedder)
    documents = DocumentService(settings, db, store, embedder, retriever)
    reindexing = documents.reindex_if_needed()
    if reindexing:
        logger.info("Re-indexing %d document(s) for embedder %s", reindexing, embedder.id)
    provider = build_provider(settings)
    registry = build_default_registry()
    research = ResearchService(settings, db, retriever, registry, provider, embedder)
    return Container(settings, db, embedder, warning, store, retriever, documents, provider,
                     registry, research)
