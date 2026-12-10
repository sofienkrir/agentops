"""ChromaDB wrapper: persistent local vector index of document chunks.

Chroma stores, for each chunk: its id, its embedding, its text, and metadata
(document id, filename, page number, chunk index). Every search result therefore
carries its provenance, which is what makes citations possible.

AgentOps always passes embeddings explicitly, so Chroma never downloads its own
default embedding model, and telemetry is disabled.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

logger = logging.getLogger(__name__)


@dataclass
class VectorHit:
    chunk_id: str
    score: float          # cosine similarity in [-1, 1]
    text: str
    metadata: dict[str, Any]


class ChromaVectorStore:
    def __init__(self, persist_dir: Path, embedder_id: str) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        # One collection per embedder: vectors of different models never mix.
        self.collection_name = f"chunks-{embedder_id}"[:63].rstrip("-_.")
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        batch_size: int = 256,
    ) -> None:
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self._collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
            )

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def count(self, document_id: str | None = None) -> int:
        if document_id is None:
            return self._collection.count()
        return len(self._collection.get(where={"document_id": document_id}, include=[])["ids"])

    def query(
        self,
        embedding: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[VectorHit]:
        total = self._collection.count()
        if total == 0 or top_k <= 0:
            return []
        where = None
        if document_ids:
            where = (
                {"document_id": document_ids[0]}
                if len(document_ids) == 1
                else {"document_id": {"$in": document_ids}}
            )
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0],
            result["distances"][0], strict=False,
        ):
            hits.append(VectorHit(chunk_id, 1.0 - float(distance), text or "", dict(meta or {})))
        return hits
