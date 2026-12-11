"""Retrieval: vector search, BM25 keyword search, or both fused (hybrid).

Hybrid retrieval uses Reciprocal Rank Fusion (RRF): each passage scores
1 / (60 + rank) in each list it appears in, and the scores are added. RRF needs no
score calibration between the two methods, which is why it is the usual default.

Equal scores are common on a small corpus, so the order they are broken in decides the
ranking. `_ranking_key` breaks them on where a chunk sits in the corpus, which is the same
on the same documents from one run to the next.

Every returned `Passage` carries full provenance: document id, filename, page
number, chunk id and chunk index. Nothing downstream can cite a passage that
did not come out of this function.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass
from typing import Literal

from app.db.database import Database
from app.rag.bm25 import BM25Index
from app.rag.embeddings import Embedder
from app.rag.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

RetrievalMode = Literal["hybrid", "vector", "bm25"]
RRF_K = 60


def _ranking_key(score: float, filename: str, page_number: int, chunk_index: int) -> tuple:
    """Rank by score, and break a tie on where the chunk sits in the corpus.

    Not on its chunk id: that id starts with the document's id, a fresh uuid at every upload,
    so breaking a tie on it ranks the same documents differently from one run to the next.
    """
    return (-score, filename, page_number, chunk_index)


@dataclass
class Passage:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None
    rank: int = 0
    injection_flag: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def source_label(self) -> str:
        return f"{self.filename}, p. {self.page_number}"


class Retriever:
    def __init__(self, db: Database, store: ChromaVectorStore, embedder: Embedder) -> None:
        self.db = db
        self.store = store
        self.embedder = embedder
        self._bm25 = BM25Index()
        self._bm25_key: tuple | None = None
        self._lock = threading.Lock()

    # ---- helpers --------------------------------------------------------------------
    def _ready_documents(self, document_ids: list[str] | None) -> dict[str, dict]:
        docs = {d["id"]: d for d in self.db.list_documents() if d["status"] == "ready"}
        if document_ids is not None:
            docs = {k: v for k, v in docs.items() if k in set(document_ids)}
        return docs

    def _ensure_bm25(self) -> None:
        docs = {d["id"]: d for d in self.db.list_documents() if d["status"] == "ready"}
        key = tuple(sorted((k, v.get("processed_at") or 0) for k, v in docs.items()))
        with self._lock:
            if key == self._bm25_key:
                return
            chunks = self.db.list_chunks(list(docs)) if docs else []
            self._bm25.build([(c["id"], c["text"]) for c in chunks])
            self._bm25_key = key

    def invalidate(self) -> None:
        with self._lock:
            self._bm25_key = None

    # ---- search ---------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 6,
        document_ids: list[str] | None = None,
        mode: RetrievalMode = "hybrid",
        min_score: float = 0.0,
    ) -> list[Passage]:
        query = query.strip()
        docs = self._ready_documents(document_ids)
        if not query or not docs or top_k <= 0:
            return []
        allowed = list(docs)
        pool = max(top_k * 4, 20)

        vector_scores: dict[str, float] = {}
        vector_rank: dict[str, int] = {}
        if mode in ("vector", "hybrid"):
            hits = self.store.query(self.embedder.embed_query(query), pool, allowed)
            for rank, hit in enumerate(hits, start=1):
                vector_scores[hit.chunk_id] = hit.score
                vector_rank[hit.chunk_id] = rank

        bm25_scores: dict[str, float] = {}
        bm25_rank: dict[str, int] = {}
        if mode in ("bm25", "hybrid"):
            self._ensure_bm25()
            allowed_chunks = {c["id"] for c in self.db.list_chunks(allowed)}
            for rank, (chunk_id, score) in enumerate(
                self._bm25.search(query, pool, allowed_chunks), start=1
            ):
                bm25_scores[chunk_id] = score
                bm25_rank[chunk_id] = rank

        if mode == "vector":
            fused = {cid: s for cid, s in vector_scores.items() if s >= min_score}
        elif mode == "bm25":
            top = max(bm25_scores.values(), default=1.0) or 1.0
            fused = {cid: s / top for cid, s in bm25_scores.items()}
        else:
            ids = set(vector_rank) | set(bm25_rank)
            max_rrf = 2.0 / (RRF_K + 1)
            fused = {}
            for cid in ids:
                rrf = 0.0
                if cid in vector_rank:
                    rrf += 1.0 / (RRF_K + vector_rank[cid])
                if cid in bm25_rank:
                    rrf += 1.0 / (RRF_K + bm25_rank[cid])
                fused[cid] = rrf / max_rrf  # 1.0 = ranked first by both methods
            if min_score > 0:
                fused = {
                    cid: s for cid, s in fused.items()
                    if vector_scores.get(cid, 1.0) >= min_score or cid in bm25_rank
                }

        candidates = []
        for chunk_id, score in fused.items():
            chunk = self.db.get_chunk(chunk_id)
            if not chunk:  # index and database out of sync: skip, never invent
                logger.warning("Chunk %s found in an index but not in the database", chunk_id)
                continue
            doc = docs.get(chunk["document_id"])
            if not doc:
                continue
            candidates.append((_ranking_key(score, doc["filename"], chunk["page_number"],
                                            chunk["chunk_index"]), chunk_id, score, chunk, doc))
        candidates.sort(key=lambda c: c[0])
        passages = []
        for rank, (_key, chunk_id, score, chunk, doc) in enumerate(candidates[:top_k], start=1):
            passages.append(Passage(
                chunk_id=chunk_id,
                document_id=chunk["document_id"],
                filename=doc["filename"],
                page_number=chunk["page_number"],
                chunk_index=chunk["chunk_index"],
                text=chunk["text"],
                score=round(float(score), 4),
                vector_score=round(vector_scores[chunk_id], 4) if chunk_id in vector_scores else None,
                bm25_score=round(bm25_scores[chunk_id], 4) if chunk_id in bm25_scores else None,
                rank=rank,
                injection_flag=bool(chunk.get("injection_flag")),
            ))
        return passages
