"""Context construction: turn retrieved passages into numbered evidence.

Each passage gets an evidence id (E1, E2, ...). The LLM (or the demo engine)
may only cite these ids, and the verifier rejects any id that is not in this set.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.security import UNTRUSTED_CONTENT_RULES, fence_untrusted
from app.rag.retriever import Passage


@dataclass
class Evidence:
    id: str
    passage: Passage
    question_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "question_ids": self.question_ids,
            "chunk_id": self.passage.chunk_id,
            "document_id": self.passage.document_id,
            "filename": self.passage.filename,
            "page_number": self.passage.page_number,
            "chunk_index": self.passage.chunk_index,
            "text": self.passage.text,
            "score": self.passage.score,
            "injection_flag": self.passage.injection_flag,
        }


class EvidencePool:
    """De-duplicated evidence across all research questions."""

    def __init__(self) -> None:
        self._by_chunk: dict[str, Evidence] = {}
        self._order: list[str] = []

    def add(self, passage: Passage, question_id: str) -> Evidence:
        existing = self._by_chunk.get(passage.chunk_id)
        if existing:
            if question_id not in existing.question_ids:
                existing.question_ids.append(question_id)
            return existing
        evidence = Evidence(id=f"E{len(self._order) + 1}", passage=passage,
                            question_ids=[question_id])
        self._by_chunk[passage.chunk_id] = evidence
        self._order.append(passage.chunk_id)
        return evidence

    def get(self, evidence_id: str) -> Evidence | None:
        for ev in self._by_chunk.values():
            if ev.id == evidence_id:
                return ev
        return None

    def all(self) -> list[Evidence]:
        return [self._by_chunk[c] for c in self._order]

    def for_question(self, question_id: str) -> list[Evidence]:
        return [e for e in self.all() if question_id in e.question_ids]

    def __len__(self) -> int:
        return len(self._order)


def build_prompt_context(evidence: list[Evidence], max_chars: int = 14000) -> str:
    blocks = [UNTRUSTED_CONTENT_RULES]
    used = len(blocks[0])
    for ev in evidence:
        block = fence_untrusted(ev.id, ev.passage.source_label, ev.passage.text)
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)
