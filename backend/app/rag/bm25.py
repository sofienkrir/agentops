"""Okapi BM25 keyword ranking, implemented in plain Python (about 50 lines).

Used as (1) a retrieval baseline in the evaluation, and (2) the keyword half of
hybrid retrieval. The index is rebuilt from the SQLite chunk table when the set
of documents changes; for a local workspace of a few thousand chunks this takes
milliseconds.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from app.rag.text import stem, tokenize


@dataclass
class BM25Document:
    id: str
    terms: Counter[str]
    length: int


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: dict[str, BM25Document] = {}
        self.doc_freq: Counter[str] = Counter()
        self._avg_len = 0.0

    @staticmethod
    def analyze(text: str) -> list[str]:
        return [stem(t) for t in tokenize(text)]

    def build(self, items: list[tuple[str, str]]) -> None:
        self.docs.clear()
        self.doc_freq.clear()
        for doc_id, text in items:
            terms = Counter(self.analyze(text))
            self.docs[doc_id] = BM25Document(doc_id, terms, sum(terms.values()))
            self.doc_freq.update(terms.keys())
        self._avg_len = (
            sum(d.length for d in self.docs.values()) / len(self.docs) if self.docs else 0.0
        )

    def idf(self, term: str) -> float:
        n = len(self.docs)
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(
        self, query: str, top_k: int = 10, allowed_ids: set[str] | None = None
    ) -> list[tuple[str, float]]:
        terms = self.analyze(query)
        if not terms or not self.docs:
            return []
        scores: list[tuple[str, float]] = []
        for doc in self.docs.values():
            if allowed_ids is not None and doc.id not in allowed_ids:
                continue
            score = 0.0
            for term in terms:
                tf = doc.terms.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * doc.length / (self._avg_len or 1))
                score += self.idf(term) * tf * (self.k1 + 1) / denom
            if score > 0:
                scores.append((doc.id, score))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]
