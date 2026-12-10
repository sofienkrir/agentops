"""Embedding providers.

Two interchangeable implementations of the same `Embedder` interface:

* `HashingEmbedder` (default) — signed feature hashing of word unigrams, word
  bigrams and character 4-grams, log-scaled and L2-normalized. Deterministic,
  instant, no download, works offline. It captures LEXICAL similarity (shared
  words and word fragments), not meaning: "revenue" and "turnover" are not close.
* `SentenceTransformerEmbedder` — real semantic embeddings
  (default model `sentence-transformers/all-MiniLM-L6-v2`). Requires
  `pip install -r requirements-semantic.txt` and downloads the model once.

Each embedder has an `id`. The vector collection name includes that id, so
switching embedders never mixes incompatible vectors; documents are simply
re-indexed with the new embedder.
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

from app.rag.text import fold, stem, tokenize


class Embedder(ABC):
    id: str
    dimensions: int
    is_semantic: bool
    description: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashingEmbedder(Embedder):
    is_semantic = False

    def __init__(self, dimensions: int = 1024) -> None:
        self.dimensions = dimensions
        self.id = f"hashing-v1-{dimensions}"
        self.description = (
            "Local feature-hashing embeddings (word + character n-grams). Lexical similarity "
            "only; no model download."
        )

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dimensions, (1.0 if (value >> 63) & 1 else -1.0)

    def _features(self, text: str) -> dict[str, float]:
        words = [stem(t) for t in tokenize(text)]
        feats: dict[str, float] = {}
        for w in words:
            feats[f"w:{w}"] = feats.get(f"w:{w}", 0.0) + 1.0
        for a, b in zip(words, words[1:], strict=False):
            key = f"b:{a}_{b}"
            feats[key] = feats.get(key, 0.0) + 0.7
        compact = re.sub(r"\s+", " ", fold(text))
        for word in compact.split():
            padded = f" {word} "
            for i in range(max(1, len(padded) - 3)):
                key = f"c:{padded[i:i + 4]}"
                feats[key] = feats.get(key, 0.0) + 0.25
        return feats

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dimensions
            for feature, count in self._features(text).items():
                index, sign = self._bucket(feature)
                vec[index] += sign * (1.0 + math.log(count)) if count >= 1 else sign * count
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class SentenceTransformerEmbedder(Embedder):
    is_semantic = True

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise RuntimeError(
                "EMBEDDING_PROVIDER=sentence_transformers needs the optional packages: "
                "pip install -r requirements-semantic.txt"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dimensions = int(self._model.get_sentence_embedding_dimension())
        safe = re.sub(r"[^a-zA-Z0-9]+", "-", model_name).strip("-").lower()
        self.id = f"st-{safe}"[:60]
        self.description = f"Sentence Transformers semantic embeddings ({model_name})."

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vectors]


def build_embedder(provider: str, model_name: str, hashing_dimensions: int) -> Embedder:
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name)
    return HashingEmbedder(hashing_dimensions)
