"""Lightweight vector indexing & similarity search for RAG over clinical protocols."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class IndexedChunk:
    chunk_id: str
    text: str
    metadata: dict


class LocalEmbeddingIndex:
    """Deterministic TF-IDF cosine-similarity index for clinical protocol retrieval.

    Designed with a clean interface so dense SentenceTransformer/FAISS embeddings
    can be swapped in without altering TOOL_04 contracts.
    """

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._chunks: list[IndexedChunk] = []
        self._matrix = None

    def build(self, chunks: Sequence[IndexedChunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            self._matrix = None
            return
        corpus = [c.text for c in self._chunks]
        self._matrix = self._vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 3) -> list[tuple[IndexedChunk, float]]:
        if not self._chunks or self._matrix is None or not query.strip():
            return []
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        results: list[tuple[IndexedChunk, float]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score > 0.0:
                results.append((self._chunks[int(idx)], round(score, 4)))
        return results
