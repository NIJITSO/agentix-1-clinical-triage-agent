"""Hybrid BM25 + Biomedical Concept Embedding retriever for clinical protocols."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.clinical_terminology_service import CLINICAL_CONCEPTS, extract_normalized_entities


@dataclass
class IndexedChunk:
    chunk_id: str
    text: str
    metadata: dict


# Additional biomedical domain clusters for semantic alignment beyond exact surface tokens
BIOMEDICAL_SYNONYM_GROUPS: dict[str, tuple[str, ...]] = {
    "cardiac_ischemia": (
        "chest pain", "angina", "coronary", "acs", "cardiac", "myocardial", "chest discomfort",
        "chest tightness", "douleur thoracique", "troponin", "ecg",
    ),
    "respiratory_hypoxemia": (
        "hypoxemia", "hypoxia", "spo2", "oxygen saturation", "difficulty breathing", "dyspnea",
        "shortness of breath", "respiratory distress", "respiratory rate", "tachypnea", "cyanosis",
        "mal a respirer", "essoufflement", "dyspnee",
    ),
    "hemodynamic_sepsis": (
        "sepsis", "infection", "fever", "temperature", "hypotension", "blood pressure", "shock",
        "tachycardia", "heart rate", "inflammatory", "fievre",
    ),
    "neurological_stroke": (
        "stroke", "neurological", "facial droop", "slurred speech", "weakness", "confusion",
        "headache", "altered mental status", "last known well", "avc",
    ),
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9àâçéèêëîïôûùüÿñæœ]+", text.lower())


class BM25Index:
    """Okapi BM25 lexical retriever tuned for clinical protocol passages."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = []
        self._doc_freqs: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._avg_dl: float = 0.0

    def build(self, texts: Sequence[str]) -> None:
        self._doc_tokens = [_tokenize(t) for t in texts]
        self._doc_freqs = [Counter(tokens) for tokens in self._doc_tokens]
        n_docs = len(self._doc_tokens)
        if n_docs == 0:
            self._idf = {}
            self._avg_dl = 0.0
            return

        self._avg_dl = sum(len(t) for t in self._doc_tokens) / n_docs
        df: Counter[str] = Counter()
        for freq in self._doc_freqs:
            for term in freq:
                df[term] += 1

        self._idf = {
            term: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        n_docs = len(self._doc_tokens)
        if n_docs == 0 or not query.strip():
            return np.zeros(n_docs, dtype=float)

        q_tokens = _tokenize(query)
        scores = np.zeros(n_docs, dtype=float)
        avg_dl = self._avg_dl or 1.0

        for idx, doc_tf in enumerate(self._doc_freqs):
            dl = len(self._doc_tokens[idx])
            s = 0.0
            for term in q_tokens:
                if term not in doc_tf:
                    continue
                idf = self._idf.get(term, 0.0)
                tf = doc_tf[term]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                s += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores[idx] = s
        return scores


class BiomedicalEmbeddingIndex:
    """Dense biomedical embedding index combining SNOMED/ICD/domain concept vectors + LSA semantic projection."""

    def __init__(self) -> None:
        self._concept_keys = [f"{c.system}:{c.code}" for c in CLINICAL_CONCEPTS] + list(
            BIOMEDICAL_SYNONYM_GROUPS.keys()
        )
        self._concept_index = {k: i for i, k in enumerate(self._concept_keys)}
        self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        self._svd: TruncatedSVD | None = None
        self._dense_matrix: np.ndarray | None = None
        # Pretrained biomedical sentence embeddings (optional, via the model registry)
        self._neural_matrix: np.ndarray | None = None

    def _encode_concepts(self, text: str) -> np.ndarray:
        vec = np.zeros(len(self._concept_keys), dtype=float)
        entities, _ = extract_normalized_entities(text)
        for ent in entities:
            if not ent.negated and ent.concept_code:
                key = f"{ent.terminology_system}:{ent.concept_code}"
                if key in self._concept_index:
                    vec[self._concept_index[key]] += 1.5

        lower = text.lower()
        for group_name, terms in BIOMEDICAL_SYNONYM_GROUPS.items():
            hits = sum(1 for term in terms if term in lower)
            if hits > 0:
                vec[self._concept_index[group_name]] += min(2.0, 0.75 * hits)

        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def build(self, texts: Sequence[str]) -> None:
        if not texts:
            self._dense_matrix = None
            self._svd = None
            self._neural_matrix = None
            return

        try:
            from app.services.model_registry import registry

            matrix = registry.embed(list(texts))
            self._neural_matrix = matrix if matrix.size and matrix.shape[0] == len(texts) else None
        except Exception:
            # No embedding weights: the hybrid lexical + concept retriever still runs.
            self._neural_matrix = None

        concept_vecs = np.vstack([self._encode_concepts(t) for t in texts])
        tfidf_mat = self._tfidf.fit_transform(texts)
        n_components = min(24, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1)
        if n_components >= 2:
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            lsa_vecs = self._svd.fit_transform(tfidf_mat)
            # L2-normalize LSA vectors
            norms = np.linalg.norm(lsa_vecs, axis=1, keepdims=True)
            lsa_vecs = np.divide(lsa_vecs, np.where(norms == 0, 1.0, norms))
            combined = np.hstack([concept_vecs * 1.4, lsa_vecs * 0.6])
        else:
            self._svd = None
            combined = concept_vecs

        row_norms = np.linalg.norm(combined, axis=1, keepdims=True)
        self._dense_matrix = np.divide(combined, np.where(row_norms == 0, 1.0, row_norms))

    def neural_scores(self, query: str) -> np.ndarray | None:
        """Cosine similarity from the pretrained biomedical embedding model."""
        if self._neural_matrix is None or not query.strip():
            return None
        try:
            from app.services.model_registry import registry

            vector = registry.embed([query])
            if not vector.size:
                return None
            scores = self._neural_matrix @ vector[0]
            return np.clip(scores, 0.0, 1.0)
        except Exception:
            return None

    def score_all(self, query: str) -> np.ndarray:
        if self._dense_matrix is None or not query.strip():
            return np.zeros(0 if self._dense_matrix is None else self._dense_matrix.shape[0], dtype=float)

        q_concept = self._encode_concepts(query).reshape(1, -1)
        if self._svd is not None:
            q_tfidf = self._tfidf.transform([query])
            q_lsa = self._svd.transform(q_tfidf)
            norm = np.linalg.norm(q_lsa)
            if norm > 0:
                q_lsa = q_lsa / norm
            q_vec = np.hstack([q_concept * 1.4, q_lsa * 0.6])
        else:
            q_vec = q_concept

        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm
        else:
            return np.zeros(self._dense_matrix.shape[0], dtype=float)

        return cosine_similarity(q_vec, self._dense_matrix).flatten()


class HybridBiomedicalRetriever:
    """Hybrid BM25 + Biomedical Concept Embedding retriever with Reciprocal Rank Fusion."""

    def __init__(self) -> None:
        self._chunks: list[IndexedChunk] = []
        self._bm25 = BM25Index()
        self._bio_embed = BiomedicalEmbeddingIndex()

    def build(self, chunks: Sequence[IndexedChunk]) -> None:
        self._chunks = list(chunks)
        texts = [c.text for c in self._chunks]
        self._bm25.build(texts)
        self._bio_embed.build(texts)

    def search(self, query: str, top_k: int = 4) -> list[tuple[IndexedChunk, float]]:
        if not self._chunks or not query.strip():
            return []

        bm25_raw = self._bm25.score_all(query)
        bio_raw = self._bio_embed.score_all(query)

        bm25_max = float(np.max(bm25_raw)) if bm25_raw.size else 0.0
        bm25_norm = bm25_raw / bm25_max if bm25_max > 0 else bm25_raw
        bio_clipped = np.clip(bio_raw, 0.0, 1.0)

        # Reciprocal Rank Fusion (RRF) bonus for items ranked highly by both retrievers
        bm25_ranks = np.argsort(np.argsort(-bm25_raw)) + 1
        bio_ranks = np.argsort(np.argsort(-bio_clipped)) + 1
        rrf = (1.0 / (60.0 + bm25_ranks)) + (1.0 / (60.0 + bio_ranks))
        rrf_norm = rrf / float(np.max(rrf)) if np.max(rrf) > 0 else rrf

        neural = self._bio_embed.neural_scores(query)
        has_neural = neural is not None and neural.size == bm25_norm.size
        if has_neural:
            # Pretrained biomedical embeddings take part in the fusion.
            hybrid_scores = (
                0.30 * bm25_norm + 0.35 * bio_clipped + 0.10 * rrf_norm + 0.25 * neural
            )
        else:
            hybrid_scores = 0.40 * bm25_norm + 0.45 * bio_clipped + 0.15 * rrf_norm

        ranked_indices = np.argsort(hybrid_scores)[::-1][:top_k]
        results: list[tuple[IndexedChunk, float]] = []
        for idx in ranked_indices:
            i = int(idx)
            if (
                bm25_raw[i] > 0.0
                or bio_clipped[i] > 0.05
                or (has_neural and neural[i] > 0.55)
            ):
                results.append((self._chunks[i], round(float(hybrid_scores[i]), 4)))
        return results


# Backwards-compatible alias
LocalEmbeddingIndex = HybridBiomedicalRetriever
