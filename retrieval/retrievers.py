"""Member 3, step 2: BM25, cosine and hybrid retrievers (Retriever contract, D-022).

Each retriever scores EVERY memory for a query, then returns the k best, with
ties broken by the smaller memory_id so that results are repeatable.

    retrieval.retrievers:BM25Retriever     tokens of the state windows
    retrieval.retrievers:CosineRetriever   embeddings
    retrieval.retrievers:HybridRetriever   weighted sum of the two
"""
from __future__ import annotations

import numpy as np

from contracts import MemorySet, Query, Ranking
from retrieval.bm25 import InvertedIndex
from retrieval.tokenizer import StateTokenizer


class _ScoringRetriever:
    name: str
    memory_ids: np.ndarray | None = None

    def fit(self, memories: MemorySet) -> None:
        if not memories.memories:
            raise ValueError("cannot fit a retriever on an empty memory set")
        self.memory_ids = memories.memory_ids()
        self._index(memories)

    def _index(self, memories: MemorySet) -> None:
        raise NotImplementedError

    def score_all(self, query: Query) -> np.ndarray:
        """One score per memory, in the order of self.memory_ids."""
        raise NotImplementedError

    def retrieve(self, query: Query, k: int) -> Ranking:
        if self.memory_ids is None:
            raise RuntimeError("fit the retriever first")
        if k < 0:
            raise ValueError("k must be non-negative")
        scores = self.score_all(query)
        order = np.lexsort((self.memory_ids, -scores))[:k]  # score down, then id up
        return Ranking(query_id=query.query_id, memory_ids=self.memory_ids[order],
                       scores=scores[order], retriever=self.name)


class BM25Retriever(_ScoringRetriever):
    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75, tokenizer: dict | None = None):
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("need k1 >= 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        self.tokenizer_settings = dict(tokenizer or {})

    def _index(self, memories: MemorySet) -> None:
        self.tokenizer = StateTokenizer(**self.tokenizer_settings).fit(memories)
        self.index = InvertedIndex([self.tokenizer.memory_terms(m) for m in memories.memories])

    def score_all(self, query: Query) -> np.ndarray:
        return self.index.bm25(self.tokenizer.query_terms(query), self.k1, self.b)


def _unit(x: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1; a zero vector stays zero (cosine 0)."""
    x = np.asarray(x, dtype=float)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


class CosineRetriever(_ScoringRetriever):
    name = "cosine"

    def _index(self, memories: MemorySet) -> None:
        self.matrix = _unit(memories.memory_embeddings())

    def score_all(self, query: Query) -> np.ndarray:
        return self.matrix @ _unit(query.embedding)


def min_max(scores: np.ndarray) -> np.ndarray:
    """Rescale to [0, 1]. If all scores are equal they carry no ranking, so all 0."""
    low, span = scores.min(), np.ptp(scores)
    return (scores - low) / span if span > 0 else np.zeros_like(scores)


class HybridRetriever(_ScoringRetriever):
    """weight * cosine + (1 - weight) * BM25, each min-max rescaled per query."""

    name = "hybrid"

    def __init__(self, weight: float = 0.5, k1: float = 1.2, b: float = 0.75,
                 tokenizer: dict | None = None):
        if not 0 <= weight <= 1:
            raise ValueError("weight must lie in [0, 1]")
        self.weight = weight
        self.bm25 = BM25Retriever(k1, b, tokenizer)
        self.cosine = CosineRetriever()

    def _index(self, memories: MemorySet) -> None:
        self.bm25.fit(memories)
        self.cosine.fit(memories)

    def score_all(self, query: Query) -> np.ndarray:
        return (self.weight * min_max(self.cosine.score_all(query))
                + (1 - self.weight) * min_max(self.bm25.score_all(query)))
