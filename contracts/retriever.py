"""Contract 4: Retriever.

Producers: Member 3 (BM25, cosine, hybrid, learned) and Member 2 (FAR-lite).
Consumers: Members 3 and 4, and the demo.

Every retriever is fitted on a MemorySet and returns a Ranking for a query:
memory ids sorted best first, with their scores.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .memory import MemorySet, Query


@dataclass
class Ranking:
    query_id: int
    memory_ids: np.ndarray  # (k,) int, best first; rank 1 = memory_ids[0]
    scores: np.ndarray      # (k,) float, non-increasing
    retriever: str          # name of the retriever that produced it

    def validate(self) -> None:
        if self.memory_ids.shape != self.scores.shape or self.memory_ids.ndim != 1:
            raise ValueError("memory_ids and scores must be 1-D arrays of equal length")
        if len(np.unique(self.memory_ids)) != len(self.memory_ids):
            raise ValueError("a memory may appear only once in a ranking")
        if np.any(np.diff(self.scores) > 1e-12):
            raise ValueError("scores must be sorted best first (non-increasing)")


@runtime_checkable
class Retriever(Protocol):
    name: str

    def fit(self, memories: MemorySet) -> None:
        """Index the memories (build an inverted index, store embeddings, ...)."""
        ...

    def retrieve(self, query: Query, k: int) -> Ranking:
        """Return the top-k memories for the query, best first."""
        ...
