"""STUB retriever: ranks memories at random. Obeys the Retriever contract."""
from __future__ import annotations

import numpy as np

from contracts import MemorySet, Query, Ranking


class RandomRetriever:
    name = "random_stub"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng([seed, 5])  # salted: independent of other stubs
        self.ids = None

    def fit(self, memories: MemorySet) -> None:
        self.ids = memories.memory_ids()

    def retrieve(self, query: Query, k: int) -> Ranking:
        ids = self.rng.permutation(self.ids)[:k]
        scores = np.sort(self.rng.random(len(ids)))[::-1]
        return Ranking(query_id=query.query_id, memory_ids=ids, scores=scores, retriever=self.name)
