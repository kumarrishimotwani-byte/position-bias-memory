"""Contract 3: Oracle utility.

Producer: Member 2 (worldmodel/).  Consumers: Members 3 and 4.

The ground truth of the project ("relevance judgments" in IR terms).
utility[i, j] = how much memory j lowers the world model's prediction error
for query i:  error(no memory) - error(with memory j).  Higher is better;
values can be negative (a memory that makes the prediction worse).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OracleUtility:
    query_ids: np.ndarray   # (n_q,) int
    memory_ids: np.ndarray  # (n_m,) int
    utility: np.ndarray     # (n_q, n_m) float32
    definition: str = "error_drop_vs_empty"  # how utility was computed; see DECISIONS.md
    seed: int = 0
    source: str = "real"    # "real" or "stub"

    def _qi(self, query_id: int) -> int:
        return int(np.flatnonzero(self.query_ids == query_id)[0])

    def _mi(self, memory_id: int) -> int:
        return int(np.flatnonzero(self.memory_ids == memory_id)[0])

    def value(self, query_id: int, memory_id: int) -> float:
        return float(self.utility[self._qi(query_id), self._mi(memory_id)])

    def row(self, query_id: int) -> np.ndarray:
        """Utilities of all memories for one query, aligned with memory_ids."""
        return self.utility[self._qi(query_id)]

    def ideal_ranking(self, query_id: int, k: int | None = None) -> np.ndarray:
        """Memory ids sorted from most to least useful (the oracle ranking)."""
        order = np.argsort(-self.row(query_id), kind="stable")
        ids = self.memory_ids[order]
        return ids if k is None else ids[:k]

    def validate(self) -> None:
        if self.utility.shape != (len(self.query_ids), len(self.memory_ids)):
            raise ValueError("utility must be (n_queries, n_memories)")
        if not np.all(np.isfinite(self.utility)):
            raise ValueError("utility must be finite everywhere")
        if self.source not in ("real", "stub"):
            raise ValueError("source must be 'real' or 'stub'")

    def save(self, path: str) -> None:
        self.validate()
        np.savez_compressed(path, query_ids=self.query_ids, memory_ids=self.memory_ids,
                            utility=self.utility, definition=self.definition,
                            seed=self.seed, source=self.source)

    @classmethod
    def load(cls, path: str) -> "OracleUtility":
        d = np.load(path)
        return cls(d["query_ids"], d["memory_ids"], d["utility"], str(d["definition"]),
                   int(d["seed"]), str(d["source"]))
