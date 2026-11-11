"""Contract 6: Estimated utility.

Producers: Member 3 (naive, PBM), Member 4 (Cascade, LUCID-style),
Member 2 (FAR-lite).  Consumer: Member 4's metrics.

What a learner believes each memory is worth for each query, laid out on the
same grid as the OracleUtility so the two can be compared cell by cell.
NaN means "no evidence yet" (e.g. a memory that was never shown).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EstimatedUtility:
    method: str             # "naive", "pbm", "cascade", "lucid", "far_lite", "oracle", ...
    query_ids: np.ndarray   # (n_q,) int, same order as the oracle
    memory_ids: np.ndarray  # (n_m,) int, same order as the oracle
    values: np.ndarray      # (n_q, n_m) float, NaN where there is no evidence
    counts: np.ndarray      # (n_q, n_m) int, impressions used for each estimate
    round: int = -1         # estimate after this feedback round (-1 = all rounds)
    source: str = "real"    # "real" or "stub"

    def ranking_for(self, query_id: int, k: int | None = None) -> np.ndarray:
        """Memory ids sorted by estimated utility, best first; NaN goes last."""
        qi = int(np.flatnonzero(self.query_ids == query_id)[0])
        v = np.where(np.isnan(self.values[qi]), -np.inf, self.values[qi])
        ids = self.memory_ids[np.argsort(-v, kind="stable")]
        return ids if k is None else ids[:k]

    def validate(self) -> None:
        shape = (len(self.query_ids), len(self.memory_ids))
        if self.values.shape != shape or self.counts.shape != shape:
            raise ValueError(f"values and counts must have shape {shape}")
        if np.any(self.counts < 0):
            raise ValueError("counts must be non-negative")
        if self.source not in ("real", "stub"):
            raise ValueError("source must be 'real' or 'stub'")
