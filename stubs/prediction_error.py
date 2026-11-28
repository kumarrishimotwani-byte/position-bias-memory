"""STUB for Member 2's prediction_error(query, ranking, k).

Pretends that each retrieved memory lowers the error by its oracle utility,
with diminishing returns. The real version runs the world model.
"""
from __future__ import annotations

import numpy as np

from contracts import OracleUtility, Query, Ranking


def prediction_error(query: Query, ranking: Ranking, k: int, oracle: OracleUtility,
                     base_error: float = 1.0) -> float:
    gains = np.array([max(oracle.value(query.query_id, int(m)), 0.0)
                      for m in ranking.memory_ids[:k]])
    gains = np.sort(gains)[::-1] * 0.5 ** np.arange(len(gains))  # diminishing returns
    return float(base_error * np.exp(-gains.sum()))
