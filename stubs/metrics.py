"""STUB for Member 4's metrics library: returns dummy values in the right ranges.

Lets Members 3 and 1 wire up plots and panels before evaluation/ is ready.
The real functions live in evaluation/ (Member 4, step 2).
"""
from __future__ import annotations

import numpy as np

from contracts import EstimatedUtility, MetricsRecord, OracleUtility


def compute_metrics(estimate: EstimatedUtility, oracle: OracleUtility, k: int = 10,
                    seed: int = 0) -> MetricsRecord:
    rng = np.random.default_rng([seed, 7, max(estimate.round, 0)])
    return MetricsRecord(
        method=estimate.method, round=estimate.round, k=k, seed=seed, source="stub",
        values={"ndcg@k": float(rng.uniform(0.3, 0.9)),
                "kendall_tau": float(rng.uniform(-0.2, 0.8)),
                "share_examined": float(rng.uniform(0.05, 0.5)),
                "gini_retrieval": float(rng.uniform(0.3, 0.9)),
                "zipf_exponent": float(rng.uniform(0.5, 1.5))},
    )
