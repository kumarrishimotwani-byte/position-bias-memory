"""Member 4, step 5: LUCID-style verifier baseline.

LUCID (from the Memory Reward Inflation paper) fixes inflated self-grades
with an INDEPENDENT check: a memory's credit is kept only if separate
evidence confirms it helps. Clicks alone can't do this, because the
self-grader produced them.

Here: take any utility estimate (e.g. naive CTR on a lenient log). For each
query, send the `n_verify` highest-scored memories (the ones most likely to
be inflated) to a verifier. A memory that fails is demoted:
    new value = v - (1 - demotion) * |v|
which is demotion * v for v >= 0 (demotion = 0 removes the credit) and moves
a negative v further down, so failing a check can never improve a rank.

The verifier is any function verify(query_id, memory_id) -> bool:
  - stub / experiments: `oracle_verifier` = noisy check of the oracle utility
    (does adding this memory lower the prediction error?)
  - integration: run Member 2's world model and test
    prediction_error(no memory) > prediction_error(this memory).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from contracts import EstimatedUtility, OracleUtility

Verifier = Callable[[int, int], bool]


def oracle_verifier(oracle: OracleUtility, noise: float = 0.1, threshold: float = 0.0,
                    seed: int = 0) -> Verifier:
    """Passes a memory if its oracle utility plus Gaussian noise exceeds threshold.

    `noise` makes the verifier imperfect, like a real independent check.
    The check is deterministic per (query, memory) pair, so asking twice gives
    the same answer.
    """
    rng = np.random.default_rng(seed)
    noisy = oracle.utility + noise * rng.normal(size=oracle.utility.shape)
    qpos = {int(q): i for i, q in enumerate(oracle.query_ids)}
    mpos = {int(m): j for j, m in enumerate(oracle.memory_ids)}
    return lambda q, m: bool(noisy[qpos[int(q)], mpos[int(m)]] > threshold)


def lucid_verify(estimate: EstimatedUtility, verify: Verifier, n_verify: int = 5,
                 demotion: float = 0.0) -> EstimatedUtility:
    if n_verify < 0 or not 0.0 <= demotion <= 1.0:
        raise ValueError("n_verify must be >= 0 and demotion in [0, 1]")
    values = estimate.values.copy()
    for qi, q in enumerate(estimate.query_ids):
        for m in estimate.ranking_for(int(q), n_verify):
            mj = int(np.flatnonzero(estimate.memory_ids == m)[0])
            if np.isnan(values[qi, mj]):
                continue  # no credit to verify
            if not verify(int(q), int(m)):
                v = values[qi, mj]
                values[qi, mj] = v - (1.0 - demotion) * abs(v)  # = v*demotion if v >= 0;
                #                                     never raises a negative score
    return EstimatedUtility("lucid", estimate.query_ids, estimate.memory_ids, values,
                            estimate.counts.copy(), estimate.round, source=estimate.source)
