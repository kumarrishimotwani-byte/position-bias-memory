"""Member 3, steps 6 and 7: the naive and PBM-corrected learners (D-029, D-030).

Both are called as  learner(log, query_ids, memory_ids, upto_round=None)  and
return an EstimatedUtility on that grid, NaN where a memory was never shown.
They read clicks, ranks and the swap flag. They never read the log's hidden
`examined` column, the oracle, or the simulator's true gamma.

    retrieval.learners:naive_learner
        alpha = clicks / impressions                       (raw CTR)

    retrieval.learners:pbm_learner
        alpha = clicks / sum over impressions of gamma_hat(rank shown)
        For a memory that stays at one rank this is CTR / gamma
        (lecture example: 0.40 / 0.80 = 0.50). It can exceed 1 on little data.

gamma_hat comes from the randomised rank swaps (estimate_gamma).
"""
from __future__ import annotations

import numpy as np

from contracts import EstimatedUtility, FeedbackLog
from contracts.feedback import COLUMNS


def _upto(log: FeedbackLog, upto_round: int | None) -> FeedbackLog:
    if upto_round is None:
        return log
    keep = log.round <= upto_round
    return FeedbackLog(**{c: getattr(log, c)[keep] for c in COLUMNS},
                       exposure_model=log.exposure_model, retriever=log.retriever,
                       source=log.source)


def _positions(ids: np.ndarray, values: np.ndarray, what: str) -> np.ndarray:
    """Index of each value within ids."""
    order = np.argsort(ids, kind="stable")
    found = np.searchsorted(ids, values, sorter=order)
    if np.any(found >= len(ids)) or np.any(ids[order[found]] != values):
        raise ValueError(f"the log contains a {what} that is not on the grid")
    return order[found]


def _estimate(method: str, log: FeedbackLog, query_ids, memory_ids, weight: np.ndarray,
              upto_round: int | None) -> EstimatedUtility:
    """clicks / summed weight per (query, memory); weight is one number per row."""
    query_ids, memory_ids = np.asarray(query_ids), np.asarray(memory_ids)
    cell = (_positions(query_ids, log.query_id, "query"),
            _positions(memory_ids, log.memory_id, "memory"))
    shape = (len(query_ids), len(memory_ids))
    clicks, total, shown = np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=np.int64)
    np.add.at(clicks, cell, log.click)
    np.add.at(total, cell, weight)
    np.add.at(shown, cell, 1)
    values = np.divide(clicks, total, out=np.full(shape, np.nan), where=total > 0)
    out = EstimatedUtility(method, query_ids, memory_ids, values, shown,
                           -1 if upto_round is None else int(upto_round), source=log.source)
    out.evidence = total  # what retrieval/loop.py weighs the estimate by (D-026)
    return out


def naive_learner(log: FeedbackLog, query_ids, memory_ids,
                  upto_round: int | None = None) -> EstimatedUtility:
    """Step 6: every impression counts as a chance to be clicked."""
    log = _upto(log, upto_round)
    return _estimate("naive", log, query_ids, memory_ids, np.ones(len(log)), upto_round)


# --- step 7 -------------------------------------------------------------------

def original_ranks(log: FeedbackLog) -> np.ndarray:
    """The rank each row had before any swap.

    A swapped session has exactly two swapped rows, which exchanged ranks.
    """
    original = log.rank.copy()
    rows = np.flatnonzero(log.swapped)
    if not len(rows):
        return original
    rows = rows[np.lexsort((log.rank[rows], log.query_id[rows], log.round[rows]))]
    if len(rows) % 2:
        raise ValueError("every swapped session needs exactly two swapped rows")
    a, b = rows[0::2], rows[1::2]
    session = np.stack([log.round[rows], log.query_id[rows]], axis=1)
    if (np.any(session[0::2] != session[1::2])
            or len(np.unique(session, axis=0)) != len(a)):
        raise ValueError("every swapped session needs exactly two swapped rows")
    original[a], original[b] = log.rank[b], log.rank[a]
    return original


def estimate_gamma(log: FeedbackLog, min_swapped_sessions: int = 20, floor: float = 0.05,
                   tol: float = 1e-10, max_iter: int = 5000) -> np.ndarray:
    """Examination probability of ranks 1..K, relative to rank 1.

    Model for a row shown at rank s that was originally at rank o:
        P(click) = gamma[s] * a[o]
    a[o] is the average attractiveness of what the ranker puts at o. Swaps are
    random, so a memory's position changes without its attractiveness changing,
    which separates gamma from a. Fitted to all impressions by alternating
        a[o]     = clicks from o / sum of gamma[s] over those impressions
        gamma[s] = clicks at s   / sum of a[o]     over those impressions
    (the Poisson maximum-likelihood updates), then divided by gamma[1].

    Returns all ones (no correction) until the log has min_swapped_sessions
    swapped sessions. A rank that swaps do not connect to rank 1 keeps 1.
    Values are clipped to [floor, 1].
    """
    if not 0 < floor <= 1:
        raise ValueError("floor must lie in (0, 1]")
    n_ranks = int(log.rank.max()) if len(log) else 0
    gamma = np.ones(n_ranks)
    if not len(log) or log.swapped.sum() // 2 < max(min_swapped_sessions, 1):
        return gamma

    cell = (original_ranks(log) - 1, log.rank - 1)
    shown = np.zeros((n_ranks, n_ranks))   # [original rank, shown rank]
    clicks = np.zeros((n_ranks, n_ranks))
    np.add.at(shown, cell, 1)
    np.add.at(clicks, cell, log.click)

    # Which ranks are tied to rank 1 by data? Walk original <-> shown links,
    # skipping any rank with no clicks (its factor is simply zero).
    from_ok, at_ok = clicks.sum(axis=1) > 0, clicks.sum(axis=0) > 0
    if not at_ok[0]:
        return gamma
    link = (shown > 0) & from_ok[:, None] & at_ok[None, :]
    at = np.zeros(n_ranks, dtype=bool)
    at[0] = True
    while True:
        origins = link[:, at].any(axis=1)
        grown = at | link[origins].any(axis=0)
        if np.array_equal(grown, at):
            break
        at = grown

    n, c = shown[origins], clicks[origins]
    g = at.astype(float)                   # ranks outside the group stay out of the fit
    for _ in range(max_iter):
        a = c @ at / np.maximum(n @ g, 1e-300)
        new = np.where(at, c.sum(axis=0) / np.maximum(a @ n, 1e-300), 0.0)
        new /= new[0]
        change = np.max(np.abs(new - g))
        g = new
        if change < tol:
            break

    gamma[at] = g[at]
    # No click ever at rank s, although memories from a connected rank were shown there.
    never = ~at_ok & (shown[origins].sum(axis=0) > 0)
    gamma[never] = 0.0
    return np.clip(gamma, floor, 1.0)


def pbm_estimate(log: FeedbackLog, query_ids, memory_ids, gamma: np.ndarray,
                 upto_round: int | None = None) -> EstimatedUtility:
    """The correction for a GIVEN gamma (gamma[i-1] belongs to rank i)."""
    log = _upto(log, upto_round)
    gamma = np.asarray(gamma, dtype=float)
    if len(log) and (len(gamma) < log.rank.max() or np.any(gamma <= 0)):
        raise ValueError("gamma needs a positive value for every rank in the log")
    weight = gamma[log.rank - 1] if len(log) else np.empty(0)
    return _estimate("pbm", log, query_ids, memory_ids, weight, upto_round)


def pbm_learner(log: FeedbackLog, query_ids, memory_ids, upto_round: int | None = None,
                min_swapped_sessions: int = 20, floor: float = 0.05) -> EstimatedUtility:
    """Step 7: estimate gamma from the swaps in the log so far, then correct."""
    log = _upto(log, upto_round)
    gamma = estimate_gamma(log, min_swapped_sessions, floor)
    out = pbm_estimate(log, query_ids, memory_ids, gamma)
    out.round = -1 if upto_round is None else int(upto_round)
    out.gamma = gamma
    return out
