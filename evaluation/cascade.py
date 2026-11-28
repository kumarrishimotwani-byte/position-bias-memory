"""Member 4, step 3: the Cascade correction learner.

The Cascade model (Craswell et al., 2008) says the agent reads the ranking
top-down and stops at the first helpful memory. So in one session (one query
in one round), with C(i) = 1 if rank i was clicked:

    E(1) = 1
    E(i+1) = E(i) * (1 - C(i))         <- the lecture rule

E(i) is 1 for every rank up to and including the first click, and 0 after it.
Memories below the first click were never examined, so their lack of a click
says nothing about them. The Cascade estimate of a memory's attractiveness is

    alpha(q, m) = sum of clicks on m / sum of E over the impressions of m

i.e. clicks divided by inferred examinations, not by impressions. The naive
CTR divides by impressions, so it penalises memories that sit below a popular
one.

The learner reads ONLY clicks (never the log's hidden `examined` column).
"""
from __future__ import annotations

import numpy as np

from contracts import EstimatedUtility, FeedbackLog


def cascade_examination(log: FeedbackLog) -> np.ndarray:
    """Inferred examination E for every row of the log, from clicks alone."""
    order = np.lexsort((log.rank, log.query_id, log.round))  # sessions, then rank
    rnd, qid, click = log.round[order], log.query_id[order], log.click[order].astype(float)
    new_session = np.ones(len(order), dtype=bool)
    new_session[1:] = (rnd[1:] != rnd[:-1]) | (qid[1:] != qid[:-1])
    E = np.empty(len(order))
    e = 1.0
    for j in range(len(order)):
        if new_session[j]:
            e = 1.0                     # E(1) = 1
        E[j] = e
        e = e * (1.0 - click[j])        # E(i+1) = E(i)(1 - C(i))
    out = np.empty(len(order))
    out[order] = E
    return out


def _grid_sums(log: FeedbackLog, weights: np.ndarray, query_ids: np.ndarray,
               memory_ids: np.ndarray) -> np.ndarray:
    qpos = {int(q): i for i, q in enumerate(query_ids)}
    mpos = {int(m): j for j, m in enumerate(memory_ids)}
    grid = np.zeros((len(query_ids), len(memory_ids)))
    rows = np.fromiter((qpos[int(q)] for q in log.query_id), dtype=np.int64, count=len(log))
    cols = np.fromiter((mpos[int(m)] for m in log.memory_id), dtype=np.int64, count=len(log))
    np.add.at(grid, (rows, cols), weights)
    return grid


def _upto(log: FeedbackLog, upto_round: int | None) -> FeedbackLog:
    if upto_round is None:
        return log
    keep = log.round <= upto_round
    return FeedbackLog(**{c: getattr(log, c)[keep] for c in
                          ("round", "query_id", "rank", "memory_id", "examined", "click", "swapped")},
                       exposure_model=log.exposure_model, retriever=log.retriever,
                       source=log.source)


def cascade_learner(log: FeedbackLog, query_ids: np.ndarray, memory_ids: np.ndarray,
                    upto_round: int | None = None) -> EstimatedUtility:
    """Cascade-corrected utility estimate on the oracle's (query, memory) grid.

    upto_round: use only rounds <= this (for learning curves); None = all rounds.
    Cells with no inferred examination are NaN (no evidence).
    """
    log = _upto(log, upto_round)
    E = cascade_examination(log)
    clicks = _grid_sums(log, log.click * E, query_ids, memory_ids)  # clicks where E = 1
    exams = _grid_sums(log, E, query_ids, memory_ids)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(exams > 0, clicks / exams, np.nan)
    return EstimatedUtility(
        method="cascade", query_ids=np.asarray(query_ids), memory_ids=np.asarray(memory_ids),
        values=values, counts=exams.round().astype(np.int64),
        round=-1 if upto_round is None else int(upto_round), source=log.source)
