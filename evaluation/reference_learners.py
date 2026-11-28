"""Reference naive and PBM learners, kept inside evaluation/ (D-014).

STAND-INS for Member 3's step 6 (naive) and step 7 (PBM) learners, so the
Cascade comparison, the bias-injection experiments and RQ4 can run before
Member 3's code lands. Swap them out through the runner config once it does.

  naive: alpha = clicks / impressions                       (raw CTR)
  pbm:   alpha = clicks / sum over impressions of gamma(rank)
         which reduces to CTR / gamma when a memory always sits at one rank
         (the lecture example 0.40 / 0.80 = 0.50).
Both read only clicks and ranks, never the hidden `examined` column.
Their estimates are ALWAYS labelled source="stub", even on a real log,
because the learner itself is a stand-in.
"""
from __future__ import annotations

import numpy as np

from contracts import EstimatedUtility, FeedbackLog
from evaluation.cascade import _grid_sums, _upto


def naive_learner(log: FeedbackLog, query_ids, memory_ids, upto_round=None) -> EstimatedUtility:
    log = _upto(log, upto_round)
    clicks = _grid_sums(log, log.click.astype(float), query_ids, memory_ids)
    shown = _grid_sums(log, np.ones(len(log)), query_ids, memory_ids)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(shown > 0, clicks / shown, np.nan)
    return EstimatedUtility("naive", np.asarray(query_ids), np.asarray(memory_ids), values,
                            shown.astype(np.int64), -1 if upto_round is None else int(upto_round),
                            source="stub")  # stand-in: always labelled stub (PR #6 review)


def pbm_learner(log: FeedbackLog, query_ids, memory_ids, gamma: np.ndarray,
                upto_round=None) -> EstimatedUtility:
    """gamma[i-1] = examination probability of rank i.

    The runner passes the TRUE simulator gamma (a best-case PBM). Member 3's
    learner estimates gamma from randomised swaps instead.
    """
    log = _upto(log, upto_round)
    g = np.asarray(gamma, dtype=float)[log.rank - 1]
    clicks = _grid_sums(log, log.click.astype(float), query_ids, memory_ids)
    expected_exams = _grid_sums(log, g, query_ids, memory_ids)
    shown = _grid_sums(log, np.ones(len(log)), query_ids, memory_ids)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(expected_exams > 0, clicks / expected_exams, np.nan)
    return EstimatedUtility("pbm", np.asarray(query_ids), np.asarray(memory_ids), values,
                            shown.astype(np.int64), -1 if upto_round is None else int(upto_round),
                            source="stub")  # stand-in: always labelled stub (PR #6 review)

