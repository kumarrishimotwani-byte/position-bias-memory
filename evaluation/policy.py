"""Member 4: the ranking a feedback-loop policy actually shows (D-073).

Member 3's `run_loop` ranks each round by

    scores = ranking_scores(prior, estimate, rule, n0, weight, mix)

then optionally replaces one slot (exploration) and swaps two ranks (swaps).
Those last two are random perturbations. The deterministic part, the order
of `scores`, is "the deployed policy". Evaluations that claim to compare
adaptive and frozen rankings must score THIS ordering, not the learner's raw
estimate (which is a post-hoc inference from the log).

    deployed_policy(...) -> PolicyEstimate whose values are the policy scores

so every metric in evaluation/metrics.py can be applied to it unchanged.
PolicyEstimate (Member 3's) ranks equal scores by ascending memory ID, exactly
as run_loop does, so the scored ordering is the shown ordering even with ties.
"""
from __future__ import annotations

import inspect

import numpy as np

from contracts import EstimatedUtility, MemorySet, Retriever

RANKING_KEYS = ("rule", "n0", "weight", "mix")  # the settings ranking_scores takes


def check_loop_settings(run_loop, settings: dict) -> None:
    """Reject settings the configured run_loop does not accept (typos fail loudly)."""
    accepted = set(inspect.signature(run_loop).parameters)
    unknown = set(settings) - accepted
    if unknown:
        raise ValueError(f"loop settings not accepted by run_loop: {sorted(unknown)}")


def prior_for(retriever: Retriever, memset: MemorySet) -> np.ndarray:
    """The loop's prior: the retriever's scores, min-max rescaled per query."""
    from retrieval.loop import prior_scores
    retriever.fit(memset)
    return prior_scores(retriever, memset)


def ranking_settings(run_loop, settings: dict) -> dict:
    """The ranking-rule settings that run_loop will use: explicit ones from the
    config, otherwise run_loop's own defaults (read from its signature)."""
    params = inspect.signature(run_loop).parameters
    return {key: settings.get(key, params[key].default) for key in RANKING_KEYS if key in params}


def deployed_policy(method: str, prior: np.ndarray, estimate: EstimatedUtility | None,
                    ranking: dict, query_ids, memory_ids, round_: int,
                    source: str) -> EstimatedUtility:
    """The policy's pre-exposure scores at the end of round `round_`, i.e. the
    ordering shown in round `round_ + 1` before exploration and swaps.

    Returns a retrieval.loop.PolicyEstimate (an EstimatedUtility subclass) so
    equal scores rank by ascending memory ID, the loop's tie-break.

    estimate=None is the frozen policy (the prior alone).
    """
    from retrieval.loop import PolicyEstimate, ranking_scores
    if estimate is not None and not (np.array_equal(estimate.query_ids, query_ids)
                                     and np.array_equal(estimate.memory_ids, memory_ids)):
        raise ValueError("the estimate must be on the memory set's grid")
    scores = ranking_scores(prior, estimate, **ranking)
    counts = (np.zeros(scores.shape, dtype=np.int64) if estimate is None
              else np.asarray(estimate.counts, dtype=np.int64))
    return PolicyEstimate(method, np.asarray(query_ids), np.asarray(memory_ids),
                          np.asarray(scores, dtype=float), counts, int(round_), source=source)
