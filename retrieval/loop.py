"""Member 3, step 5: the multi-round feedback loop that writes the Feedback log (D-026).

Each round, for every query:
  1. rank the memories by one of two rules:
       "blend"     (clicks + n0 * prior) / (evidence + n0)     (D-026, default)
       "additive"  prior + weight * estimate                   (D-031)
  2. show the top k; with probability swap_prob swap two of those ranks
  3. sample examination and clicks (retrieval/exposure.py)
At the end of the round:
  4. the optional grader may corrupt this round's clicks (self-grading noise)
  5. the learner re-estimates utility from the log, which changes the next ranking

prior     the retriever's score for the memory, min-max rescaled per query
clicks    learner's estimate * evidence
evidence  the estimate's `evidence` array if it has one, else its `counts`
With no evidence the score is the prior under both rules: "blend" then moves a
shown memory toward its click rate (which can drop it below unshown ones), while
"additive" can only raise it. With learner=None the ranking never
changes (apart from swaps).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from contracts import EstimatedUtility, FeedbackLog, MemorySet, OracleUtility, Retriever
from contracts.feedback import COLUMNS
from retrieval.exposure import EXPOSURE_MODELS, attractiveness, pbm_gamma, simulate_session
from retrieval.retrievers import min_max

Learner = Callable[..., EstimatedUtility]   # learner(log, query_ids, memory_ids)
Grader = Callable[[FeedbackLog], FeedbackLog]

RULES = ("blend", "additive")
DTYPES = {"round": np.int64, "query_id": np.int64, "rank": np.int64, "memory_id": np.int64,
          "examined": bool, "click": np.int8, "swapped": bool}
STREAM = 31  # keeps the loop's random numbers independent of the stubs' (D-017)


def prior_scores(retriever: Retriever, memset: MemorySet) -> np.ndarray:
    """(n_queries, n_memories) retriever scores rescaled to [0, 1] per query.

    Uses only the Retriever contract. A memory the retriever does not return
    gets a prior of 0.
    """
    ids = memset.memory_ids()
    column = {int(m): j for j, m in enumerate(ids)}
    prior = np.zeros((len(memset.queries), len(ids)))
    for i, query in enumerate(memset.queries):
        ranking = retriever.retrieve(query, len(ids))
        ranking.validate()
        if len(ranking.memory_ids):
            cols = [column[int(m)] for m in ranking.memory_ids]
            prior[i, cols] = min_max(np.asarray(ranking.scores, dtype=float))
    return prior


def blended_scores(prior: np.ndarray, estimate: EstimatedUtility | None, n0: float) -> np.ndarray:
    """(clicks + n0 * prior) / (evidence + n0), for every (query, memory)."""
    if estimate is None:
        return prior
    evidence = np.asarray(getattr(estimate, "evidence", estimate.counts), dtype=float)
    known = ~np.isnan(estimate.values)
    evidence = np.where(known, evidence, 0.0)
    clicks = np.where(known, estimate.values, 0.0) * evidence
    return (clicks + n0 * prior) / (evidence + n0)


def additive_scores(prior: np.ndarray, estimate: EstimatedUtility | None,
                    weight: float) -> np.ndarray:
    """prior + weight * estimate; a memory without an estimate gets no bonus."""
    if estimate is None:
        return prior
    return prior + weight * np.nan_to_num(estimate.values, nan=0.0)


def run_loop(memset: MemorySet, oracle: OracleUtility, retriever: Retriever, *,
             n_rounds: int = 50, k: int = 10, exposure_model: str = "pbm", eta: float = 1.0,
             swap_prob: float = 0.1, n0: float = 2.0, learner: Learner | None = None,
             grade: Grader | None = None, seed: int = 0, rule: str = "blend",
             weight: float = 1.0) -> FeedbackLog:
    """Run the loop and return the log the agent saw (after grading, if any).

    grade(log so far) must return a log with the same rows; only the clicks of
    the newest round are taken from it, so earlier feedback never changes.
    Metrics and learners must not read the log's `examined` column.
    """
    if n_rounds < 1 or k < 1:
        raise ValueError("n_rounds and k must be at least 1")
    if exposure_model not in EXPOSURE_MODELS:
        raise ValueError(f"exposure_model must be one of {EXPOSURE_MODELS}")
    if not 0 <= swap_prob <= 1:
        raise ValueError("swap_prob must lie in [0, 1]")
    if not n0 > 0:
        raise ValueError("n0 must be positive")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    if not weight >= 0:
        raise ValueError("weight must be non-negative")
    pbm_gamma(1, eta)  # rejects a negative eta
    memset.validate()
    if not memset.memories or not memset.queries:
        raise ValueError("the loop needs at least one memory and one query")

    query_ids, memory_ids = memset.query_ids(), memset.memory_ids()
    alpha_table = attractiveness(oracle)
    q_row = {int(q): i for i, q in enumerate(oracle.query_ids)}
    m_col = {int(m): j for j, m in enumerate(oracle.memory_ids)}
    try:  # the same grid as alpha, in the memory set's order
        alpha = alpha_table[np.ix_([q_row[int(q)] for q in query_ids],
                                   [m_col[int(m)] for m in memory_ids])]
    except KeyError as missing:
        raise ValueError(f"the oracle table has no entry for id {missing}") from None

    retriever.fit(memset)
    prior = prior_scores(retriever, memset)
    stub = ("stub" in (memset.source, oracle.source)
            or type(retriever).__module__.startswith("stubs."))

    n_shown = min(k, len(memory_ids))
    rows = {c: np.empty(0, dtype=DTYPES[c]) for c in COLUMNS}
    estimate = None

    def as_log() -> FeedbackLog:
        return FeedbackLog(**rows, exposure_model=exposure_model, retriever=retriever.name,
                           source="stub" if stub else "real")

    for r in range(n_rounds):
        scores = (blended_scores(prior, estimate, n0) if rule == "blend"
                  else additive_scores(prior, estimate, weight))
        new = {c: [] for c in COLUMNS}
        for qi, qid in enumerate(query_ids):
            # One stream per (round, query): runs with different learners share it.
            rng = np.random.default_rng([seed, STREAM, r, qi])
            order = np.lexsort((memory_ids, -scores[qi]))[:n_shown]
            swapped = np.zeros(n_shown, dtype=bool)
            do_swap, pair = rng.random(), rng.random(2)  # always drawn
            if n_shown >= 2 and do_swap < swap_prob:
                a = int(pair[0] * n_shown)
                b = int(pair[1] * (n_shown - 1))
                b += b >= a  # any rank other than a
                order[[a, b]] = order[[b, a]]
                swapped[[a, b]] = True
            examined, click = simulate_session(alpha[qi, order], exposure_model, rng, eta)
            new["round"].append(np.full(n_shown, r))
            new["query_id"].append(np.full(n_shown, qid))
            new["rank"].append(np.arange(1, n_shown + 1))
            new["memory_id"].append(memory_ids[order])
            new["examined"].append(examined)
            new["click"].append(click)
            new["swapped"].append(swapped)
        start = len(rows["round"])
        rows = {c: np.concatenate([rows[c], *new[c]]).astype(DTYPES[c]) for c in COLUMNS}

        if grade is not None:
            graded = grade(as_log())
            if len(graded) != len(rows["round"]) or not all(
                    np.array_equal(getattr(graded, c), rows[c]) for c in COLUMNS if c != "click"):
                raise ValueError("the grader may change clicks only")
            graded.validate()
            rows["click"] = np.concatenate([rows["click"][:start], graded.click[start:]]).astype(np.int8)

        if learner is not None and r + 1 < n_rounds:
            estimate = learner(as_log(), query_ids, memory_ids)
            estimate.validate()
            if not (np.array_equal(estimate.query_ids, query_ids)
                    and np.array_equal(estimate.memory_ids, memory_ids)):
                raise ValueError("the learner must return estimates on the grid it was given")
            stub = stub or estimate.source == "stub"

    log = as_log()
    log.validate()
    return log
