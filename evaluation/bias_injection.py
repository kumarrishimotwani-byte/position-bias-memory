"""Member 4, step 4: noisy self-grading injector.

Position bias is one way feedback goes wrong: memories low in the ranking
are never examined. Self-grading is another: the agent grades its own
retrieved memories, and a lenient grader says "this helped" when it didn't
(Memory Reward Inflation). A click is not satisfaction.

This module corrupts a clean feedback log with controlled self-grading
noise, so RQ4 can turn each bias on and off separately:

  leniency    P(examined, unhelpful memory is graded helpful)   false positive
  harshness   P(examined, helpful memory is graded unhelpful)   false negative
  reinforce   leniency grows with how familiar the memory is,
              p = leniency * (1 + reinforce * f),
              f = prior retrievals of this memory / (1 + prior retrievals of the
                  most-retrieved memory so far), so 0 <= f < 1,
              modelling a grader that trusts familiar memories more. f is
              relative, so p never exceeds leniency * (1 + reinforce) however
              long the log grows (D-029; the earlier log(1 + count) form grew
              without bound and made every examined memory "helpful").

Only examined rows can change, so the contract rule "clicks only where
examined" still holds. The injector may read the hidden `examined` column:
it is part of the simulated environment, not a learner.
"""
from __future__ import annotations

import numpy as np

from contracts import FeedbackLog


def inject_self_grading(log: FeedbackLog, leniency: float = 0.0, harshness: float = 0.0,
                        reinforce: float = 0.0, seed: int = 0) -> FeedbackLog:
    for name, p in (("leniency", leniency), ("harshness", harshness)):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if reinforce < 0:
        raise ValueError("reinforce must be non-negative")
    rng = np.random.default_rng(seed)

    # familiarity of each memory before this row (log order: round, query, rank)
    order = np.lexsort((log.rank, log.query_id, log.round))
    familiarity = np.empty(len(log))
    seen: dict[int, int] = {}
    most = 0  # retrievals of the most-retrieved memory so far
    for j in order:
        m = int(log.memory_id[j])
        prior = seen.get(m, 0)
        familiarity[j] = prior / (1 + most)  # in [0, 1)
        seen[m] = prior + 1
        most = max(most, prior + 1)

    p_up = np.clip(leniency * (1 + reinforce * familiarity), 0, 1)
    u = rng.random(len(log))
    click = log.click.copy()
    up = log.examined & (log.click == 0) & (u < p_up)
    down = log.examined & (log.click == 1) & (u < harshness)
    click[up] = 1
    click[down] = 0
    tag = f"+selfgrade(len={leniency},harsh={harshness},reinf={reinforce})"
    out = FeedbackLog(log.round.copy(), log.query_id.copy(), log.rank.copy(),
                      log.memory_id.copy(), log.examined.copy(), click, log.swapped.copy(),
                      exposure_model=log.exposure_model, retriever=log.retriever + tag,
                      source=log.source)
    out.validate()
    return out
