"""Member 4, step 6: backend adapter for Member 1's RQ3 sweep (sim/rq3.py).

Member 1's sweep calls  backend(case, episodes)  and expects exactly two
MetricsRecords, `naive` and `oracle`, each with `prediction_error`, whose
source, seed, k and round match the case. This adapter runs the team
pipeline for one case:

  memories(episodes) -> oracle -> feedback (k = case.k, eta = case.examination_decay,
  rounds = case.rounds) -> naive learner -> top-k ranking per query
  -> prediction_error for the naive ranking and the oracle ranking.

While the roles in experiments/components.yaml are stubs, the records are
labelled "stub", and Member 1's sweep then refuses them for a `source: real`
run. That is intended: a real RQ3 result needs Members 2 and 3's components.
"""
from __future__ import annotations

import inspect

import numpy as np
import yaml

from contracts import MetricsRecord, Ranking, load_component
from evaluation.runner import DEFAULT_LEARNERS, _is_stub

COMPONENTS = "experiments/components.yaml"


def rq3_backend(case, episodes, components: str = COMPONENTS):
    with open(components) as f:
        roles = yaml.safe_load(f)
    roles.setdefault("learner_naive", DEFAULT_LEARNERS["naive"])
    used = ("memories", "oracle", "feedback", "prediction_error", "learner_naive")
    stub = any(_is_stub(roles[r]) for r in used)

    make_memories = load_component(roles["memories"])
    if "episodes" in inspect.signature(make_memories).parameters:
        memset = make_memories(episodes=episodes, seed=case.seed)
    else:  # synthetic stub: does not read episodes
        memset = make_memories(seed=case.seed)
    oracle = load_component(roles["oracle"])(memset, seed=case.seed)
    log = load_component(roles["feedback"])(
        oracle, seed=case.seed, n_rounds=case.rounds, k=case.k,
        eta=case.examination_decay, swap_prob=0.1 if case.k > 1 else 0.0)
    naive = load_component(roles["learner_naive"])(log, oracle.query_ids, oracle.memory_ids)

    pred = load_component(roles["prediction_error"])
    takes_oracle = "oracle" in inspect.signature(pred).parameters  # the stub needs it
    errors = {"naive": [], "oracle": []}
    for q in memset.queries:
        for method, ids in (("naive", naive.ranking_for(q.query_id, case.k)),
                            ("oracle", oracle.ideal_ranking(q.query_id, case.k))):
            ranking = Ranking(q.query_id, ids, np.linspace(1, 0, len(ids)), method)
            kwargs = {"oracle": oracle} if takes_oracle else {}
            errors[method].append(pred(q, ranking, case.k, **kwargs))

    source = "stub" if stub else "real"
    return [case.record(m, {"prediction_error": float(np.mean(e))}, source=source)
            for m, e in errors.items()]
