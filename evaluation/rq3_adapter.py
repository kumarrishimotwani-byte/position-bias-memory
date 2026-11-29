"""Member 4, step 6: backend adapter for Member 1's RQ3 sweep (sim/rq3.py).

Member 1's sweep calls  backend(case, episodes)  and expects exactly two
MetricsRecords, `naive` and `oracle`, each with `prediction_error`, whose
source, seed, k and round match the case.

Two separate paths, chosen by the component file:

CLOSED LOOP (the component file has a `loop` role, e.g. retrieval.loop:run_loop)
  memories(episodes) -> oracle -> run_loop(memset, oracle, retriever,
      learner = the configured naive learner, k = case.k,
      eta = case.examination_decay, n_rounds = case.rounds, seed = case.seed,
      **loop_settings)
  `naive` scores the DEPLOYED policy after the last round: the loop's own
  ranking_scores(prior, naive estimate, rule, ...) top-k, i.e. what the loop
  would show next (before exploration and swaps). See evaluation/policy.py.
  Optional `loop_settings:` (a mapping) in the same file sets rule, n0,
  explore_prob, alpha_scale, ... ; unknown keys are an error.

REPLAY (no `loop` role; the stub path)
  memories -> oracle -> feedback role (a log from a fixed ranking)
  -> naive estimate -> its top-k. This is a POST-HOC estimate from a fixed
  log, not a deployed adaptive policy, and is always labelled stub.

`oracle` is the oracle's ideal top-k in both paths. Provenance comes from
the configured roles AND every object returned (memory set, oracle, log,
estimate): any stub makes both records "stub", and Member 1's sweep then
refuses them for a `source: real` run.
"""
from __future__ import annotations

import inspect

import numpy as np
import yaml

from contracts import Ranking, load_component
from evaluation.policy import check_loop_settings, deployed_policy, prior_for, ranking_settings
from evaluation.runner import DEFAULT_LEARNERS, _is_stub

COMPONENTS = "experiments/components.yaml"


def _memories(roles, episodes, seed):
    make_memories = load_component(roles["memories"])
    params = inspect.signature(make_memories).parameters
    takes_episodes = "episodes" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if takes_episodes:
        return make_memories(episodes=episodes, seed=seed)
    if _is_stub(roles["memories"]):  # the synthetic stub does not read episodes
        return make_memories(seed=seed)
    raise TypeError(f"memories factory {roles['memories']} must accept the rover episodes "
                    "(an `episodes` parameter) to be used for RQ3")


def _closed_loop(case, roles, memset, oracle, learner):
    run_loop = load_component(roles["loop"])
    if "retriever" not in roles:
        raise ValueError("the closed-loop path needs a `retriever` role")
    settings = dict(roles.get("loop_settings") or {})
    settings.setdefault("swap_prob", 0.1 if case.k > 1 else 0.0)
    check_loop_settings(run_loop, settings)
    make_retriever = load_component(roles["retriever"])
    log = run_loop(memset, oracle, make_retriever(), n_rounds=case.rounds, k=case.k,
                   eta=case.examination_decay, learner=learner, seed=case.seed, **settings)
    estimate = learner(log, memset.query_ids(), memset.memory_ids())
    prior = prior_for(make_retriever(), memset)  # a fresh retriever, same fit as in the loop
    policy = deployed_policy("naive", prior, estimate, ranking_settings(run_loop, settings),
                             memset.query_ids(), memset.memory_ids(), case.rounds - 1,
                             source=estimate.source)
    return log, estimate, policy


def rq3_backend(case, episodes, components: str = COMPONENTS):
    with open(components) as f:
        roles = yaml.safe_load(f)
    roles.setdefault("learner_naive", DEFAULT_LEARNERS["naive"])
    closed = "loop" in roles
    used = ("memories", "oracle", "prediction_error", "learner_naive") + (
        ("loop", "retriever") if closed else ("feedback",))
    stub = any(_is_stub(roles[r]) for r in used)

    memset = _memories(roles, episodes, case.seed)
    oracle = load_component(roles["oracle"])(memset, seed=case.seed)
    learner_fn = load_component(roles["learner_naive"])

    if closed:
        log, estimate, scored = _closed_loop(
            case, roles, memset, oracle, lambda log, q, m: learner_fn(log, q, m))
    else:
        log = load_component(roles["feedback"])(
            oracle, seed=case.seed, n_rounds=case.rounds, k=case.k,
            eta=case.examination_decay, swap_prob=0.1 if case.k > 1 else 0.0)
        estimate = learner_fn(log, oracle.query_ids, oracle.memory_ids)
        scored = estimate  # post-hoc estimate from a fixed log (stub path)
        stub = True  # the replay path is never a real RQ3 result

    pred = load_component(roles["prediction_error"])
    takes_oracle = "oracle" in inspect.signature(pred).parameters  # the stub needs it
    errors = {"naive": [], "oracle": []}
    for q in memset.queries:
        for method, ids in (("naive", scored.ranking_for(q.query_id, case.k)),
                            ("oracle", oracle.ideal_ranking(q.query_id, case.k))):
            ranking = Ranking(q.query_id, ids, np.linspace(1, 0, len(ids)), method)
            kwargs = {"oracle": oracle} if takes_oracle else {}
            errors[method].append(pred(q, ranking, case.k, **kwargs))

    # provenance from what actually came back, not only from module names
    objects = (memset, oracle, log, estimate, scored)
    stub = stub or any(getattr(o, "source", "stub") != "real" for o in objects)
    source = "stub" if stub else "real"
    return [case.record(m, {"prediction_error": float(np.mean(e))}, source=source)
            for m, e in errors.items()]
