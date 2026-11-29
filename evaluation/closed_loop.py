"""Member 4, step 9: closed-loop experiments on Member 3's feedback loop.

The replay runner (evaluation/runner.py without a `loop:` section) builds a
whole log from a fixed ranking, then corrupts grades afterwards, so corrupted
clicks never change later rankings. Here each method runs INSIDE the loop:

  for each round:  rank with the method's current estimate (blended with the
                   retriever prior, D-026)  ->  examination and clicks
                   ->  self-grading noise on THIS round's clicks
                   ->  the method re-estimates utility  ->  next round's ranking

so exposure bias and self-grading both feed back into what is shown next.

Config, in addition to the runner's keys:

    loop:
      run: retrieval.loop:run_loop             # Member 3, step 5
      retriever: retrieval.retrievers:CosineRetriever
      n0: 2.0                 # every other key is passed to run_loop as is,
      rule: blend             # e.g. rule, explore_prob, alpha_scale (D-072)
      explore_prob: 0.0
      alpha_scale: table

Methods: naive, pbm, cascade, lucid each drive their own loop (same seed, so
they share randomness). At each checkpoint the reported ranking metrics
(ndcg@k, kendall_tau, ...) score the DEPLOYED policy: the loop's own
ranking_scores(prior, estimate, rule, ...) ordering, i.e. what it shows next
before exploration and swaps (D-073). The learner's raw estimate is kept as
custom:estimate_* (a post-hoc inference from the log).

`naive_fixed` is the loop with no learner: its deployed policy is the frozen
retriever prior; its custom:estimate_* columns are the naive estimate from
that log. `oracle` is the ranking ceiling and has no loop
metrics. The PBM stand-in still gets the TRUE gamma (D-014), and the verifier
is still oracle-based (D-016) until Member 3's step 7 and Member 2's step 8.
"""
from __future__ import annotations

import inspect
from functools import partial

import numpy as np

from contracts import EstimatedUtility, MetricsRecord, load_component
from evaluation.bias_injection import inject_self_grading
from evaluation.cascade import cascade_learner
from evaluation.metrics import compute_metrics
from evaluation.policy import check_loop_settings, deployed_policy, prior_for, ranking_settings
from evaluation.verifier import lucid_verify, oracle_verifier

LOOP_METHODS = ("naive", "pbm", "cascade", "lucid", "naive_fixed")


def _estimators(c: dict, roles: dict, oracle, gamma, verify):
    """method -> estimator(log, query_ids, memory_ids, upto_round) -> EstimatedUtility."""
    from evaluation.runner import DEFAULT_LEARNERS

    def naive(log, q, m, upto_round=None):
        return load_component(roles["learner_naive"])(log, q, m, upto_round=upto_round)

    def pbm(log, q, m, upto_round=None):
        f = load_component(roles["learner_pbm"])
        if roles["learner_pbm"] == DEFAULT_LEARNERS["pbm"]:  # stand-in: true gamma (D-014)
            return f(log, q, m, gamma=gamma, upto_round=upto_round)
        return f(log, q, m, upto_round=upto_round)

    def cascade(log, q, m, upto_round=None):
        return cascade_learner(log, q, m, upto_round=upto_round)

    vcfg = c.get("verifier", {})
    base = {"naive": naive, "pbm": pbm, "cascade": cascade}[vcfg.get("base", "naive")]

    def lucid(log, q, m, upto_round=None):
        return lucid_verify(base(log, q, m, upto_round), verify,
                            n_verify=vcfg.get("n_verify", 5), demotion=vcfg.get("demotion", 0.0))

    return {"naive": naive, "pbm": pbm, "cascade": cascade, "lucid": lucid}


def run_condition_closed(c: dict, roles: dict, condition: str, seed: int) -> list[MetricsRecord]:
    from evaluation.runner import _is_stub

    fb = dict(c["feedback"])
    k = fb["k"]
    k_metric = c.get("metrics_k", k)
    memset = load_component(roles["memories"])(seed=seed, **c.get("memories", {}))
    oracle = load_component(roles["oracle"])(memset, seed=seed)
    if not (np.array_equal(memset.query_ids(), oracle.query_ids)
            and np.array_equal(memset.memory_ids(), oracle.memory_ids)):
        raise ValueError("closed loop needs the memory set and oracle in the same id order")

    loop_cfg = c["loop"]
    run_loop = load_component(loop_cfg.get("run", "retrieval.loop:run_loop"))
    make_retriever = load_component(loop_cfg.get("retriever", "retrieval.retrievers:CosineRetriever"))
    sg = c.get("self_grading", {})
    grade = (partial(inject_self_grading, seed=seed, **sg)
             if any(sg.get(x, 0) for x in ("leniency", "harshness")) else None)

    from retrieval.exposure import pbm_gamma
    gamma = pbm_gamma(k, fb.get("eta", 1.0))
    vcfg = c.get("verifier", {})
    verify = oracle_verifier(oracle, noise=vcfg.get("noise", 0.1), seed=seed)
    est = _estimators(c, roles, oracle, gamma, verify)

    # Every ranking setting of run_loop comes from the config, so a change of
    # run_loop's defaults on main cannot silently change a result (D-072).
    settings = {key: v for key, v in loop_cfg.items() if key not in ("run", "retriever")}
    check_loop_settings(run_loop, settings)
    loop_kwargs = dict(n_rounds=fb["n_rounds"], k=k, exposure_model=fb.get("exposure_model", "pbm"),
                       eta=fb.get("eta", 1.0), swap_prob=fb.get("swap_prob", 0.1),
                       grade=grade, seed=seed, **settings)
    ranking = ranking_settings(run_loop, settings)
    prior = prior_for(make_retriever(), memset)  # the same prior run_loop builds
    q_ids, m_ids = memset.query_ids(), memset.memory_ids()

    base_stub = (any(_is_stub(roles[r]) for r in ("memories", "oracle"))
                 or _is_stub(loop_cfg.get("retriever", "")) or "stub" in {memset.source, oracle.source})
    learner_role = {"naive": roles["learner_naive"], "pbm": roles["learner_pbm"]}
    checkpoints = c.get("checkpoints", [fb["n_rounds"] - 1])
    tag = f"{c['name']}:{condition}"
    records = []

    for method in c["methods"]:
        if method == "oracle":
            for r in checkpoints:
                e = EstimatedUtility("oracle", oracle.query_ids, oracle.memory_ids,
                                     oracle.utility.astype(float),
                                     np.ones(oracle.utility.shape, dtype=np.int64), int(r),
                                     source=oracle.source)
                rec = compute_metrics(e, oracle, k=k_metric, seed=seed, config=tag)
                rec.source = "stub" if base_stub else rec.source
                records.append(rec)
            continue
        if method not in LOOP_METHODS:
            raise ValueError(f"unknown closed-loop method {method!r}")
        learner = None if method == "naive_fixed" else partial(est[method])
        log = run_loop(memset, oracle, make_retriever(), learner=learner, **loop_kwargs)
        for r in checkpoints:
            # The learner's estimate after round r (what the loop used for round r+1) ...
            e = est["naive" if method == "naive_fixed" else method](log, q_ids, m_ids,
                                                                     upto_round=int(r))
            # ... and the DEPLOYED policy it produced: the ranking shown in round r+1
            # before exploration and swaps (D-073). naive_fixed shows the frozen prior.
            policy = deployed_policy(method, prior, None if method == "naive_fixed" else e,
                                     ranking, q_ids, m_ids, int(r), source=e.source)
            rec = compute_metrics(policy, oracle, k=k_metric, seed=seed, log=log, config=tag)
            post = compute_metrics(e, oracle, k=k_metric, seed=seed, log=log, config=tag)
            for name in ("ndcg@k", "kendall_tau", "custom:kendall_tau_shown"):
                if name in post.values:  # the learner's raw estimate, a post-hoc inference
                    rec.values["custom:estimate_" + name.replace("custom:", "")] = post.values[name]
            rec.round = int(r)
            # Provenance from what was actually used (review of #18):
            stand_in = (method == "lucid"  # oracle-assisted verifier: always a stand-in
                        or (method in learner_role and _is_stub(learner_role[method])))
            stub = (base_stub or stand_in or "stub" in {log.source, e.source, policy.source})
            rec.source = "stub" if stub else "real"
            records.append(rec)
    return records
