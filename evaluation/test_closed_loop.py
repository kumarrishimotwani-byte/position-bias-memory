"""Member 4 step 9: closed-loop runner on Member 3's run_loop."""
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from evaluation.bias_injection import inject_self_grading
from evaluation.reference_learners import naive_learner
from evaluation.runner import run
from retrieval.loop import run_loop
from retrieval.retrievers import CosineRetriever
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle

CFG = "experiments/rq4/smoke_closed_loop.yaml"


def test_closed_loop_runs_and_is_labelled_stub(tmp_path):
    records, paths = run(CFG, out_dir=str(tmp_path))
    assert len(records) == 2 * 2 * 6  # conditions x checkpoints x methods (1 seed)
    assert {r.source for r in records} == {"stub"}
    assert all(Path(p).name.startswith("stub_") for p in paths)  # portable (review of #18)
    oracle = [r for r in records if r.method == "oracle"]
    assert all(r.values["ndcg@k"] == pytest.approx(1.0) for r in oracle)
    assert all("gini_retrieval" in r.values for r in records if r.method != "oracle")


def test_closed_loop_is_reproducible(tmp_path):
    a, _ = run(CFG, out_dir=str(tmp_path / "a"), plot=False)
    b, _ = run(CFG, out_dir=str(tmp_path / "b"), plot=False)
    assert [r.values for r in a] == [r.values for r in b]


def test_round_level_grading_changes_later_rankings():
    """The point of the closed loop: corrupted grades must change what is shown next."""
    ms = make_synthetic_memories(n_memories=60, n_queries=6, seed=2)
    o = make_synthetic_oracle(ms, seed=2)
    learner = lambda log, q, m: naive_learner(log, q, m)
    clean = run_loop(ms, o, CosineRetriever(), n_rounds=6, k=5, learner=learner, seed=0)
    graded = run_loop(ms, o, CosineRetriever(), n_rounds=6, k=5, learner=learner, seed=0,
                      grade=partial(inject_self_grading, leniency=0.6, seed=0))
    r0 = clean.round == 0
    assert np.array_equal(clean.memory_id[r0], graded.memory_id[r0])  # same start
    assert not np.array_equal(clean.memory_id[~r0], graded.memory_id[~r0])  # loop reacts


def test_loop_settings_are_passed_and_unknown_ones_rejected(tmp_path):
    """D-072: run_loop settings come from the config; a typo must fail loudly."""
    import yaml
    cfg = yaml.safe_load(open(CFG))
    cfg["loop"]["not_a_setting"] = 1
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="not_a_setting"):
        run(str(p), out_dir=str(tmp_path / "out"), plot=False)
    cfg["loop"].pop("not_a_setting")
    cfg["loop"]["rule"] = "mixed"  # a different, valid rule changes the result
    p.write_text(yaml.safe_dump(cfg))
    mixed, _ = run(str(p), out_dir=str(tmp_path / "m"), plot=False)
    blend, _ = run(CFG, out_dir=str(tmp_path / "b"), plot=False)
    assert [r.values for r in mixed] != [r.values for r in blend]


# ---- review of #18 ---------------------------------------------------------------
def _cfg_with(tmp_path, **roles):
    import yaml
    with open("experiments/components.yaml") as f:
        comps = yaml.safe_load(f)
    comps.update(roles)
    cp = tmp_path / "components.yaml"
    cp.write_text(yaml.safe_dump(comps))
    cfg = yaml.safe_load(open(CFG))
    cfg.update(components=str(cp), conditions={"clean": {}})
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def test_provenance_follows_the_actual_roles_and_objects(tmp_path):
    """Real-labelled inputs with Member 3's learners must not be forced to stub;
    the oracle-assisted LUCID baseline stays a stand-in."""
    cfg = _cfg_with(tmp_path, memories="evaluation.test_runner:real_memories",
                    oracle="evaluation.test_runner:real_oracle",
                    learner_naive="retrieval.learners:naive_learner",
                    learner_pbm="retrieval.learners:pbm_learner")
    recs, _ = run(cfg, out_dir=str(tmp_path / "out"), plot=False)
    by = {r.method: r.source for r in recs}
    assert by["naive"] == by["pbm"] == by["cascade"] == by["naive_fixed"] == "real"
    assert by["lucid"] == "stub"
    stand_in, _ = run(CFG, out_dir=str(tmp_path / "s"), plot=False)  # reference learners
    assert {r.source for r in stand_in} == {"stub"}


def test_reported_ndcg_scores_the_deployed_policy(tmp_path):
    """ndcg@k is the loop's ranking_scores ordering; the raw estimate is custom:estimate_*."""
    import yaml

    from contracts import EstimatedUtility
    from evaluation.metrics import mean_ndcg
    from retrieval.learners import naive_learner as m3_naive
    from retrieval.loop import prior_scores, ranking_scores, run_loop

    cfg = _cfg_with(tmp_path, learner_naive="retrieval.learners:naive_learner")
    c = yaml.safe_load(open(cfg))
    c["methods"] = ["naive", "naive_fixed"]
    p = tmp_path / "two.yaml"
    p.write_text(yaml.safe_dump(c))
    recs, _ = run(str(p), out_dir=str(tmp_path / "o"), plot=False)
    last = max(c["checkpoints"])
    got = {r.method: r for r in recs if r.round == last}

    ms = make_synthetic_memories(**c["memories"], seed=0)
    o = make_synthetic_oracle(ms, seed=0)
    settings = {k: v for k, v in c["loop"].items() if k not in ("run", "retriever")}
    fb = c["feedback"]
    log = run_loop(ms, o, CosineRetriever(), n_rounds=fb["n_rounds"], k=fb["k"], eta=fb["eta"],
                   swap_prob=fb["swap_prob"], seed=0, learner=lambda l, q, m: m3_naive(l, q, m),
                   **settings)
    est = m3_naive(log, ms.query_ids(), ms.memory_ids(), upto_round=last)
    r = CosineRetriever()
    r.fit(ms)
    prior = prior_scores(r, ms)
    as_est = lambda v: EstimatedUtility("x", o.query_ids, o.memory_ids, v,
                                        np.ones(v.shape, dtype=np.int64), last, source="stub")
    policy = ranking_scores(prior, est, rule=settings["rule"], n0=settings["n0"])
    k = c["metrics_k"]
    assert got["naive"].values["ndcg@k"] == pytest.approx(mean_ndcg(as_est(policy), o, k))
    assert got["naive"].values["custom:estimate_ndcg@k"] == pytest.approx(mean_ndcg(est, o, k))
    assert got["naive_fixed"].values["ndcg@k"] == pytest.approx(mean_ndcg(as_est(prior), o, k))
