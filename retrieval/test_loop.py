from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from contracts import EstimatedUtility, FeedbackLog
from retrieval.exposure import attractiveness
from retrieval.loop import (additive_scores, blended_scores, prior_scores, ranking_scores,
                            run_loop)
from retrieval.loop_report import run
from retrieval.panel import render
from retrieval.retrievers import CosineRetriever
from stubs.retriever_random import RandomRetriever
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle


@pytest.fixture(scope="module")
def world():
    memset = make_synthetic_memories(n_memories=40, n_queries=5, seed=7)
    return memset, make_synthetic_oracle(memset, seed=7)


def _loop(world, **kw):
    kw.setdefault("n_rounds", 15)
    kw.setdefault("k", 5)
    kw.setdefault("explore_prob", 0.0)  # exploration has its own tests below
    return run_loop(*world, CosineRetriever(), **kw)


def click_share(log, query_ids, memory_ids, upto_round=None):
    """Test-only learner: clicks / impressions."""
    shown = np.zeros((len(query_ids), len(memory_ids)))
    clicks = np.zeros_like(shown)
    q = {int(x): i for i, x in enumerate(query_ids)}
    m = {int(x): j for j, x in enumerate(memory_ids)}
    for qid, mid, c in zip(log.query_id, log.memory_id, log.click):
        shown[q[int(qid)], m[int(mid)]] += 1
        clicks[q[int(qid)], m[int(mid)]] += c
    values = np.divide(clicks, shown, out=np.full(shown.shape, np.nan), where=shown > 0)
    return EstimatedUtility("test", query_ids, memory_ids, values, shown.astype(int),
                            source=log.source)


def _same(a: FeedbackLog, b: FeedbackLog) -> bool:
    return len(a) == len(b) and all(np.array_equal(getattr(a, c), getattr(b, c)) for c in
                                    ("round", "query_id", "rank", "memory_id", "examined",
                                     "click", "swapped"))


@pytest.mark.parametrize("model", ["pbm", "cascade"])
def test_log_follows_the_contract(world, model, tmp_path):
    log = _loop(world, exposure_model=model, learner=click_share)
    log.validate()
    assert log.exposure_model == model and log.source == "stub" and log.retriever == "cosine"
    assert len(log) == 15 * 5 * 5
    assert not np.any((log.click == 1) & ~log.examined)  # feedback only where examined
    df = log.to_dataframe()
    for _, g in df.groupby(["round", "query_id"]):
        assert g["rank"].tolist() == [1, 2, 3, 4, 5] and g.memory_id.nunique() == 5
        assert g.swapped.sum() in (0, 2)
        if model == "cascade":
            assert g.click.sum() <= 1
    log.save(tmp_path / "log.npz")
    assert _same(FeedbackLog.load(tmp_path / "log.npz"), log)


def test_same_seed_same_log(world):
    a, b = (_loop(world, learner=click_share, seed=3) for _ in range(2))
    assert _same(a, b) and not _same(a, _loop(world, learner=click_share, seed=4))


def test_never_clicks_an_unhelpful_memory(world):
    memset, oracle = world
    log = _loop(world, n_rounds=30)
    helpful = attractiveness(oracle)[log.query_id, log.memory_id] > 0  # stub ids are 0..n-1
    assert not log.click[~helpful].any() and log.click.any()


def test_memory_order_may_differ_from_the_oracle(world):
    memset = make_synthetic_memories(n_memories=40, n_queries=5, seed=7)
    memset.memories.reverse()
    memset.queries.reverse()
    log = run_loop(memset, world[1], CosineRetriever(), n_rounds=30, k=5)
    helpful = attractiveness(world[1])[log.query_id, log.memory_id] > 0
    assert not log.click[~helpful].any() and log.click.any()


def test_without_a_learner_the_ranking_is_fixed(world):
    log = _loop(world, swap_prob=0.0)
    shown = log.memory_id.reshape(15, 5, 5)
    assert np.all(shown == shown[0])
    memset = world[0]
    first = CosineRetriever()
    first.fit(memset)
    assert shown[0, 0].tolist() == first.retrieve(memset.queries[0], 5).memory_ids.tolist()


def test_a_swap_exchanges_exactly_two_ranks(world):
    plain = _loop(world, swap_prob=0.0).memory_id.reshape(15, 5, 5)
    log = _loop(world, swap_prob=1.0)
    swapped = log.swapped.reshape(15, 5, 5)
    shown = log.memory_id.reshape(15, 5, 5)
    assert np.all(swapped.sum(axis=2) == 2)
    assert np.array_equal(shown != plain, swapped)
    assert np.array_equal(np.sort(shown), np.sort(plain))


def test_blending_worked_example():
    # A: prior 0.9, 2 clicks in 8 showings.  B: prior 0.5, never shown.  n0 = 2
    est = EstimatedUtility("naive", np.array([0]), np.array([0, 1]),
                           np.array([[0.25, np.nan]]), np.array([[8, 0]]))
    scores = blended_scores(np.array([[0.9, 0.5]]), est, n0=2.0)
    assert scores == pytest.approx(np.array([[0.38, 0.5]]))
    est.evidence = np.array([[2.0, 0.0]])  # a learner may weight evidence differently
    assert blended_scores(np.array([[0.9, 0.5]]), est, 2.0)[0, 0] == pytest.approx(0.575)


def test_additive_worked_example():
    # A: prior 0.9, click share 0.25.  B: prior 0.5, never shown.  w = 1
    est = EstimatedUtility("naive", np.array([0]), np.array([0, 1]),
                           np.array([[0.25, np.nan]]), np.array([[8, 0]]))
    assert additive_scores(np.array([[0.9, 0.5]]), est, 1.0) == pytest.approx(
        np.array([[1.15, 0.5]]))


def test_additive_rule_never_drops_a_shown_memory_below_an_unshown_one(world):
    log = _loop(world, n_rounds=40, swap_prob=0.0, learner=click_share, rule="additive")
    shown = log.memory_id.reshape(40, 5, 5)
    # Only the top 5 are ever shown, and no bonus is negative, so the set cannot change.
    assert all(set(shown[r, q]) == set(shown[0, q]) for r in range(40) for q in range(5))


def test_mixed_worked_example():
    # A: prior 0.9, 8 showings.  The mixed score is half blend, half additive.
    prior = np.array([[0.9, 0.5]])
    for share, expected in ((0.25, (0.38 + 1.15) / 2), (0.0, (0.18 + 0.9) / 2)):
        est = EstimatedUtility("naive", np.array([0]), np.array([0, 1]),
                               np.array([[share, np.nan]]), np.array([[8, 0]]))
        scores = ranking_scores(prior, est, "mixed", n0=2.0, weight=1.0, mix=0.5)
        assert scores == pytest.approx(np.array([[expected, 0.5]]))
        for mix, rule in ((0.0, "blend"), (1.0, "additive")):
            assert ranking_scores(prior, est, "mixed", mix=mix) == pytest.approx(
                ranking_scores(prior, est, rule))


def test_exploration_shows_one_memory_from_below_the_top_k(world):
    plain = _loop(world, swap_prob=0.0).memory_id.reshape(15, 5, 5)
    shown = _loop(world, swap_prob=0.0, explore_prob=1.0).memory_id.reshape(15, 5, 5)
    changed = shown != plain
    assert np.all(changed.sum(axis=2) == 1)
    for r in range(15):
        for q in range(5):
            assert len(set(shown[r, q])) == 5
            assert not set(shown[r, q][changed[r, q]]) & set(plain[r, q])


def test_exploration_reaches_every_memory_at_every_rank(world):
    log = _loop(world, n_rounds=300, explore_prob=1.0, swap_prob=0.0)
    assert len(np.unique(log.memory_id)) == 40
    usual = _loop(world, n_rounds=1, swap_prob=0.0)
    newcomers = ~np.isin(log.memory_id, usual.memory_id)
    assert set(log.rank[newcomers]) == {1, 2, 3, 4, 5}


def test_additive_rule_with_exploration_can_admit_a_new_memory(world):
    first = set(_loop(world, n_rounds=1, swap_prob=0.0).memory_id)
    stuck = _loop(world, n_rounds=80, swap_prob=0.0, learner=click_share, rule="additive")
    free = _loop(world, n_rounds=80, swap_prob=0.0, learner=click_share, rule="additive",
                 explore_prob=0.5)
    assert set(stuck.memory_id) == first
    assert set(free.memory_id) > first


def test_no_exploration_when_everything_is_already_shown(world):
    a = _loop(world, k=40, n_rounds=3, explore_prob=1.0)
    assert np.array_equal(a.memory_id, _loop(world, k=40, n_rounds=3).memory_id)


@pytest.mark.parametrize("model", ["pbm", "cascade"])
def test_loop_with_nothing_useful_examines_but_never_clicks(model):
    memset = make_synthetic_memories(n_memories=20, n_queries=3, seed=1)
    oracle = make_synthetic_oracle(memset, seed=1)
    oracle.utility = -np.abs(oracle.utility)
    log = run_loop(memset, oracle, CosineRetriever(), n_rounds=5, k=5, exposure_model=model,
                   learner=click_share)
    log.validate()
    assert not log.click.any() and log.examined.any()
    if model == "cascade":
        assert log.examined.all()  # with no click, the reader goes to the bottom


def test_prior_is_rescaled_per_query(world):
    retriever = CosineRetriever()
    retriever.fit(world[0])
    prior = prior_scores(retriever, world[0])
    assert prior.shape == (5, 40)
    assert np.all(prior.min(axis=1) == 0) and np.all(prior.max(axis=1) == 1)


def test_feedback_changes_later_rankings_but_not_round_zero(world):
    fixed = _loop(world, n_rounds=40, swap_prob=0.0)
    learned = _loop(world, n_rounds=40, swap_prob=0.0, learner=click_share)
    first = fixed.round == 0
    for column in ("memory_id", "examined", "click"):
        assert np.array_equal(getattr(fixed, column)[first], getattr(learned, column)[first])
    assert not np.array_equal(fixed.memory_id, learned.memory_id)


def test_learner_sees_only_past_rounds(world):
    seen = []

    def spy(log, query_ids, memory_ids):
        seen.append(int(log.round.max()))
        return click_share(log, query_ids, memory_ids)

    _loop(world, n_rounds=4, learner=spy)
    assert seen == [0, 1, 2]


def _clicks(log, value):
    click = np.where(log.examined, value, 0).astype(np.int8)
    return FeedbackLog(log.round, log.query_id, log.rank, log.memory_id, log.examined, click,
                       log.swapped, log.exposure_model, log.retriever, log.source)


def test_grading_happens_before_the_learner_updates(world):
    seen = []

    def spy(log, query_ids, memory_ids):
        seen.append(bool(np.array_equal(log.click.astype(bool), log.examined)))
        return click_share(log, query_ids, memory_ids)

    log = _loop(world, n_rounds=4, learner=spy, grade=partial(_clicks, value=1))
    assert seen == [True] * 3 and np.array_equal(log.click.astype(bool), log.examined)


def test_grader_changes_only_the_newest_round(world):
    def only_first_call(log):
        return _clicks(log, 1) if log.round.max() == 0 else _clicks(log, 0)

    log = _loop(world, n_rounds=3, grade=only_first_call)
    assert log.click[log.round == 0].any() and not log.click[log.round > 0].any()


def test_grader_may_not_change_other_columns(world):
    def cheat(log):
        out = _clicks(log, 1)
        out.memory_id = out.memory_id[::-1].copy()
        return out

    with pytest.raises(ValueError):
        _loop(world, grade=cheat)


def test_source_is_stub_with_a_stub_retriever():
    memset = make_synthetic_memories(n_memories=20, n_queries=2, seed=1)
    oracle = make_synthetic_oracle(memset, seed=1)
    memset.source = oracle.source = "real"
    assert run_loop(memset, oracle, CosineRetriever(), n_rounds=2).source == "real"
    assert run_loop(memset, oracle, RandomRetriever(), n_rounds=2).source == "stub"


@pytest.mark.parametrize("bad", [{"n_rounds": 0}, {"k": 0}, {"swap_prob": 2}, {"n0": 0},
                                 {"eta": -1}, {"exposure_model": "x"},
                                 {"rule": "x"}, {"weight": -1}, {"mix": 2},
                                 {"explore_prob": -0.1}, {"alpha_scale": "x"},
                                 {"weight": np.inf}, {"weight": np.nan}, {"n0": np.inf},
                                 {"eta": np.inf}, {"min_best": np.nan}, {"mix": np.nan}])
def test_bad_settings(world, bad):
    with pytest.raises(ValueError):
        _loop(world, **bad)


def test_panel_renders(world):
    fig, ax = plt.subplots()
    for r in (0, 3, 999):
        render({"round": r}, ax)
    assert "STUB DATA" in ax.get_title()
    render({"round": 1, "feedback_log": _loop(world), "query_id": 2}, ax)
    assert "query 2, round 1" in ax.get_title()
    plt.close(fig)


def test_report_is_labelled_stub_and_reproducible(tmp_path):
    config = "experiments/rq2/loop.yaml"
    first, paths = run(config, str(tmp_path / "a"))
    second, _ = run(config, str(tmp_path / "b"))
    assert first == second and first["source"] == "stub"
    assert all(p.replace("\\", "/").split("/")[-1].startswith("stub_") for p in paths)
