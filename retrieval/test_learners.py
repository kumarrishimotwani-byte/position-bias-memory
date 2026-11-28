from functools import partial

import numpy as np
import pytest

from contracts import FeedbackLog
from retrieval.exposure import attractiveness, pbm_gamma
from retrieval.learner_report import run
from retrieval.learners import (estimate_gamma, naive_learner, original_ranks, pbm_estimate,
                                pbm_learner)
from retrieval.loop import run_loop
from retrieval.retrievers import CosineRetriever
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle


def make_log(blocks):
    """blocks: (memory_id, rank, impressions, clicks, swapped). One row per impression."""
    cols = {c: [] for c in ("query_id", "rank", "memory_id", "click", "swapped")}
    for memory, rank, shown, clicks, swapped in blocks:
        cols["query_id"] += [0] * shown
        cols["rank"] += [rank] * shown
        cols["memory_id"] += [memory] * shown
        cols["click"] += [1] * clicks + [0] * (shown - clicks)
        cols["swapped"] += [swapped] * shown
    n = len(cols["rank"])
    arrays = {c: np.array(v) for c, v in cols.items()}
    arrays["click"] = arrays["click"].astype(np.int8)
    return FeedbackLog(round=np.arange(n), examined=arrays["click"].astype(bool),
                       source="stub", **arrays)


GRID = (np.array([0]), np.array([0, 1, 2]))


def test_naive_is_clicks_over_impressions():
    # A at rank 1: 45 / 100.  B (true 0.60) at rank 2: 30 / 100.  Memory 2 never shown.
    est = naive_learner(make_log([(0, 1, 100, 45, False), (1, 2, 100, 30, False)]), *GRID)
    est.validate()
    assert est.method == "naive" and est.counts.tolist() == [[100, 100, 0]]
    assert est.values[0, :2] == pytest.approx([0.45, 0.30]) and np.isnan(est.values[0, 2])
    assert est.ranking_for(0).tolist() == [0, 1, 2]  # naive puts the worse memory first


def test_pbm_reverses_the_naive_mistake():
    log = make_log([(0, 1, 100, 45, False), (1, 2, 100, 30, False)])
    est = pbm_estimate(log, *GRID, gamma=[1.0, 0.5])
    assert est.values[0, :2] == pytest.approx([0.45, 0.60])
    assert est.ranking_for(0).tolist() == [1, 0, 2]


def test_pbm_reproduces_the_lecture_example():
    """CTR 0.40 at a rank examined with probability 0.80 gives 0.50."""
    est = pbm_estimate(make_log([(0, 2, 10, 4, False)]), *GRID, gamma=[1.0, 0.8])
    assert est.values[0, 0] == pytest.approx(0.40 / 0.80) == pytest.approx(0.50)


def test_pbm_over_two_ranks():
    log = make_log([(0, 1, 10, 6, False), (0, 2, 10, 3, False)])
    assert naive_learner(log, *GRID).values[0, 0] == pytest.approx(9 / 20)
    est = pbm_estimate(log, *GRID, gamma=[1.0, 0.5])
    assert est.values[0, 0] == pytest.approx(9 / 15)
    assert est.evidence[0, 0] == pytest.approx(15) and est.counts[0, 0] == 20


def swap_log(a_stay=(100, 60), a_moved=(40, 12), b_stay=(100, 30), b_moved=(40, 24)):
    """Two sessions' worth of rows: A lives at rank 1, B at rank 2; swaps exchange them."""
    stay, swapped = a_stay[0], a_moved[0]
    rows = []
    for s in range(stay + swapped):
        moved = s >= stay
        i = s - stay if moved else s
        for home, (kept, taken) in ((1, (a_stay, a_moved)), (2, (b_stay, b_moved))):
            n_click = (taken if moved else kept)[1]
            rows.append((s, 3 - home if moved else home, home - 1, int(i < n_click), moved))
    r, rank, mem, click, flag = (np.array(x) for x in zip(*rows))
    return FeedbackLog(r, np.zeros_like(r), rank, mem, click.astype(bool),
                       click.astype(np.int8), flag.astype(bool), source="stub")


def test_original_ranks():
    log = swap_log()
    assert np.array_equal(original_ranks(log), log.memory_id + 1)
    log.swapped[np.flatnonzero(log.swapped)[0]] = False
    with pytest.raises(ValueError):
        original_ranks(log)


def test_gamma_worked_example():
    # From rank 1: CTR 0.60 staying, 0.30 moved to rank 2 -> gamma_2 = 0.5.
    # From rank 2: CTR 0.30 staying, 0.60 moved to rank 1 -> the same 0.5.
    assert estimate_gamma(swap_log()) == pytest.approx([1.0, 0.5])
    # Gamma 0.8 with a CTR of 0.40 at rank 2 then corrects to 0.50.
    log = swap_log(a_stay=(100, 50), a_moved=(40, 16), b_stay=(100, 40), b_moved=(40, 20))
    est = pbm_learner(log, *GRID, min_swapped_sessions=1)
    assert est.gamma == pytest.approx([1.0, 0.8])
    stayed = FeedbackLog(**{c: getattr(log, c)[~log.swapped] for c in
                            ("round", "query_id", "rank", "memory_id", "examined", "click",
                             "swapped")}, source="stub")
    assert pbm_estimate(stayed, *GRID, est.gamma).values[0, 1] == pytest.approx(0.50)


def test_gamma_needs_enough_swaps():
    log = swap_log()  # 40 swapped sessions
    assert estimate_gamma(log, min_swapped_sessions=41).tolist() == [1, 1]
    assert estimate_gamma(log, min_swapped_sessions=40)[1] == pytest.approx(0.5)
    few = pbm_learner(log, *GRID, min_swapped_sessions=41)
    assert few.values == pytest.approx(naive_learner(log, *GRID).values, nan_ok=True)


def test_gamma_is_clipped():
    assert estimate_gamma(swap_log(a_moved=(40, 0), b_stay=(100, 0)), floor=0.05)[1] == 0.05
    flipped = swap_log(a_stay=(100, 20), a_moved=(40, 32), b_stay=(100, 40), b_moved=(40, 8))
    assert estimate_gamma(flipped)[1] == 1.0  # rank 2 looks better than rank 1


def test_a_rank_that_never_swaps_is_left_uncorrected():
    log = swap_log()
    extra = make_log([(2, 3, 50, 5, False)])
    joined = FeedbackLog(**{c: np.concatenate([getattr(log, c), getattr(extra, c)]) for c in
                            ("query_id", "rank", "memory_id", "examined", "click", "swapped")},
                         round=np.concatenate([log.round, extra.round + 1000]), source="stub")
    assert estimate_gamma(joined) == pytest.approx([1.0, 0.5, 1.0])


@pytest.fixture(scope="module")
def world():
    memset = make_synthetic_memories(n_memories=60, n_queries=20, seed=2)
    return memset, make_synthetic_oracle(memset, seed=2)


@pytest.fixture(scope="module")
def long_log(world):
    return run_loop(*world, CosineRetriever(), n_rounds=600, k=5, eta=1.0, swap_prob=0.5, seed=2)


def test_gamma_is_recovered_from_a_long_simulated_log(long_log):
    assert estimate_gamma(long_log) == pytest.approx(pbm_gamma(5), abs=0.03)


def test_pbm_recovers_attractiveness_better_than_naive(world, long_log):
    memset, oracle = world
    alpha = attractiveness(oracle)
    ids = memset.query_ids(), memset.memory_ids()
    errors = {}
    for learner in (naive_learner, pbm_learner):
        est = learner(long_log, *ids)
        often = est.counts >= 200
        errors[est.method] = np.mean(np.abs(est.values - alpha)[often])
    assert errors["pbm"] < 0.05 < errors["naive"]


@pytest.mark.parametrize("learner", [naive_learner, pbm_learner])
def test_learners_ignore_the_hidden_column(long_log, learner, world):
    ids = world[0].query_ids(), world[0].memory_ids()
    before = learner(long_log, *ids).values
    hidden = long_log.examined.copy()
    long_log.examined = ~hidden
    try:
        assert np.array_equal(learner(long_log, *ids).values, before, equal_nan=True)
    finally:
        long_log.examined = hidden


@pytest.mark.parametrize("learner", [naive_learner, pbm_learner])
def test_upto_round_and_grid_order(long_log, learner, world):
    q, m = world[0].query_ids(), world[0].memory_ids()
    early = learner(long_log, q, m, upto_round=9)
    assert early.round == 9 and early.counts.sum() == 10 * 20 * 5
    flipped = learner(long_log, q[::-1], m[::-1], upto_round=9)
    assert np.array_equal(flipped.values[::-1, ::-1], early.values, equal_nan=True)
    with pytest.raises(ValueError):
        learner(long_log, q, m[:3])


@pytest.mark.parametrize("model", ["pbm", "cascade"])
@pytest.mark.parametrize("learner", [naive_learner, pbm_learner,
                                     partial(pbm_learner, min_swapped_sessions=1)])
def test_learners_run_inside_the_loop(world, model, learner):
    log = run_loop(*world, CosineRetriever(), n_rounds=10, k=5, exposure_model=model,
                   learner=learner, seed=1)
    log.validate()
    est = learner(log, world[0].query_ids(), world[0].memory_ids())
    est.validate()
    assert np.all(est.values[~np.isnan(est.values)] >= 0)


def test_report_is_labelled_stub_and_reproducible(tmp_path):
    config = "experiments/rq2/learners.yaml"
    first, path = run(config, str(tmp_path / "a"))
    second, _ = run(config, str(tmp_path / "b"))
    assert first == second and first["source"] == "stub"
    assert path.replace("\\", "/").split("/")[-1].startswith("stub_")
