"""Member 4 step 2: metrics checked against hand-computed values."""
import numpy as np
import pytest

from contracts import EstimatedUtility, OracleUtility
from evaluation.metrics import (compute_metrics, dcg, gini, kendall_tau, mean_kendall_tau,
                                mean_ndcg, ndcg_at_k, retrieval_counts, share_examined,
                                zipf_exponent)
from stubs.synthetic_feedback import make_synthetic_feedback
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle

IDS = np.array([10, 11, 12, 13])
ROW = np.array([3.0, 2.0, 0.0, 1.0])  # oracle utility of memories 10..13


def test_dcg_by_hand():
    # 3/log2(2) + 2/log2(3) + 1/log2(4) = 3 + 1.26186 + 0.5
    assert dcg([3, 2, 1]) == pytest.approx(3 + 2 / np.log2(3) + 0.5)


def test_ndcg_perfect_and_worked_example():
    assert ndcg_at_k([10, 11, 13], ROW, IDS, 3) == pytest.approx(1.0)
    # ranking 13, 12, 10: gains 1, 0, 3 -> DCG = 1 + 0 + 3/2 = 2.5
    ideal = 3 + 2 / np.log2(3) + 0.5
    assert ndcg_at_k([13, 12, 10], ROW, IDS, 3) == pytest.approx(2.5 / ideal)


def test_ndcg_negative_utility_is_zero_gain_and_undefined_when_nothing_useful():
    assert ndcg_at_k([10, 11], np.array([1.0, -5.0]), np.array([10, 11]), 2) == pytest.approx(1.0)
    assert np.isnan(ndcg_at_k([10], np.array([-1.0, 0.0]), np.array([10, 11]), 1))


def test_kendall_tau_by_hand():
    assert kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert kendall_tau([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    # 4 items, 6 pairs; one swap of neighbours -> C=5, D=1 -> tau = 4/6
    assert kendall_tau([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(4 / 6)


def test_kendall_tau_b_matches_scipy_with_ties():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 4, 700), rng.integers(0, 5, 700)  # many ties, > one chunk
    assert kendall_tau(x, y) == pytest.approx(stats.kendalltau(x, y).statistic)


def test_gini_by_hand():
    assert gini([5, 5, 5, 5]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 8]) == pytest.approx(3 / 4)  # (n-1)/n
    assert gini([1, 2, 3]) == pytest.approx(2 * (1 + 4 + 9) / (3 * 6) - 4 / 3)


def test_zipf_exponent_recovers_power_law():
    counts = np.round(1e6 * np.arange(1, 50) ** -1.2)
    assert zipf_exponent(counts) == pytest.approx(1.2, abs=0.01)
    assert np.isnan(zipf_exponent([3, 3, 0]))


def _estimate(values, method="x"):
    o = OracleUtility(np.array([0]), IDS, ROW[None, :].astype(np.float32), source="stub")
    e = EstimatedUtility(method, o.query_ids, IDS, np.array([values], dtype=float),
                         np.ones((1, 4), dtype=int), source="stub")
    return e, o


def test_mean_metrics_on_oracle_copy_are_perfect():
    e, o = _estimate(ROW)
    assert mean_ndcg(e, o, 2) == pytest.approx(1.0)
    assert mean_kendall_tau(e, o) == pytest.approx(1.0)


def test_unseen_memories_rank_last():
    e, o = _estimate([np.nan, 2.0, np.nan, 1.0])  # 11 then 13, then 10 and 12 unseen
    assert e.ranking_for(0, 2).tolist() == [11, 13]
    assert mean_ndcg(e, o, 1) == pytest.approx(2 / 3)


def test_loop_metrics_and_bundle():
    ms = make_synthetic_memories(n_memories=50, n_queries=6, seed=2)
    o = make_synthetic_oracle(ms, seed=2)
    log = make_synthetic_feedback(o, n_rounds=10, k=5, seed=2)
    counts = retrieval_counts(log, o.memory_ids)
    assert counts.sum() == len(log)
    assert 0 < share_examined(log, 50) <= 30 / 50  # at most 6 queries x 5 ranks distinct
    e = EstimatedUtility("oracle", o.query_ids, o.memory_ids, o.utility.astype(float),
                         np.ones(o.utility.shape, dtype=int), source="stub")
    rec = compute_metrics(e, o, k=5, log=log)
    rec.validate()
    assert rec.source == "stub"
    assert rec.values["ndcg@k"] == pytest.approx(1.0)
    assert set(rec.values) >= {"gini_retrieval", "share_examined", "zipf_exponent"}


def test_tau_shown_only_uses_shown_memories():
    from evaluation.metrics import mean_kendall_tau_shown
    from contracts import FeedbackLog
    e, o = _estimate([3.0, 2.0, -9.0, 1.0])  # wrong only on memory 12
    z = np.zeros(3, dtype=np.int64)
    log = FeedbackLog(z, z, np.array([1, 2, 3]), np.array([10, 11, 13]), np.ones(3, bool),
                      np.zeros(3, np.int8), np.zeros(3, bool), source="stub")
    assert mean_kendall_tau_shown(e, o, log) == pytest.approx(1.0)  # 12 never shown

def test_checkpoint_metrics_ignore_later_rounds():
    """PR #6 review: a round-0 estimate must not be scored on the full log."""
    from contracts import FeedbackLog
    ids = np.array([0, 1])
    o = OracleUtility(np.array([0]), ids, np.array([[1.0, 0.5]], np.float32), source="stub")
    # round 0 examines memory 0, round 1 examines memory 1
    log = FeedbackLog(np.array([0, 1]), np.array([0, 0]), np.array([1, 1]), np.array([0, 1]),
                      np.array([True, True]), np.array([0, 0], np.int8),
                      np.array([False, False]), source="stub")
    est = EstimatedUtility("x", o.query_ids, ids, np.array([[1.0, np.nan]]),
                           np.ones((1, 2), int), round=0, source="stub")
    rec = compute_metrics(est, o, k=1, log=log)
    assert rec.values["share_examined"] == pytest.approx(0.5)
    assert rec.values["gini_retrieval"] == pytest.approx(0.5)
    est_all = EstimatedUtility("x", o.query_ids, ids, np.array([[1.0, 0.5]]),
                               np.ones((1, 2), int), round=-1, source="stub")
    assert compute_metrics(est_all, o, k=1, log=log).values["share_examined"] == pytest.approx(1.0)
