"""Member 4 step 3: Cascade learner follows E(i+1) = E(i)(1 - C(i))."""
import numpy as np
import pytest

from contracts import FeedbackLog
from evaluation.cascade import cascade_examination, cascade_learner
from evaluation.metrics import kendall_tau
from evaluation.reference_learners import naive_learner, pbm_learner
from stubs.synthetic_feedback import make_synthetic_feedback, pbm_gamma
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle


def _log(rows):
    """rows: (round, query, rank, memory, click); examined filled in from Cascade."""
    a = np.array(rows, dtype=np.int64)
    return FeedbackLog(a[:, 0], a[:, 1], a[:, 2], a[:, 3], np.ones(len(a), bool),
                       a[:, 4].astype(np.int8), np.zeros(len(a), bool),
                       exposure_model="cascade", source="stub")


def test_lecture_rule_on_one_session():
    # clicks at ranks 1..5: 0, 0, 1, 0, 1 (a second click is ignored after the first)
    log = _log([(0, 0, i + 1, i, c) for i, c in enumerate([0, 0, 1, 0, 1])])
    assert cascade_examination(log).tolist() == [1, 1, 1, 0, 0]


def test_row_order_does_not_matter():
    rows = [(0, 0, 3, 2, 0), (1, 0, 1, 0, 1), (0, 0, 1, 0, 0), (1, 0, 2, 1, 0), (0, 0, 2, 1, 1)]
    E = cascade_examination(_log(rows))
    # session 0: clicks 0,1,0 by rank -> E 1,1,0 ; session 1: click at rank 1 -> E 1,0
    assert E.tolist() == [0, 1, 1, 0, 1]


def test_worked_example_cascade_vs_naive():
    # Memory A always at rank 1 with attractiveness 0.6, B always at rank 2 with 0.5.
    # Cascade: B is examined only when A is not clicked (40% of sessions).
    rng = np.random.default_rng(0)
    rows = []
    for r in range(20000):
        ca = int(rng.random() < 0.6)
        cb = int(ca == 0 and rng.random() < 0.5)
        rows += [(r, 0, 1, 0, ca), (r, 0, 2, 1, cb)]
    log = _log(rows)
    ids, q = np.array([0, 1]), np.array([0])
    casc = cascade_learner(log, q, ids).values[0]
    naive = naive_learner(log, q, ids).values[0]
    assert casc[0] == pytest.approx(0.6, abs=0.01)
    assert casc[1] == pytest.approx(0.5, abs=0.015)   # unbiased
    assert naive[1] == pytest.approx(0.4 * 0.5, abs=0.015)  # naive is biased down to 0.2


def _cascade_setup(rank_noise):
    ms = make_synthetic_memories(n_memories=80, n_queries=10, seed=3)
    o = make_synthetic_oracle(ms, seed=3)
    log = make_synthetic_feedback(o, n_rounds=300, k=10, exposure_model="cascade",
                                  rank_noise=rank_noise, swap_prob=0.0, seed=3)
    return o, cascade_learner(log, o.query_ids, o.memory_ids), \
        naive_learner(log, o.query_ids, o.memory_ids)


def test_cascade_estimates_true_attractiveness_better_than_naive():
    o, casc, naive = _cascade_setup(rank_noise=0.3)
    casc.validate()
    u = o.utility
    rel = (u - u.min()) / (u.max() - u.min())  # the stub's true click probability
    seen = ~np.isnan(casc.values)
    err_c = np.abs(casc.values[seen] - rel[seen]).mean()
    err_n = np.abs(naive.values[seen] - rel[seen]).mean()
    assert err_c < 0.5 * err_n


def test_cascade_ranks_better_when_logging_ranker_is_uninformative():
    # NOTE (reported in notes/m4/step-03.md): with a GOOD logging ranker, naive CTR
    # can score higher on tau, because its position penalty mirrors true relevance.
    o, casc, naive = _cascade_setup(rank_noise=100.0)  # ~random logging ranking
    taus = []
    for est in (casc, naive):
        t = []
        for i in range(len(o.query_ids)):
            seen = ~np.isnan(casc.values[i])
            t.append(kendall_tau(est.values[i][seen], o.utility[i][seen]))
        taus.append(np.nanmean(t))
    assert taus[0] > taus[1]


def test_upto_round_and_reference_pbm():
    ms = make_synthetic_memories(n_memories=40, n_queries=5, seed=4)
    o = make_synthetic_oracle(ms, seed=4)
    log = make_synthetic_feedback(o, n_rounds=30, k=5, seed=4)
    early = cascade_learner(log, o.query_ids, o.memory_ids, upto_round=4)
    assert early.round == 4 and early.counts.sum() <= cascade_learner(
        log, o.query_ids, o.memory_ids).counts.sum()
    pbm = pbm_learner(log, o.query_ids, o.memory_ids, pbm_gamma(5))
    pbm.validate()


def test_pbm_reference_reproduces_lecture_example():
    # A memory always at rank 2 with gamma(2) = 0.8 and observed CTR 0.40 -> 0.50
    rows = [(r, 0, 2, 7, int(r % 5 < 2)) for r in range(1000)]
    log = _log(rows)
    est = pbm_learner(log, np.array([0]), np.array([7]), gamma=np.array([1.0, 0.8]))
    assert est.values[0, 0] == pytest.approx(0.40 / 0.80)


def test_stand_in_learners_are_labelled_stub_even_on_real_logs():
    """PR #6 review: stand-ins must never emit source='real'."""
    a = np.array([[0, 0, 1, 0, 1], [0, 0, 2, 1, 0]], dtype=np.int64)
    real = FeedbackLog(a[:, 0], a[:, 1], a[:, 2], a[:, 3], np.ones(2, bool),
                       a[:, 4].astype(np.int8), np.zeros(2, bool), source="real")
    q, ids = np.array([0]), np.array([0, 1])
    assert naive_learner(real, q, ids).source == "stub"
    assert pbm_learner(real, q, ids, gamma=np.array([1.0, 0.5])).source == "stub"
    assert cascade_learner(real, q, ids).source == "real"  # the Cascade learner is the real one
