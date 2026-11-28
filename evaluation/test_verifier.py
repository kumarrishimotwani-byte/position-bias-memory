"""Member 4 step 5: the verifier demotes only memories that fail the check."""
import numpy as np
import pytest

from contracts import EstimatedUtility
from evaluation.bias_injection import inject_self_grading
from evaluation.metrics import mean_ndcg
from evaluation.reference_learners import naive_learner
from evaluation.verifier import lucid_verify, oracle_verifier
from stubs.synthetic_feedback import make_synthetic_feedback
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle


def test_demotes_only_failed_top_memories():
    est = EstimatedUtility("naive", np.array([0]), np.array([1, 2, 3]),
                           np.array([[0.9, 0.8, 0.1]]), np.ones((1, 3), int), source="stub")
    out = lucid_verify(est, verify=lambda q, m: m != 1, n_verify=2)
    assert out.values[0].tolist() == [0.0, 0.8, 0.1]  # 1 failed; 3 was not checked
    assert out.method == "lucid"
    assert est.values[0, 0] == 0.9  # input untouched


def test_partial_demotion_and_nan_skipped():
    est = EstimatedUtility("naive", np.array([0]), np.array([1, 2]),
                           np.array([[0.6, np.nan]]), np.ones((1, 2), int), source="stub")
    out = lucid_verify(est, verify=lambda q, m: False, n_verify=2, demotion=0.5)
    assert out.values[0, 0] == pytest.approx(0.3) and np.isnan(out.values[0, 1])


def test_oracle_verifier_is_deterministic():
    ms = make_synthetic_memories(n_memories=20, n_queries=3, seed=6)
    v = oracle_verifier(make_synthetic_oracle(ms, seed=6), seed=1)
    assert [v(0, m) for m in range(20)] == [v(0, m) for m in range(20)]


def test_verifier_recovers_ranking_under_lenient_grading():
    ms = make_synthetic_memories(n_memories=80, n_queries=10, seed=7)
    o = make_synthetic_oracle(ms, seed=7)
    log = make_synthetic_feedback(o, n_rounds=100, k=10, rank_noise=1.0, seed=7)
    noisy = inject_self_grading(log, leniency=0.6, seed=7)
    naive = naive_learner(noisy, o.query_ids, o.memory_ids)
    lucid = lucid_verify(naive, oracle_verifier(o, noise=0.05, seed=7), n_verify=10)
    assert mean_ndcg(lucid, o, 5) > mean_ndcg(naive, o, 5)  # strict: it must catch something


def test_failed_check_never_raises_a_negative_score():
    """PR #7 review: with signed scores, demotion must not move a failed memory up."""
    est = EstimatedUtility("oracle", np.array([0]), np.array([1, 2]),
                           np.array([[-0.5, -1.0]]), np.ones((1, 2), int), source="stub")
    out = lucid_verify(est, verify=lambda q, m: m == 1, n_verify=2, demotion=0.0)
    assert out.values[0, 1] <= -1.0                 # failed memory did not rise
    assert out.ranking_for(0).tolist() == [1, 2]     # passing -0.5 stays above failed -1
    half = lucid_verify(est, verify=lambda q, m: False, n_verify=2, demotion=0.5)
    assert half.values[0].tolist() == [-0.75, -1.5]
