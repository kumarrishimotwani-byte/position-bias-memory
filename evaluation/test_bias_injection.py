"""Member 4 step 4: the self-grading injector changes only what it should."""
import numpy as np
import pytest

from evaluation.bias_injection import inject_self_grading
from stubs.synthetic_feedback import make_synthetic_feedback
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle


@pytest.fixture(scope="module")
def log():
    ms = make_synthetic_memories(n_memories=60, n_queries=8, seed=5)
    return make_synthetic_feedback(make_synthetic_oracle(ms, seed=5), n_rounds=80, k=8, seed=5)


def test_zero_noise_is_identity(log):
    out = inject_self_grading(log)
    assert np.array_equal(out.click, log.click)


def test_leniency_only_adds_clicks_on_examined_unhelpful_rows(log):
    out = inject_self_grading(log, leniency=0.4, seed=1)
    out.validate()
    changed = out.click != log.click
    assert changed.any()
    assert np.all(log.examined[changed]) and np.all(log.click[changed] == 0)
    target = log.examined & (log.click == 0)
    rates = [inject_self_grading(log, leniency=0.4, seed=s).click[target].mean() for s in range(10)]
    assert np.mean(rates) == pytest.approx(0.4, abs=0.02)  # averaged: one seed is noisy
    assert np.array_equal(out.click[~log.examined], log.click[~log.examined])  # stays 0


def test_harshness_only_removes_clicks(log):
    out = inject_self_grading(log, harshness=0.5, seed=1)
    changed = out.click != log.click
    assert np.all(log.click[changed] == 1)
    rates = [inject_self_grading(log, harshness=0.5, seed=s).click[log.click == 1].mean()
             for s in range(10)]
    assert np.mean(rates) == pytest.approx(0.5, abs=0.02)


def test_reinforce_inflates_frequent_memories_more(log):
    out = inject_self_grading(log, leniency=0.1, reinforce=1.0, seed=1)
    target = log.examined & (log.click == 0)
    flipped = (out.click == 1) & target
    late, early = target & (log.round >= 60), target & (log.round < 5)
    assert flipped[late].sum() / late.sum() > flipped[early].sum() / early.sum()


def test_rejects_bad_probabilities(log):
    with pytest.raises(ValueError):
        inject_self_grading(log, leniency=1.5)


def test_reinforced_leniency_is_bounded_on_long_logs():
    """D-029: the boost must not saturate to 'always helpful' as the log grows."""
    ms = make_synthetic_memories(n_memories=60, n_queries=8, seed=5)
    long_log = make_synthetic_feedback(make_synthetic_oracle(ms, seed=5), n_rounds=400, k=8,
                                       eta=0.0, seed=5)
    target = long_log.examined & (long_log.click == 0)
    late = target & (long_log.round >= 300)
    rates = [inject_self_grading(long_log, leniency=0.4, reinforce=1.0, seed=s).click[late].mean()
             for s in range(5)]
    assert np.mean(rates) <= 0.8 + 0.02  # never above leniency * (1 + reinforce)
    assert np.mean(rates) > 0.4          # but familiar memories are still inflated more
