import numpy as np
import pytest

from contracts import OracleUtility
from retrieval.exposure import (attractiveness, examination_probability, pbm_gamma,
                                simulate_session)

ALPHA = np.array([0.2, 0.8, 0.5])  # the worked example


def test_pbm_worked_example():
    exam = examination_probability(ALPHA, "pbm", eta=1.0)
    assert exam == pytest.approx([1, 1 / 2, 1 / 3])
    assert exam * ALPHA == pytest.approx([0.2, 0.4, 1 / 6])


def test_cascade_worked_example():
    exam = examination_probability(ALPHA, "cascade")
    assert exam == pytest.approx([1, 0.8, 0.16])
    assert exam * ALPHA == pytest.approx([0.2, 0.64, 0.08])


def test_eta_zero_removes_position_bias():
    assert pbm_gamma(5, eta=0.0).tolist() == [1] * 5


@pytest.mark.parametrize("model", ["pbm", "cascade"])
def test_simulation_agrees_with_the_exact_probabilities(model):
    rng = np.random.default_rng(0)
    runs = [simulate_session(ALPHA, model, rng) for _ in range(40000)]
    examined = np.mean([e for e, _ in runs], axis=0)
    clicked = np.mean([c for _, c in runs], axis=0)
    exact = examination_probability(ALPHA, model)
    assert examined == pytest.approx(exact, abs=0.01)
    assert clicked == pytest.approx(exact * ALPHA, abs=0.01)


def test_cascade_stops_at_the_first_click():
    rng = np.random.default_rng(1)
    for _ in range(500):
        examined, click = simulate_session(np.array([0.3] * 6), "cascade", rng)
        assert click.sum() <= 1
        seen = examined.sum()
        assert examined[:seen].all()  # an unbroken block from the top
        if click.any():
            assert seen == np.argmax(click) + 1
        else:
            assert seen == 6


@pytest.mark.parametrize("model", ["pbm", "cascade"])
def test_clicks_only_where_examined_and_only_if_attractive(model):
    rng = np.random.default_rng(2)
    alpha = np.array([0.0, 1.0, 0.0, 1.0])
    for _ in range(200):
        examined, click = simulate_session(alpha, model, rng)
        assert np.all(examined[click == 1]) and not click[alpha == 0].any()


def test_empty_ranking():
    examined, click = simulate_session(np.array([]), "cascade", np.random.default_rng(0))
    assert len(examined) == len(click) == 0
    assert len(examination_probability(np.array([]), "cascade")) == 0


def _oracle(utility):
    u = np.array(utility, np.float32)
    return OracleUtility(np.arange(u.shape[0]), np.arange(u.shape[1]), u, source="stub")


def test_attractiveness_is_scaled_within_each_query():
    oracle = _oracle([[-1.0, 0.0, 2.0], [1.0, 0.5, -3.0], [-1.0, 0.0, -2.0]])
    assert attractiveness(oracle) == pytest.approx(
        np.array([[0, 0, 1], [1, 0.5, 0], [0, 0, 0]]))  # no useful memory: no clicks


def test_attractiveness_over_the_whole_table():
    alpha = attractiveness(_oracle([[-1.0, 0.0, 2.0], [1.0, 0.5, -3.0]]), scale="table")
    assert alpha == pytest.approx(np.array([[0, 0, 1], [0.5, 0.25, 0]]))


def test_a_huge_value_in_one_query_does_not_silence_the_others():
    oracle = _oracle([[1000.0, 0.0], [0.2, 0.1]])
    assert attractiveness(oracle)[1] == pytest.approx([1, 0.5])
    assert attractiveness(oracle, scale="table")[1].max() < 0.001


def test_min_best_removes_queries_with_only_tiny_utility():
    oracle = _oracle([[1e-5, 0.0], [0.5, 0.1]])
    assert attractiveness(oracle)[0, 0] == 1
    assert attractiveness(oracle, min_best=0.02)[0].tolist() == [0, 0]


@pytest.mark.parametrize("kw", [{}, {"scale": "table"}, {"min_best": 5.0}])
def test_nothing_useful_gives_zero_attractiveness(kw):
    """Review of PR #13: a valid table with no useful memory must not stop the loop."""
    oracle = _oracle([[-0.2, 0.0], [-1.0, -3.0]])
    oracle.validate()
    assert attractiveness(oracle, **kw).tolist() == [[0, 0], [0, 0]]


def test_bad_arguments():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        simulate_session(ALPHA, "dbn", rng)
    for eta in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            pbm_gamma(3, eta=eta)
    for min_best in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            attractiveness(_oracle([[1.0]]), min_best=min_best)
