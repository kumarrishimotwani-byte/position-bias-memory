"""Every stub must produce valid contract objects. Run: python -m pytest -q"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from contracts import (EstimatedUtility, FeedbackLog, MetricsRecord, OracleUtility, Ranking,
                       Retriever, load_components, load_episodes, save_episodes,
                       load_records, save_records)
from stubs.metrics import compute_metrics
from stubs.prediction_error import prediction_error
from stubs.retriever_random import RandomRetriever
from stubs.scorer_random import score
from stubs.synthetic_feedback import make_synthetic_feedback
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle
from stubs.toy_episodes import make_toy_episodes
from stubs import panel_metrics, panel_prediction, panel_ranking


@pytest.fixture(scope="module")
def memset():
    return make_synthetic_memories(n_memories=60, n_queries=8, seed=1)


@pytest.fixture(scope="module")
def oracle(memset):
    return make_synthetic_oracle(memset, seed=1)


def test_episodes_valid_and_roundtrip(tmp_path):
    eps = make_toy_episodes(n_episodes=5, length=12, seed=1)
    for e in eps:
        e.validate()
        assert e.source == "stub"
    save_episodes(eps, tmp_path / "eps.npz")
    back = load_episodes(tmp_path / "eps.npz")
    assert len(back) == 5 and np.allclose(back[3].states, eps[3].states)


def test_scorer():
    s = score(rollout=None, seed=1)
    assert set(s) >= {"goal_reached", "hazard_hits"}


def test_memories_valid(memset):
    memset.validate()
    assert memset.source == "stub"


def test_oracle_valid_and_roundtrip(oracle, memset, tmp_path):
    oracle.validate()
    assert oracle.utility.shape == (8, 60)
    q = int(oracle.query_ids[0])
    best = oracle.ideal_ranking(q, k=3)
    assert oracle.value(q, int(best[0])) == oracle.row(q).max()
    oracle.save(tmp_path / "o.npz")
    assert np.allclose(OracleUtility.load(tmp_path / "o.npz").utility, oracle.utility)


def test_random_retriever(memset):
    r = RandomRetriever(seed=1)
    assert isinstance(r, Retriever)
    r.fit(memset)
    rk = r.retrieve(memset.queries[0], k=10)
    rk.validate()
    assert len(rk.memory_ids) == 10


def test_ranking_rejects_unsorted_scores():
    with pytest.raises(ValueError):
        Ranking(0, np.array([1, 2]), np.array([0.1, 0.9]), "bad").validate()


@pytest.mark.parametrize("model", ["pbm", "cascade"])
def test_feedback_log(oracle, model, tmp_path):
    log = make_synthetic_feedback(oracle, n_rounds=20, k=6, exposure_model=model, seed=1)
    log.validate()
    assert np.all(log.examined[log.click == 1])  # feedback only where examined
    if model == "pbm":  # rank 1 is examined more often than rank 6
        assert log.examined[log.rank == 1].mean() > log.examined[log.rank == 6].mean()
    if model == "cascade":  # at most one click per (round, query); nothing examined after it
        df = log.to_dataframe()
        for _, g in df.groupby(["round", "query_id"]):
            assert g.click.sum() <= 1
            if g.click.sum() == 1:
                assert not g[g["rank"] > g[g.click == 1]["rank"].iloc[0]].examined.any()
    log.save(tmp_path / "f.npz")
    assert len(FeedbackLog.load(tmp_path / "f.npz")) == len(log)


def test_feedback_rejects_click_without_examination():
    z = np.zeros(1, dtype=np.int64)
    bad = FeedbackLog(z, z, z + 1, z, np.array([False]), np.array([1], np.int8),
                      np.array([False]), source="stub")
    with pytest.raises(ValueError):
        bad.validate()


def test_estimated_utility_and_metrics_stub(oracle, tmp_path):
    vals = np.full(oracle.utility.shape, np.nan)
    vals[:, :5] = oracle.utility[:, :5]
    est = EstimatedUtility("naive", oracle.query_ids, oracle.memory_ids, vals,
                           np.ones(vals.shape, dtype=int), round=3, source="stub")
    est.validate()
    assert est.ranking_for(int(oracle.query_ids[0]), k=5).tolist() == \
        oracle.memory_ids[np.argsort(-oracle.utility[0, :5])].tolist()
    rec = compute_metrics(est, oracle, k=5)
    rec.validate()
    save_records([rec], tmp_path / "m.csv")
    assert load_records(tmp_path / "m.csv")[0].values == pytest.approx(rec.values)


def test_metrics_rejects_out_of_range():
    with pytest.raises(ValueError):
        MetricsRecord("x", 0, 10, {"ndcg@k": 1.5}).validate()


def test_prediction_error_stub(memset, oracle):
    q = memset.queries[0]
    ideal = Ranking(q.query_id, oracle.ideal_ranking(q.query_id, 5), np.linspace(1, 0, 5), "oracle")
    worst_ids = oracle.memory_ids[np.argsort(oracle.row(q.query_id))[:5]]
    worst = Ranking(q.query_id, worst_ids, np.linspace(1, 0, 5), "worst")
    assert prediction_error(q, ideal, 5, oracle) <= prediction_error(q, worst, 5, oracle)


@pytest.mark.parametrize("panel", [panel_prediction, panel_ranking, panel_metrics])
def test_panels_render(panel):
    fig, ax = plt.subplots()
    for r in range(3):
        panel.render({"round": r}, ax)
    plt.close(fig)


def test_components_yaml_loads():
    """Every role loads. The retriever role may be any class obeying the Retriever
    contract, so swapping the stub for a real retriever does not fail this test."""
    comps = load_components("experiments/components.yaml")
    retriever = comps["retriever"]()
    assert isinstance(retriever, Retriever)
    ms = make_synthetic_memories(n_memories=20, n_queries=2, seed=0)
    retriever.fit(ms)
    retriever.retrieve(ms.queries[0], k=5).validate()


def test_feedback_k1_with_swaps(oracle):
    """Regression (PR #1 review): k=1 with swaps enabled must not crash."""
    log = make_synthetic_feedback(oracle, n_rounds=5, k=1, swap_prob=1.0, seed=0)
    log.validate()
    assert len(log) == 5 * len(oracle.query_ids)  # one impression per query per round
    assert np.all(log.rank == 1) and not log.swapped.any()


def test_stub_random_streams_are_independent():
    """Regression: oracle noise and the feedback ranker must not share a stream.

    With the same seed, an unsalted default_rng(seed) in both stubs made a
    'random' ranker (huge rank_noise) pick exactly the memories with the
    largest oracle noise, so every shown memory looked useful.
    """
    ms = make_synthetic_memories(n_memories=80, n_queries=10, seed=0)
    o = make_synthetic_oracle(ms, seed=0)
    log = make_synthetic_feedback(o, n_rounds=1, k=20, rank_noise=1e4, swap_prob=0.0, seed=0)
    shown_u = np.array([o.value(int(q), int(m)) for q, m in zip(log.query_id, log.memory_id)])
    assert np.mean(shown_u <= 0) > 0.1  # about 30% of all utilities are <= 0
