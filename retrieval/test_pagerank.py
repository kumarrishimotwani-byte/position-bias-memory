import numpy as np
import pytest

from contracts import Retriever
from retrieval.pagerank import PageRankRetriever, personalised_pagerank
from retrieval.retriever_report import run
from stubs.synthetic_memories import make_synthetic_memories

CHAIN = [[1], [2], [], []]  # A -> B -> C (sink); D isolated


def test_matches_hand_computed_chain():
    # r_B = 0.85 r_A, r_C = 0.85 r_B, r_D = 0, and the scores sum to 1
    r = personalised_pagerank(CHAIN, [1, 0, 0, 0], d=0.85)
    a = 1 / (1 + 0.85 + 0.85 ** 2)
    assert r == pytest.approx([a, 0.85 * a, 0.85 ** 2 * a, 0])
    assert r == pytest.approx([0.388727, 0.330418, 0.280855, 0], abs=1e-6)
    assert r[0] == pytest.approx(0.15 + 0.85 * r[2])  # the sink's score returns to the seed


def test_no_damping_means_only_jumps():
    assert personalised_pagerank(CHAIN, [1, 3, 0, 0], d=0.0) == pytest.approx([0.25, 0.75, 0, 0])


def test_matches_a_direct_linear_solve():
    rng = np.random.default_rng(0)
    links = [sorted(rng.choice(30, size=rng.integers(0, 5), replace=False).tolist())
             for _ in range(30)]
    v = rng.random(30)
    v /= v.sum()
    transition = np.array([np.bincount(x, minlength=30) / len(x) if x else v for x in links])
    exact = np.linalg.solve(np.eye(30) - 0.85 * transition.T, 0.15 * v)
    r = personalised_pagerank(links, v)
    assert r == pytest.approx(exact, abs=1e-9) and r.sum() == pytest.approx(1)


@pytest.mark.parametrize("v,d", [([0, 0, 0, 0], 0.85), ([1, -1, 1, 0], 0.85),
                                 ([1, 0], 0.85), ([1, 0, 0, 0], 1.0)])
def test_rejects_bad_input(v, d):
    with pytest.raises(ValueError):
        personalised_pagerank(CHAIN, v, d)


@pytest.fixture(scope="module")
def memset():
    return make_synthetic_memories(n_memories=60, n_queries=6, seed=5)


def test_graph_links(memset):
    r = PageRankRetriever(n_neighbours=4)
    r.fit(memset)
    similarity = r.matrix @ r.matrix.T
    for i, links in enumerate(r.links):
        assert i not in links and len(links) <= 4
        assert all(similarity[i, j] > 0 for j in links)


def test_retriever_contract(memset):
    r = PageRankRetriever()
    assert isinstance(r, Retriever)
    r.fit(memset)
    for q in memset.queries:
        out = r.retrieve(q, k=10)
        out.validate()
        assert len(out.memory_ids) == 10 and out.retriever == "pagerank"
        assert r.score_all(q).sum() == pytest.approx(1)
    again = PageRankRetriever()
    again.fit(memset)
    q = memset.queries[0]
    assert again.retrieve(q, 60).memory_ids.tolist() == r.retrieve(q, 60).memory_ids.tolist()


def test_query_unlike_every_memory_falls_back_to_uniform_jumps(memset):
    r = PageRankRetriever()
    r.fit(memset)
    q = make_synthetic_memories(n_memories=5, n_queries=1, seed=5).queries[0]
    q.embedding = np.zeros(16, np.float32)
    assert r.personalisation(q) == pytest.approx(np.full(60, 1 / 60))
    r.retrieve(q, 10).validate()


def test_report_includes_pagerank(tmp_path):
    summary, path = run("experiments/rq2/pagerank.yaml", str(tmp_path))
    assert summary["source"] == "stub" and "utility@10:pagerank" in summary["mean_over_seeds"]
    assert path.replace("\\", "/").split("/")[-1].startswith("stub_")
