import numpy as np
import pytest

from contracts import Memory, MemorySet, Query, Retriever
from retrieval.bm25 import InvertedIndex
from retrieval.retriever_report import run
from retrieval.retrievers import BM25Retriever, CosineRetriever, HybridRetriever, min_max
from stubs.synthetic_memories import make_synthetic_memories

ALL = [BM25Retriever, CosineRetriever, HybridRetriever]

D1 = "sand haz sand haz".split()
D2 = "sand safe".split()
D3 = "plain safe plain safe plain safe".split()
QUERY = ["sand", "haz"]


def test_inverted_index_postings():
    index = InvertedIndex([D1, D2, D3])
    assert index.postings["sand"] == [(0, 2), (1, 1)]
    assert index.postings["haz"] == [(0, 2)]
    assert index.df("sand") == 2 and index.df("ice") == 0
    assert index.avg_length == 4


def test_bm25_matches_hand_computed_example():
    # N = 3, avgdl = 12 / 3 = 4, k1 = 1.2, b = 0.75
    index = InvertedIndex([D1, D2, D3])
    assert index.idf("sand") == pytest.approx(np.log(1 + 1.5 / 2.5))  # 0.4700
    assert index.idf("haz") == pytest.approx(np.log(1 + 2.5 / 1.5))   # 0.9808
    # D1: length 4, factor 2 * 2.2 / (2 + 1.2) = 1.375 for both terms
    # D2: length 2, factor 1 * 2.2 / (1 + 0.75) = 1.257143 for "sand"
    scores = index.bm25(QUERY)
    assert scores[0] == pytest.approx((0.470004 + 0.980829) * 1.375, abs=1e-5)  # 1.9949
    assert scores[1] == pytest.approx(0.470004 * 2.2 / 1.75, abs=1e-5)          # 0.5909
    assert scores[2] == 0


def test_a_very_common_term_never_lowers_a_score():
    index = InvertedIndex([D1, D2, D2, D2])  # "sand" is in every document
    assert index.idf("sand") == pytest.approx(np.log(1 + 0.5 / 4.5)) and index.idf("sand") > 0
    assert np.all(index.bm25(["sand"]) > 0)


def test_bm25_counts_each_query_term_once_and_skips_unknown():
    index = InvertedIndex([D1, D2, D3])
    assert index.bm25(["haz", "haz", "ice"]).tolist() == index.bm25(["haz"]).tolist()
    assert not index.bm25([]).any()


def _memset(embeddings, query_embedding):
    memories = [Memory(i, i, 0, 0, np.full((3, 2), i % 2, np.float32),
                       np.zeros((2, 1), np.float32), np.asarray(e, np.float32))
                for i, e in enumerate(embeddings)]
    query = Query(0, 0, 0, 0, np.zeros(2, np.float32), np.zeros(1, np.float32),
                  np.asarray(query_embedding, np.float32), np.zeros(2, np.float32))
    return MemorySet(memories, [query], embed_dim=2, source="stub")


def test_cosine_example():
    ms = _memset([(3, 4), (1, 0), (0, 0), (-2, 0)], (1, 0))
    r = CosineRetriever()
    r.fit(ms)
    out = r.retrieve(ms.queries[0], k=4)
    assert out.memory_ids.tolist() == [1, 0, 2, 3]
    assert out.scores == pytest.approx([1.0, 0.6, 0.0, -1.0])


def test_ties_go_to_the_smaller_memory_id():
    ms = _memset([(1, 0)] * 5, (1, 0))
    ms.memories.reverse()  # storage order must not matter
    r = CosineRetriever()
    r.fit(ms)
    assert r.retrieve(ms.queries[0], k=3).memory_ids.tolist() == [0, 1, 2]


@pytest.fixture(scope="module")
def memset():
    return make_synthetic_memories(n_memories=50, n_queries=6, seed=3)


@pytest.mark.parametrize("cls", ALL)
def test_retriever_contract(cls, memset):
    r = cls()
    assert isinstance(r, Retriever)
    r.fit(memset)
    for q in memset.queries:
        out = r.retrieve(q, k=10)
        out.validate()
        assert out.query_id == q.query_id and out.retriever == r.name
        assert len(out.memory_ids) == 10
        assert set(out.memory_ids.tolist()) <= set(memset.memory_ids().tolist())
        assert np.all(np.isfinite(out.scores))
    full = r.retrieve(memset.queries[0], k=999)
    assert len(full.memory_ids) == 50  # k beyond the store returns everything
    assert len(r.retrieve(memset.queries[0], k=0).memory_ids) == 0
    again = cls()
    again.fit(memset)
    assert again.retrieve(memset.queries[0], k=999).memory_ids.tolist() == full.memory_ids.tolist()


@pytest.mark.parametrize("cls", ALL)
def test_retriever_rejects_misuse(cls, memset):
    with pytest.raises(RuntimeError):
        cls().retrieve(memset.queries[0], k=5)
    with pytest.raises(ValueError):
        cls().fit(MemorySet([], [], embed_dim=16))
    r = cls()
    r.fit(memset)
    with pytest.raises(ValueError):
        r.retrieve(memset.queries[0], k=-1)


@pytest.mark.parametrize("cls", ALL)
def test_target_next_state_is_never_read(cls):
    ms = make_synthetic_memories(n_memories=30, n_queries=1, seed=4)
    r = cls()
    r.fit(ms)
    before = r.retrieve(ms.queries[0], k=30)
    ms.queries[0].target_next_state = np.full(4, np.nan, np.float32)
    assert r.retrieve(ms.queries[0], k=30).memory_ids.tolist() == before.memory_ids.tolist()


def test_hybrid_extremes_and_middle(memset):
    q = memset.queries[0]
    parts = {"cosine": CosineRetriever(), "bm25": BM25Retriever()}
    for r in parts.values():
        r.fit(memset)
    for weight, same_as in ((1.0, "cosine"), (0.0, "bm25")):
        h = HybridRetriever(weight=weight)
        h.fit(memset)
        assert h.retrieve(q, 50).memory_ids.tolist() == \
            parts[same_as].retrieve(q, 50).memory_ids.tolist()
    h = HybridRetriever(weight=0.5)
    h.fit(memset)
    expected = 0.5 * min_max(parts["cosine"].score_all(q)) + 0.5 * min_max(parts["bm25"].score_all(q))
    assert h.score_all(q) == pytest.approx(expected)


def test_min_max():
    assert min_max(np.array([-1.0, 0.0, 3.0])).tolist() == [0, 0.25, 1]
    assert min_max(np.array([2.0, 2.0])).tolist() == [0, 0]


def test_report_is_labelled_stub_and_reproducible(tmp_path):
    config = "experiments/rq2/retrievers.yaml"
    first, path = run(config, str(tmp_path / "a"))
    second, _ = run(config, str(tmp_path / "b"))
    assert first == second and first["source"] == "stub"
    assert path.replace("\\", "/").split("/")[-1].startswith("stub_")
