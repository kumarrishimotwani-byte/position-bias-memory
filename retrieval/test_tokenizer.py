from collections import Counter

import numpy as np
import pytest

from contracts import Memory, MemorySet, Query
from retrieval.laws import heaps_fit, vocabulary_growth, zipf_fit
from retrieval.tokenizer import Quantiser, StateTokenizer, apply_bpe, learn_bpe
from retrieval.tokenizer_report import run
from stubs.synthetic_memories import make_synthetic_memories

# The worked example: state = [sand?, hazard?], action = [east?].
TOY = Counter({("sand", "haz", "E"): 4, ("sand", "haz", "N"): 1,
               ("plain", "safe", "E"): 2, ("plain", "safe", "N"): 1})


def test_bpe_worked_example():
    merges = learn_bpe(TOY, num_merges=2)
    assert merges == [("sand", "haz"), ("sand+haz", "E")]  # counts 5, then 4
    assert apply_bpe(("sand", "haz", "E"), merges) == (
        ("sand+haz+E",), ["sand+haz", "sand+haz+E"])
    assert apply_bpe(("sand", "haz", "N"), merges) == (("sand+haz", "N"), ["sand+haz"])


def test_bpe_stops_when_no_pair_repeats():
    assert learn_bpe(Counter({("a", "b"): 1}), num_merges=10) == []
    assert learn_bpe(Counter({("a",): 9}), num_merges=10) == []


def test_bpe_does_not_depend_on_input_order():
    reordered = Counter(dict(reversed(list(TOY.items()))))
    assert learn_bpe(reordered, 10) == learn_bpe(TOY, 10)


def test_quantiser_categories_and_bins():
    rows = np.column_stack([np.tile([0.0, 0.5, 1.0], 4), np.arange(12.0)])
    q = Quantiser("s", n_bins=4, max_categories=3).fit(rows)
    assert q.symbols([0.5, 0.0]) == ["s0=0.5", "s1=b0"]
    assert q.symbols([1.0, 11.0]) == ["s0=1", "s1=b3"]
    assert q.symbols([0.7, 99.0]) == ["s0=?", "s1=b3"]  # unseen category; clipped to top bin
    with pytest.raises(ValueError):
        q.symbols([0.0, np.nan])


def test_rover_grid_coordinates_stay_distinct():
    """Review of PR #11: a 14-wide grid must not be squashed into bins (D-024)."""
    rows = np.arange(14.0).repeat(3)[:, None]
    symbols = {Quantiser("s").fit(rows).symbols([x])[0] for x in range(14)}
    assert len(symbols) == 14


def _toy_memset():
    """Two memories: driving east into hazardous sand, and east over safe plain."""
    def memory(i, state):
        states = np.array([state] * 3, np.float32)
        return Memory(i, i, 0, 0, states, np.ones((2, 1), np.float32), np.zeros(2, np.float32))

    query = Query(0, 9, 0, 0, np.array([1, 1], np.float32), np.array([0], np.float32),
                  np.zeros(2, np.float32), np.array([5, 5], np.float32))
    return MemorySet([memory(0, [1, 1]), memory(1, [0, 0])], [query], embed_dim=2, source="stub")


def test_query_partially_matches_a_memory():
    """The point of D-021: a query with a new action still shares merged pieces."""
    ms = _toy_memset()
    tok = StateTokenizer(num_merges=10).fit(ms)
    query = set(tok.query_terms(ms.queries[0]))
    sand = set(tok.memory_terms(ms.memories[0]))
    plain = set(tok.memory_terms(ms.memories[1]))
    shared = query & sand
    assert {"s0=1", "s1=1", "s0=1+s1=1"} <= shared
    assert not query & plain
    assert "a0=?" in query  # the action 0 occurs in no memory


def test_query_target_is_never_read():
    ms = _toy_memset()
    tok = StateTokenizer().fit(ms)
    before = tok.query_terms(ms.queries[0])
    ms.queries[0].target_next_state = np.array([np.nan, np.nan], np.float32)
    assert tok.query_terms(ms.queries[0]) == before


def test_queries_do_not_affect_fitting():
    ms = make_synthetic_memories(n_memories=30, n_queries=5, seed=2)
    a = StateTokenizer().fit(ms)
    ms.queries = []
    assert StateTokenizer().fit(ms).merges == a.merges


def test_tokenizer_on_stub_memories():
    ms = make_synthetic_memories(n_memories=40, n_queries=5, seed=1)
    tok = StateTokenizer(num_merges=20).fit(ms)
    m = ms.memories[0]
    # Six states per window: five with 4+2 symbols, the last with 4 state symbols only.
    base = [t for t in tok.memory_terms(m) if "+" not in t]
    assert len(base) == 5 * 6 + 4
    assert "+".join(tok.memory_tokens(m)) == "+".join(base)  # merging loses nothing
    assert tok.query_terms(ms.queries[0])


def test_unfitted_and_empty_are_rejected():
    ms = _toy_memset()
    with pytest.raises(RuntimeError):
        StateTokenizer().query_terms(ms.queries[0])
    with pytest.raises(ValueError):
        StateTokenizer().fit(MemorySet([], [], embed_dim=2))


def test_zipf_recovers_a_known_exponent():
    tokens = [f"t{r}" for r in range(1, 7) for _ in range(60 // r)]  # f(r) = 60 / r
    fit = zipf_fit(tokens)
    assert fit["s"] == pytest.approx(1.0) and fit["C"] == pytest.approx(60.0)


def test_heaps_on_known_streams():
    assert vocabulary_growth(["a", "b", "a", "c"]).tolist() == [1, 2, 2, 3]
    assert heaps_fit([str(i) for i in range(500)])["beta"] == pytest.approx(1.0)
    assert heaps_fit(["a"] * 500)["beta"] == pytest.approx(0.0)


def test_report_is_labelled_stub_and_reproducible(tmp_path):
    config = "experiments/rq2/tokenizer.yaml"
    first, paths = run(config, str(tmp_path / "a"))
    second, _ = run(config, str(tmp_path / "b"))
    assert first == second and first["source"] == "stub"
    assert all(p.replace("\\", "/").split("/")[-1].startswith("stub_") for p in paths)
