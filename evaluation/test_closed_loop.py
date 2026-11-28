"""Member 4 step 9: closed-loop runner on Member 3's run_loop."""
from functools import partial

import numpy as np
import pytest

from evaluation.bias_injection import inject_self_grading
from evaluation.reference_learners import naive_learner
from evaluation.runner import run
from retrieval.loop import run_loop
from retrieval.retrievers import CosineRetriever
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle

CFG = "experiments/rq4/smoke_closed_loop.yaml"


def test_closed_loop_runs_and_is_labelled_stub(tmp_path):
    records, paths = run(CFG, out_dir=str(tmp_path))
    assert len(records) == 2 * 2 * 6  # conditions x checkpoints x methods (1 seed)
    assert {r.source for r in records} == {"stub"}
    assert all(p.split("/")[-1].startswith("stub_") for p in paths)
    oracle = [r for r in records if r.method == "oracle"]
    assert all(r.values["ndcg@k"] == pytest.approx(1.0) for r in oracle)
    assert all("gini_retrieval" in r.values for r in records if r.method != "oracle")


def test_closed_loop_is_reproducible(tmp_path):
    a, _ = run(CFG, out_dir=str(tmp_path / "a"), plot=False)
    b, _ = run(CFG, out_dir=str(tmp_path / "b"), plot=False)
    assert [r.values for r in a] == [r.values for r in b]


def test_round_level_grading_changes_later_rankings():
    """The point of the closed loop: corrupted grades must change what is shown next."""
    ms = make_synthetic_memories(n_memories=60, n_queries=6, seed=2)
    o = make_synthetic_oracle(ms, seed=2)
    learner = lambda log, q, m: naive_learner(log, q, m)
    clean = run_loop(ms, o, CosineRetriever(), n_rounds=6, k=5, learner=learner, seed=0)
    graded = run_loop(ms, o, CosineRetriever(), n_rounds=6, k=5, learner=learner, seed=0,
                      grade=partial(inject_self_grading, leniency=0.6, seed=0))
    r0 = clean.round == 0
    assert np.array_equal(clean.memory_id[r0], graded.memory_id[r0])  # same start
    assert not np.array_equal(clean.memory_id[~r0], graded.memory_id[~r0])  # loop reacts
