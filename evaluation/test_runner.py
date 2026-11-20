"""Member 4 step 6: the runner reproduces from a config and labels stub output."""
import os

import pytest

from contracts import load_records
from evaluation.runner import run

CFG = "experiments/rq4/smoke.yaml"


def test_runner_end_to_end(tmp_path):
    records, paths = run(CFG, out_dir=str(tmp_path))
    assert all(os.path.basename(p).startswith("stub_") for p in paths)  # stubs are labelled
    assert all(os.path.exists(p) for p in paths)
    # 2 conditions x 2 seeds x 2 checkpoints x 5 methods
    assert len(records) == 2 * 2 * 2 * 5
    assert {r.source for r in records} == {"stub"}
    oracle = [r for r in records if r.method == "oracle"]
    assert all(r.values["ndcg@k"] == pytest.approx(1.0) for r in oracle)
    back = load_records(paths[0])
    assert len(back) == len(records)


def test_runner_is_reproducible(tmp_path):
    a, _ = run(CFG, out_dir=str(tmp_path / "a"), plot=False)
    b, _ = run(CFG, out_dir=str(tmp_path / "b"), plot=False)
    assert [r.values for r in a] == [r.values for r in b]


def test_rq3_adapter_matches_member1_backend_contract():
    from types import SimpleNamespace

    from contracts import MetricsRecord
    from evaluation.rq3_adapter import rq3_backend

    case = SimpleNamespace(k=1, examination_decay=0.8, seed=3, rounds=4)
    case.record = lambda m, v, source: MetricsRecord(m, case.rounds - 1, case.k, v, "t",
                                                     case.seed, source)
    recs = rq3_backend(case, episodes=[])
    assert {r.method for r in recs} == {"naive", "oracle"}
    for r in recs:
        r.validate()
        assert r.source == "stub" and r.values["prediction_error"] >= 0
    err = {r.method: r.values["prediction_error"] for r in recs}
    assert err["oracle"] <= err["naive"] + 1e-12
