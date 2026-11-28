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


# ---- PR #7 review regressions ------------------------------------------------
CALLS = {}


def configured_naive(log, query_ids, memory_ids, upto_round=None):
    """A configured learner with the documented signature (no gamma)."""
    from evaluation.reference_learners import naive_learner
    CALLS["naive"] = CALLS.get("naive", 0) + 1
    e = naive_learner(log, query_ids, memory_ids, upto_round=upto_round)
    e.method = "naive"
    return e


def configured_pbm(log, query_ids, memory_ids, upto_round=None):
    CALLS["pbm"] = CALLS.get("pbm", 0) + 1
    return configured_naive(log, query_ids, memory_ids, upto_round)


def wrapped_memories(**kwargs):
    """A non-stub-named wrapper that takes **kwargs and returns stub objects."""
    from stubs.synthetic_memories import make_synthetic_memories
    CALLS["episodes_seen"] = "episodes" in kwargs
    kwargs.pop("episodes", None)
    return make_synthetic_memories(**kwargs)


def _components(tmp_path, **extra):
    import yaml
    with open("experiments/components.yaml") as f:
        roles = yaml.safe_load(f)
    roles.update(extra)
    p = tmp_path / "components.yaml"
    p.write_text(yaml.safe_dump(roles))
    return str(p)


def test_configured_learners_are_not_overwritten(tmp_path):
    import yaml
    comps = _components(tmp_path, learner_naive="evaluation.test_runner:configured_naive",
                        learner_pbm="evaluation.test_runner:configured_pbm")
    cfg = yaml.safe_load(open(CFG))
    cfg.update(components=comps, methods=["naive", "pbm"], conditions={"clean": {}}, seeds=[0])
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    CALLS.clear()
    run(str(p), out_dir=str(tmp_path / "out"), plot=False)  # no TypeError about gamma
    assert CALLS["naive"] > 0 and CALLS["pbm"] > 0


def test_rq3_adapter_passes_episodes_and_detects_stub_objects(tmp_path):
    from types import SimpleNamespace

    from contracts import MetricsRecord
    from evaluation.rq3_adapter import rq3_backend

    comps = _components(tmp_path, memories="evaluation.test_runner:wrapped_memories")
    case = SimpleNamespace(k=2, examination_decay=1.0, seed=0, rounds=3)
    case.record = lambda m, v, source: MetricsRecord(m, 2, 2, v, "t", 0, source)
    CALLS.clear()
    recs = rq3_backend(case, episodes=["e1"], components=comps)
    assert CALLS["episodes_seen"] is True
    assert {r.source for r in recs} == {"stub"}  # stub objects inside -> never "real"


def test_rq3_adapter_rejects_real_factory_without_episodes(tmp_path):
    from types import SimpleNamespace

    from evaluation.rq3_adapter import rq3_backend

    comps = _components(tmp_path, memories="evaluation.test_runner:no_episode_factory")
    case = SimpleNamespace(k=2, examination_decay=1.0, seed=0, rounds=3)
    with pytest.raises(TypeError):
        rq3_backend(case, episodes=[], components=comps)


def no_episode_factory(seed=0):
    from stubs.synthetic_memories import make_synthetic_memories
    return make_synthetic_memories(seed=seed)
