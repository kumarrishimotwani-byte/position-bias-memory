"""Member 4 step 6: the runner reproduces from a config and labels stub output."""
import os

import numpy as np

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


# ---- PR #7 re-review: RQ3 adapter on the real feedback loop --------------------
def _case(k=3, rounds=6, seed=0):
    from types import SimpleNamespace

    from contracts import MetricsRecord
    case = SimpleNamespace(k=k, examination_decay=1.0, seed=seed, rounds=rounds)
    case.record = lambda m, v, source: MetricsRecord(m, rounds - 1, k, v, "t", seed, source)
    return case


def real_memories(seed=0, **kwargs):
    """Stub data relabelled real, to test that real inputs are NOT over-labelled stub."""
    from stubs.synthetic_memories import make_synthetic_memories
    kwargs.pop("episodes", None)
    ms = make_synthetic_memories(n_memories=30, n_queries=4, seed=seed)
    ms.source = "real"
    return ms


def real_oracle(memset, seed=0):
    from stubs.synthetic_oracle import make_synthetic_oracle
    o = make_synthetic_oracle(memset, seed=seed)
    o.source = "real"
    return o


def real_prediction_error(query, ranking, k, oracle):
    from stubs.prediction_error import prediction_error
    return prediction_error(query, ranking, k, oracle)


def _closed_components(tmp_path, **extra):
    roles = dict(loop="retrieval.loop:run_loop", retriever="retrieval.retrievers:CosineRetriever",
                 learner_naive="retrieval.learners:naive_learner",
                 loop_settings={"rule": "blend", "explore_prob": 0.0, "alpha_scale": "table"})
    roles.update(extra)
    return _components(tmp_path, **roles)


def test_rq3_closed_loop_scores_the_deployed_policy(tmp_path):
    import yaml

    from contracts import Ranking, load_component
    from evaluation.rq3_adapter import rq3_backend
    from retrieval.learners import naive_learner
    from retrieval.loop import prior_scores, ranking_scores, run_loop
    from retrieval.retrievers import CosineRetriever

    comps = _closed_components(tmp_path, memories="evaluation.test_runner:real_memories",
                               oracle="evaluation.test_runner:real_oracle",
                               prediction_error="evaluation.test_runner:real_prediction_error")
    case = _case()
    recs = {r.method: r for r in rq3_backend(case, episodes=["e"], components=comps)}

    # Independent recomputation of what the loop would show after its last round.
    ms, settings = real_memories(), yaml.safe_load(open(comps))["loop_settings"]
    o = real_oracle(ms)
    learner = lambda log, q, m: naive_learner(log, q, m)
    log = run_loop(ms, o, CosineRetriever(), n_rounds=case.rounds, k=case.k, eta=1.0,
                   learner=learner, seed=case.seed, swap_prob=0.1, **settings)
    est = naive_learner(log, ms.query_ids(), ms.memory_ids())
    r = CosineRetriever()
    r.fit(ms)
    policy = ranking_scores(prior_scores(r, ms), est, rule="blend", n0=2.0)
    errs = []
    for i, q in enumerate(ms.queries):
        ids = ms.memory_ids()[np.lexsort((ms.memory_ids(), -policy[i]))][:case.k]
        errs.append(real_prediction_error(q, Ranking(q.query_id, ids, np.linspace(1, 0, case.k),
                                                     "x"), case.k, o))
    assert recs["naive"].values["prediction_error"] == pytest.approx(np.mean(errs))
    assert {r.source for r in recs.values()} == {"real"}  # real inputs are not over-labelled


def test_rq3_closed_loop_with_stub_inputs_is_stub(tmp_path):
    from evaluation.rq3_adapter import rq3_backend
    recs = rq3_backend(_case(), episodes=[], components=_closed_components(tmp_path))
    assert {r.source for r in recs} == {"stub"}


def test_rq3_closed_loop_rejects_bad_settings_and_missing_retriever(tmp_path):
    import yaml

    from evaluation.rq3_adapter import rq3_backend
    bad = _closed_components(tmp_path, loop_settings={"rule": "blend", "typo_setting": 1})
    with pytest.raises(ValueError, match="typo_setting"):
        rq3_backend(_case(), episodes=[], components=bad)
    roles = yaml.safe_load(open(_closed_components(tmp_path)))
    roles.pop("retriever")
    p = tmp_path / "no_retriever.yaml"
    p.write_text(yaml.safe_dump(roles))
    with pytest.raises(ValueError, match="retriever"):
        rq3_backend(_case(), episodes=[], components=str(p))


def test_rq3_replay_path_is_always_stub(tmp_path):
    from evaluation.rq3_adapter import rq3_backend
    comps = _components(tmp_path, memories="evaluation.test_runner:real_memories",
                        oracle="evaluation.test_runner:real_oracle",
                        prediction_error="evaluation.test_runner:real_prediction_error")
    recs = rq3_backend(_case(), episodes=[], components=comps)
    assert {r.source for r in recs} == {"stub"}  # fixed-log replay is never a real result
