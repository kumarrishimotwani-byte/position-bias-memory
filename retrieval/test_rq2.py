import numpy as np
import pytest
import yaml

from retrieval.rq2 import paired_summary, report, run, t_critical

CONFIG = "experiments/rq2/rq2_stub.yaml"


def small_config(tmp_path, **changes):
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg.update(seeds=[1, 2], memories={"n_memories": 40, "n_queries": 5},
               priors={"cosine": cfg["priors"]["cosine"]})
    cfg["loop"].update(n_rounds=6, k=8)
    cfg.update(changes)
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("df,expected", [(1, 12.706), (4, 2.776), (19, 2.093), (100, 1.984)])
def test_t_critical_matches_tables(df, expected):
    assert t_critical(df) == pytest.approx(expected, abs=1e-3)


def test_paired_summary_worked_example():
    # differences 0.02, 0.01, 0.03: mean 0.02, sd 0.01, half width 4.303 * 0.01 / sqrt(3)
    out = paired_summary(np.array([0.87, 0.80, 0.91]), np.array([0.85, 0.79, 0.88]))
    assert out["diff"] == pytest.approx(0.02) and out["wins"] == 3
    assert out["low"] == pytest.approx(0.02 - 4.303 * 0.01 / np.sqrt(3), abs=1e-5)
    assert out["verdict"] == "unclear"  # three seeds: the interval still reaches below 0


def test_verdicts():
    base = np.zeros(20)
    wobble = np.tile([-0.001, 0.001], 10)
    assert paired_summary(wobble + 0.01, base)["verdict"] == "helps"
    assert paired_summary(wobble - 0.01, base)["verdict"] == "hurts"
    assert paired_summary(wobble, base)["verdict"] == "unclear"
    assert paired_summary(base[:1], base[:1])["verdict"] == "unclear"


def test_small_run_has_every_cell_and_passes_the_control(tmp_path):
    rows, controls, paths = run(small_config(tmp_path), str(tmp_path / "out"))
    assert controls == [0.0, 0.0]  # one per seed in the no-bias cell
    names = [p.replace("\\", "/").split("/")[-1] for p in paths]
    assert names == ["stub_rq2_metrics.csv", "stub_rq2_summary.csv", "stub_rq2.png"]
    ndcg = [r for r in rows if r["metric"] == "ndcg@k"]
    own = {(r["exposure"], r["rule"], r["method"]) for r in ndcg if r["comparison"] == "own_loop"}
    for exposure in ("pbm", "cascade", "no_bias"):
        for rule in ("mixed", "blend"):
            expected = {"fixed", "naive", "pbm", "cascade", "oracle"}
            if exposure != "cascade":
                expected.add("pbm_true_gamma")
            assert {m for e, r, m in own if (e, r) == (exposure, rule)} == expected
    same = {r["method"] for r in ndcg if r["comparison"] == "same_log"}
    assert "fixed" not in same and {"naive", "pbm", "cascade"} <= same
    for r in ndcg:
        if r["method"] == "oracle":
            assert r["mean"] == pytest.approx(1.0)
    assert "control (no bias" in report(rows, controls, ["mixed", "blend"])


def test_run_is_reproducible(tmp_path):
    config = small_config(tmp_path, exposure={"pbm": {"exposure_model": "pbm", "eta": 1.0}})
    first = run(config, str(tmp_path / "a"))[2]
    second = run(config, str(tmp_path / "b"))[2]
    for a, b in zip(first[:2], second[:2]):
        with open(a, "rb") as x, open(b, "rb") as y:
            assert x.read() == y.read()


def test_far_lite_slot_takes_any_retriever(tmp_path):
    config = small_config(tmp_path, far_lite="retrieval.retrievers:CosineRetriever",
                          exposure={"pbm": {"exposure_model": "pbm", "eta": 1.0}})
    rows = run(config, str(tmp_path / "out"))[0]
    far = [r for r in rows if r["method"] == "far_lite" and r["metric"] == "ndcg@k"]
    assert len(far) == 1 and far[0]["seeds"] == 2
