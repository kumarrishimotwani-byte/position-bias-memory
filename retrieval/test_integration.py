"""Step 9: retrieval against the real components that are on main."""
import numpy as np
import pytest
import yaml

from contracts import load_component, load_components
from demo.shell import load_panels, render_demo
from evaluation.cascade import cascade_learner
from evaluation.reference_learners import naive_learner as reference_naive
from evaluation.reference_learners import pbm_learner as reference_pbm
from retrieval.exposure import pbm_gamma
from retrieval.integration_report import main, run, windows_from_episodes
from retrieval.learners import naive_learner, pbm_estimate
from retrieval.loop import run_loop
from retrieval.retrievers import BM25Retriever, CosineRetriever
from sim.episodes import SimulationConfig, generate_episodes
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle

COMPONENTS = "experiments/rq2/components.yaml"


@pytest.fixture(scope="module")
def world():
    memset = make_synthetic_memories(n_memories=60, n_queries=6, seed=4)
    return memset, make_synthetic_oracle(memset, seed=4)


@pytest.fixture(scope="module")
def episodes():
    return generate_episodes()


def test_every_configured_component_loads():
    assert load_components(COMPONENTS)["retriever"] is CosineRetriever


@pytest.mark.parametrize("model", ["pbm", "cascade"])
def test_learners_agree_with_member_4s_reference_versions(world, model):
    memset, oracle = world
    log = run_loop(memset, oracle, CosineRetriever(), n_rounds=20, k=8, exposure_model=model)
    ids = memset.query_ids(), memset.memory_ids()
    assert np.array_equal(naive_learner(log, *ids).values, reference_naive(log, *ids).values,
                          equal_nan=True)
    gamma = pbm_gamma(8)
    assert pbm_estimate(log, *ids, gamma).values == pytest.approx(
        reference_pbm(log, *ids, gamma=gamma).values, nan_ok=True)


def test_cascade_learner_runs_inside_the_loop(world):
    memset, oracle = world
    log = run_loop(memset, oracle, CosineRetriever(), n_rounds=10, k=8,
                   exposure_model="cascade", learner=cascade_learner)
    log.validate()
    assert log.click.any()


def test_real_episodes_tokenise_and_search(episodes):
    memset = windows_from_episodes(episodes, window=4, stride=2, query_every=5)
    assert memset.source == "real" and memset.memories and memset.queries
    retriever = BM25Retriever()
    retriever.fit(memset)
    for query in memset.queries[:5]:
        retriever.retrieve(query, k=5).validate()


def test_ranking_panel_plugs_into_member_1s_demo(episodes):
    panels = load_panels(COMPONENTS)
    assert panels["panel_ranking"] is load_component("retrieval.panel:render")
    html = render_demo(episodes[0], sim_config=SimulationConfig.from_json(
        "experiments/member1-simulator.json"), panels=panels, max_frames=2)
    assert "<html" in html.lower()


def nothing_useful_oracle(memset, seed=0):
    """A valid oracle table in which no memory lowers the error of any query."""
    oracle = make_synthetic_oracle(memset, seed=seed)
    oracle.utility = -np.abs(oracle.utility)
    return oracle


def test_report_shows_na_when_no_memory_is_useful(tmp_path, monkeypatch, capsys):
    """Review of PR #27: NDCG is undefined then, and the report must still finish."""
    with open(COMPONENTS) as f:
        roles = yaml.safe_load(f)
    roles["oracle"] = f"{__name__}:nothing_useful_oracle"
    with open("experiments/rq2/integration.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg.update(seeds=[0], components=str(tmp_path / "components.yaml"))
    cfg["loop"]["n_rounds"] = 4
    (tmp_path / "components.yaml").write_text(yaml.safe_dump(roles), encoding="utf-8")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["report", "--config", str(tmp_path / "config.yaml"),
                                     "--out-dir", str(tmp_path / "out")])
    main()
    rows = [line.split() for line in capsys.readouterr().out.splitlines()
            if line.startswith("  integration:")]
    assert len(rows) == 2 * 7  # both exposure models, every method
    assert all(row[2] == "N/A" for row in rows)      # NDCG undefined
    assert all(row[4] != "N/A" for row in rows)      # loop measures still reported


def test_report_labels_and_reproducibility(tmp_path):
    with open("experiments/rq2/integration.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg.update(seeds=[0], exposure_models=["pbm"])
    cfg["loop"]["n_rounds"] = 8
    config = tmp_path / "small.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    first = run(str(config), str(tmp_path / "a"))
    second = run(str(config), str(tmp_path / "b"))
    assert first[0] == second[0] and [r.values for r in first[1]] == [r.values for r in second[1]]
    names = [p.replace("\\", "/").split("/")[-1] for p in first[2]]
    assert names == ["real_integration_tokenizer.json", "stub_integration_metrics.csv"]
    assert {r.method for r in first[1]} >= {"fixed_shown", "naive_estimate", "cascade_shown"}
    assert all(r.source == "stub" for r in first[1])
