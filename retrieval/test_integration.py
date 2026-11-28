"""Step 9: retrieval against the real components that are on main."""
import numpy as np
import pytest
import yaml

from matplotlib.figure import Figure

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
STUBS = "experiments/rq2/components_stub.yaml"  # quick tests: no torch, no episode file


def stub_config(tmp_path, **changes):
    """The integration config pointed at the stub components."""
    with open("experiments/rq2/integration.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg.update(components=STUBS, seeds=[0], **changes)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path), cfg


@pytest.fixture(scope="module")
def world():
    memset = make_synthetic_memories(n_memories=60, n_queries=6, seed=4)
    return memset, make_synthetic_oracle(memset, seed=4)


@pytest.fixture(scope="module")
def episodes():
    return generate_episodes()


@pytest.mark.parametrize("components", [COMPONENTS, STUBS])
def test_every_configured_component_loads(components):
    if components == COMPONENTS:
        pytest.importorskip("torch")
    assert load_components(components)["retriever"] is CosineRetriever


def test_real_components_work_with_retrieval(tmp_path, episodes):
    """Member 2's roles end to end, with a world model trained only briefly."""
    pytest.importorskip("torch")
    with open("experiments/rq1/worldmodel.yaml") as f:
        settings = yaml.safe_load(f)
    settings["predictor"].update(steps=30, batch=32)
    settings["cache_dir"] = str(tmp_path / "cache")
    config = tmp_path / "worldmodel.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    roles = load_components(COMPONENTS)
    memset = roles["memories"](episodes=episodes, seed=7, config=str(config))
    oracle = roles["oracle"](memset)
    memset.validate()
    oracle.validate()
    assert memset.source == oracle.source == "real"
    retriever = roles["retriever"]()
    retriever.fit(memset)
    query = memset.queries[0]
    ranking = retriever.retrieve(query, k=5)
    assert np.isfinite(roles["prediction_error"](query, ranking, 5))
    log = roles["feedback"](memset, oracle, roles["retriever"](), n_rounds=3, k=5,
                            learner=roles["learner_pbm"])
    log.validate()
    estimate = roles["learner_pbm"](log, memset.query_ids(), memset.memory_ids())
    assert roles["metrics"](estimate, oracle, k=5, log=log).source == "real"
    ax = Figure().subplots()
    frame = {"state": query.state, "action": query.action,
             "next_state": query.target_next_state, "retrieved_ids": ranking.memory_ids}
    roles["panel_prediction"](frame, ax, bundle=memset.bundle)
    assert "STUB" not in ax.get_title()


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
    panels = load_panels(STUBS)  # the real prediction panel is tested above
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
    with open(STUBS) as f:
        roles = yaml.safe_load(f)
    roles["oracle"] = f"{__name__}:nothing_useful_oracle"
    _, cfg = stub_config(tmp_path)
    cfg["components"] = str(tmp_path / "components.yaml")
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
    config, cfg = stub_config(tmp_path, exposure_models=["pbm"])
    cfg["loop"]["n_rounds"] = 8
    with open(config, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    first = run(str(config), str(tmp_path / "a"))
    second = run(str(config), str(tmp_path / "b"))
    assert first[0] == second[0] and [r.values for r in first[1]] == [r.values for r in second[1]]
    names = [p.replace("\\", "/").split("/")[-1] for p in first[2]]
    assert names == ["real_integration_tokenizer.json", "stub_integration_metrics.csv"]
    assert {r.method for r in first[1]} >= {"fixed_shown", "naive_estimate", "cascade_shown"}
    assert all(r.source == "stub" for r in first[1])
