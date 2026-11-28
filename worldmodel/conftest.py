"""Tiny STUB setup so Member 2's tests run in seconds."""
import pytest

pytest.importorskip("torch")

from worldmodel.memory import build, load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    c = load_config()
    c["episodes"] = {"source": "toy", "n_episodes": 40, "length": 20}
    c["queries"] = {"per_episode": 4, "far_per_episode": 6}
    c["predictor"].update(steps=60, batch=32)
    c["far"].update(steps=30, batch=8)
    c["cache_dir"] = str(tmp_path_factory.mktemp("cache"))
    return c


@pytest.fixture(scope="session")
def bundle(cfg):
    return build(cfg)
