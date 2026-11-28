"""Regression checks for the panel swap and correct terrain reconstruction."""
from dataclasses import replace

import pytest

from demo.shell import load_panels, write_demo
from sim.episodes import SimulationConfig, generate_episodes


@pytest.fixture
def real_drive():
    config = SimulationConfig(469, 14, 10, 1, 20, 0.15, 3, ("dust_storm",))
    return config, generate_episodes(config)[0]


def test_real_episode_with_a_replacement_panel(tmp_path, real_drive):
    config, episode = real_drive
    received = []

    def panel(frame_state, ax):
        received.append(frame_state)
        ax.set_title("Replacement prediction panel")

    panels = load_panels()
    panels["panel_prediction"] = panel
    path = write_demo(
        episode, tmp_path / "stub-panels.html", sim_config=config, panels=panels,
        frame_data=lambda step: {"round": step + 2, "predicted": [1.5, 2.5]}, max_frames=2,
    )

    assert [frame["step"] for frame in received] == [0, episode.length]
    assert received[0]["round"] == 2 and received[0]["predicted"] == [1.5, 2.5]
    assert received[0]["next_state"] is not None
    assert received[-1]["next_state"] is None
    assert received[-1]["hazard_hits"] == int(episode.hazard_hits.sum())
    html = path.read_text(encoding="utf-8")
    assert "STUB PANELS" in html
    assert "data:image/png;base64," in html
    assert "<script src=" not in html


def test_replay_rejects_mismatched_episode_hazards(tmp_path, real_drive):
    config, episode = real_drive
    inconsistent = replace(episode, hazard_hits=~episode.hazard_hits)

    with pytest.raises(ValueError, match="hazard flags"):
        write_demo(inconsistent, tmp_path / "incorrect.html", sim_config=config)
