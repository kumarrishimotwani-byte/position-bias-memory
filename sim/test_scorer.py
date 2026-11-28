"""Score a saved Episode and raw paths with repeated hazard hits."""

from dataclasses import replace

from sim.episodes import DEFAULT_CONFIG, SimulationConfig, generate_episodes
from sim.scorer import score, score_path


def test_unfinished_rollouts_and_repeated_hazard_visits():
    config = replace(SimulationConfig.from_json(DEFAULT_CONFIG), episode_count=16, max_steps=1)
    episodes = generate_episodes(config)
    assert any(not episode.goal_reached for episode in episodes)
    for episode in episodes:
        outcome = score(episode)
        assert episode.length <= 1
        assert outcome["goal_reached"] == episode.goal_reached
        assert outcome["hazard_hits"] == int(episode.hazard_hits.sum())
        assert outcome["success"] == (episode.goal_reached and not episode.hazard_hits.any())

    route = [(0, 0), (1, 0), (0, 0), (1, 0), (2, 0)]
    result = score_path(route, (2, 0), {(1, 0)})
    assert result == {"goal_reached": True, "hazard_hits": 2, "success": False, "source": "real"}
    assert score_path([(0, 0)], (0, 0), set())["success"]
