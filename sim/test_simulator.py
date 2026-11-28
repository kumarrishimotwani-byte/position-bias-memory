"""Regression checks for the simulator and its shared Episode output."""

from dataclasses import replace

import numpy as np

from contracts.episode import load_episodes, save_episodes
from sim.episodes import DEFAULT_CONFIG, SimulationConfig, episode_endpoints, generate_episodes
from sim.terrain import generate_terrain, hazard_cells


def test_seeded_map_and_regime_recurrence():
    config = SimulationConfig.from_json(DEFAULT_CONFIG)
    terrain = generate_terrain(config.seed, config.width, config.height)
    assert terrain == generate_terrain(config.seed, config.width, config.height)
    assert terrain != generate_terrain(config.seed + 1, config.width, config.height)
    assert {tile for row in terrain for tile in row} == {"plain", "slope", "sand", "rock"}

    clear, dust, winter = (hazard_cells(terrain, n) for n in range(3))
    assert clear and winter
    assert clear.isdisjoint(winter)
    assert dust == clear | winter
    block = config.regime_block_size
    assert [config.regime_at(i) for i in (0, block - 1, block, 2 * block, 3 * block)] == [0, 0, 1, 2, 0]
    static = replace(config, regimes=("winter",))
    assert all(static.regime_at(i) == 2 for i in range(static.episode_count))


def test_contract_round_trip_and_outcome_alignment(tmp_path):
    config = replace(SimulationConfig.from_json(DEFAULT_CONFIG), episode_count=30)
    terrain = generate_terrain(config.seed, config.width, config.height)
    episodes = generate_episodes(config)
    path = tmp_path / "episodes.npz"
    save_episodes(episodes, str(path))
    round_tripped = load_episodes(str(path))
    assert len(round_tripped) == len(episodes)
    assert [item.episode_id for item in round_tripped] == list(range(config.episode_count))

    for original, episode, repeated in zip(episodes, round_tripped, generate_episodes(config)):
        episode.validate()
        assert episode.regime_id == original.regime_id
        assert episode.terrain_seed == original.terrain_seed
        assert episode.goal_reached == original.goal_reached
        np.testing.assert_array_equal(episode.states, original.states)
        np.testing.assert_array_equal(episode.states, repeated.states)
        np.testing.assert_array_equal(episode.actions, original.actions)
        np.testing.assert_array_equal(episode.hazard_hits, original.hazard_hits)
        assert episode.states.dtype == episode.actions.dtype == np.float32
        assert episode.hazard_hits.dtype == bool
        assert episode.source == "real"
        positions = [tuple(map(int, point)) for point in episode.states[:, :2]]
        start, goal = episode_endpoints(terrain, episode.episode_id, episode.terrain_seed)
        assert positions[0] == start
        assert all(terrain[y][x] != "rock" for x, y in positions)
        np.testing.assert_array_equal(np.diff(episode.states[:, :2], axis=0), episode.actions)
        assert np.all(np.abs(episode.actions).sum(axis=1) == 1)
        hazards = hazard_cells(terrain, episode.regime_id)
        assert episode.hazard_hits.tolist() == [point in hazards for point in positions[1:]]
        assert episode.goal_reached == (positions[-1] == goal)
