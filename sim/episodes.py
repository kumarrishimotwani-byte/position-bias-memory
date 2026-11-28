"""Drive the rover and produce the shared Episode contract."""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from contracts.episode import Episode
from sim.terrain import (
    REGIME_NAMES,
    TERRAIN_CODES,
    Point,
    Terrain,
    generate_terrain,
    hazard_cells,
    largest_region,
    neighbors,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "experiments" / "member1-simulator.json"


@dataclass(frozen=True)
class SimulationConfig:
    seed: int
    width: int
    height: int
    episode_count: int
    max_steps: int
    exploration_rate: float
    regime_block_size: int
    regimes: tuple[str, ...]

    def __post_init__(self) -> None:
        integer_fields = {
            "seed": self.seed,
            "width": self.width,
            "height": self.height,
            "episode_count": self.episode_count,
            "max_steps": self.max_steps,
            "regime_block_size": self.regime_block_size,
        }
        if any(type(value) is not int for value in integer_fields.values()):
            raise ValueError("seed, dimensions, episode_count, max_steps and block size must be integers")
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must be a nonnegative signed 64-bit integer")
        if min(self.width, self.height) < 4:
            raise ValueError("width and height must each be at least 4")
        if min(self.episode_count, self.max_steps, self.regime_block_size) < 1:
            raise ValueError("episode_count, max_steps and regime_block_size must be positive")
        if not 0 <= self.exploration_rate <= 1:
            raise ValueError("exploration_rate must lie in [0, 1]")
        if not self.regimes or any(regime not in REGIME_NAMES for regime in self.regimes):
            raise ValueError(f"regimes must list one or more of {', '.join(REGIME_NAMES)}")

    @classmethod
    def from_json(cls, path: str | Path) -> SimulationConfig:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        values["regimes"] = tuple(values["regimes"])
        return cls(**values)

    def regime_at(self, episode_id: int) -> int:
        block = episode_id // self.regime_block_size
        return REGIME_NAMES.index(self.regimes[block % len(self.regimes)])


def _safe_sites(terrain: Terrain) -> list[Point]:
    return sorted(point for point in largest_region(terrain)
                  if terrain[point[1]][point[0]] == "plain")


def _choose_endpoints(sites: list[Point], episode_id: int, terrain_seed: int) -> tuple[Point, Point]:
    rng = random.Random(f"endpoints:{terrain_seed}:{episode_id}")
    start, goal = rng.sample(sites, 2)
    return start, goal


def episode_endpoints(terrain: Terrain, episode_id: int, terrain_seed: int) -> tuple[Point, Point]:
    """Reconstruct a drive's start and intended goal, including unfinished drives."""
    return _choose_endpoints(_safe_sites(terrain), episode_id, terrain_seed)


def _distances_to(terrain: Terrain, goal: Point) -> dict[Point, int]:
    distances = {goal: 0}
    pending = deque([goal])
    while pending:
        current = pending.popleft()
        for nearby in neighbors(terrain, current):
            if nearby not in distances:
                distances[nearby] = distances[current] + 1
                pending.append(nearby)
    return distances


def _drive(
    terrain: Terrain,
    hazards: frozenset[Point],
    start: Point,
    goal: Point,
    episode_id: int,
    config: SimulationConfig,
    regime_id: int,
) -> Episode:
    distances = _distances_to(terrain, goal)
    rng = random.Random(f"drive:{config.seed}:{episode_id}")
    route = [start]
    actions = []
    for _ in range(config.max_steps):
        x, y = current = route[-1]
        if current == goal:
            break
        choices = list(neighbors(terrain, current))
        if rng.random() < config.exploration_rate:
            next_point = rng.choice(choices)
        else:
            next_point = min(choices, key=distances.__getitem__)
        nx, ny = next_point
        route.append(next_point)
        actions.append((nx - x, ny - y))

    states = np.asarray(
        [(x, y, TERRAIN_CODES[terrain[y][x]], (x, y) in hazards) for x, y in route],
        dtype=np.float32,
    )
    episode = Episode(
        episode_id=episode_id,
        regime_id=regime_id,
        terrain_seed=config.seed,
        states=states,
        actions=np.asarray(actions, dtype=np.float32).reshape(-1, 2),
        hazard_hits=states[1:, 3].astype(bool),
        goal_reached=route[-1] == goal,
        source="real",
    )
    episode.validate()
    return episode


def generate_episodes(config: SimulationConfig | None = None) -> list[Episode]:
    """Generate a fixed map and a deterministic sequence of drives on it."""
    if config is None:
        config = SimulationConfig.from_json(DEFAULT_CONFIG)
    terrain = generate_terrain(config.seed, config.width, config.height)
    hazards = [hazard_cells(terrain, n) for n in range(len(REGIME_NAMES))]
    sites = _safe_sites(terrain)
    episodes = []
    for episode_id in range(config.episode_count):
        regime_id = config.regime_at(episode_id)
        start, goal = _choose_endpoints(sites, episode_id, config.seed)
        episodes.append(_drive(terrain, hazards[regime_id], start, goal, episode_id, config, regime_id))
    return episodes
