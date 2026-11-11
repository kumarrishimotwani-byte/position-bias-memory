"""Contract 1: Episode.

Producer: Member 1 (sim/).  Consumer: Member 2 (worldmodel/).

One episode is one rover drive across the terrain. It is the raw material
from which Member 2 cuts memories ("documents") and queries.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Episode:
    episode_id: int
    regime_id: int          # which regime (e.g. clear, dust storm) the drive happened in
    terrain_seed: int       # seed that regenerates the exact terrain
    states: np.ndarray      # (T+1, state_dim) float32: state before each step, plus the final state
    actions: np.ndarray     # (T, action_dim) float32: action taken at each step
    hazard_hits: np.ndarray # (T,) bool: True if step t hit a hazard
    goal_reached: bool
    source: str = "real"    # "real" or "stub"; stub data must be labelled as such

    @property
    def length(self) -> int:
        """Number of steps T."""
        return int(self.actions.shape[0])

    def validate(self) -> None:
        T = self.length
        if self.states.ndim != 2 or self.states.shape[0] != T + 1:
            raise ValueError(f"states must be (T+1, state_dim) with T={T}, got {self.states.shape}")
        if self.actions.ndim != 2:
            raise ValueError(f"actions must be (T, action_dim), got {self.actions.shape}")
        if self.hazard_hits.shape != (T,):
            raise ValueError(f"hazard_hits must be (T,), got {self.hazard_hits.shape}")
        if self.source not in ("real", "stub"):
            raise ValueError("source must be 'real' or 'stub'")


def save_episodes(episodes: list[Episode], path: str) -> None:
    """Save a list of episodes to one .npz file (concatenated arrays + offsets)."""
    for e in episodes:
        e.validate()
    lengths = np.array([e.length for e in episodes], dtype=np.int64)
    np.savez_compressed(
        path,
        episode_id=np.array([e.episode_id for e in episodes], dtype=np.int64),
        regime_id=np.array([e.regime_id for e in episodes], dtype=np.int64),
        terrain_seed=np.array([e.terrain_seed for e in episodes], dtype=np.int64),
        goal_reached=np.array([e.goal_reached for e in episodes], dtype=bool),
        lengths=lengths,
        states=np.concatenate([e.states for e in episodes]),
        actions=np.concatenate([e.actions for e in episodes]),
        hazard_hits=np.concatenate([e.hazard_hits for e in episodes]),
        source=np.array([e.source for e in episodes]),
    )


def load_episodes(path: str) -> list[Episode]:
    d = np.load(path)
    episodes, s0, a0 = [], 0, 0
    for i, T in enumerate(d["lengths"]):
        T = int(T)
        episodes.append(Episode(
            episode_id=int(d["episode_id"][i]),
            regime_id=int(d["regime_id"][i]),
            terrain_seed=int(d["terrain_seed"][i]),
            states=d["states"][s0:s0 + T + 1],
            actions=d["actions"][a0:a0 + T],
            hazard_hits=d["hazard_hits"][a0:a0 + T],
            goal_reached=bool(d["goal_reached"][i]),
            source=str(d["source"][i]),
        ))
        s0 += T + 1
        a0 += T
    return episodes
