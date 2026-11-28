"""STUB for Member 1's episodes: random-walk episodes in the Episode format.

Used by Member 2 until the real simulator dataset exists.
"""
from __future__ import annotations

import numpy as np

from contracts import Episode


def make_toy_episodes(n_episodes: int = 40, length: int = 50, state_dim: int = 4,
                      action_dim: int = 2, n_regimes: int = 3, seed: int = 0) -> list[Episode]:
    rng = np.random.default_rng([seed, 1])  # salted: independent of other stubs
    episodes = []
    for e in range(n_episodes):
        regime = int(rng.integers(n_regimes))
        drift = rng.normal(0, 0.1, state_dim) + 0.2 * regime  # each regime moves differently
        actions = rng.normal(0, 1, (length, action_dim)).astype(np.float32)
        steps = rng.normal(0, 0.3, (length, state_dim)) + drift
        steps[:, :action_dim] += 0.5 * actions
        states = np.vstack([np.zeros(state_dim), np.cumsum(steps, axis=0)]).astype(np.float32)
        episodes.append(Episode(
            episode_id=e, regime_id=regime, terrain_seed=seed,
            states=states, actions=actions,
            hazard_hits=rng.random(length) < 0.05,
            goal_reached=bool(rng.random() < 0.5),
            source="stub",
        ))
    return episodes
