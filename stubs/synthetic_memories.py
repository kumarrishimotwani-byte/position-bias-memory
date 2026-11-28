"""STUB for Member 2's memories and queries: random latent memories.

Each memory and query gets a random embedding; regimes are random labels.
Their hidden "true" usefulness is computed by stubs/synthetic_oracle.py.
"""
from __future__ import annotations

import numpy as np

from contracts import Memory, MemorySet, Query


def make_synthetic_memories(n_memories: int = 200, n_queries: int = 20, embed_dim: int = 16,
                            state_dim: int = 4, action_dim: int = 2, window: int = 5,
                            n_regimes: int = 3, seed: int = 0) -> MemorySet:
    rng = np.random.default_rng([seed, 3])  # salted: independent of other stubs
    # Regime centres: memories from the same regime cluster together.
    centres = rng.normal(0, 1, (n_regimes, embed_dim))

    memories = []
    for i in range(n_memories):
        r = int(rng.integers(n_regimes))
        memories.append(Memory(
            memory_id=i, episode_id=int(rng.integers(1000)), regime_id=r,
            t_start=int(rng.integers(100)),
            window_states=rng.normal(0, 1, (window + 1, state_dim)).astype(np.float32),
            window_actions=rng.normal(0, 1, (window, action_dim)).astype(np.float32),
            embedding=(centres[r] + rng.normal(0, 1, embed_dim)).astype(np.float32),
        ))

    queries = []
    for j in range(n_queries):
        r = int(rng.integers(n_regimes))
        queries.append(Query(
            query_id=j, episode_id=int(rng.integers(1000)), regime_id=r, t=int(rng.integers(100)),
            state=rng.normal(0, 1, state_dim).astype(np.float32),
            action=rng.normal(0, 1, action_dim).astype(np.float32),
            embedding=(centres[r] + rng.normal(0, 1, embed_dim)).astype(np.float32),
            target_next_state=rng.normal(0, 1, state_dim).astype(np.float32),
        ))
    return MemorySet(memories=memories, queries=queries, embed_dim=embed_dim, source="stub")
