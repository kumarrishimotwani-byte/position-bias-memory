"""Contract 2: Memory and query.

Producer: Member 2 (worldmodel/).  Consumers: Members 3 and 4.

IR view: a Memory is a document (a short window of a past episode) and a
Query is the rover's current situation. Retrievers rank memories for a query.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Memory:
    memory_id: int
    episode_id: int
    regime_id: int
    t_start: int                # step in the source episode where the window starts
    window_states: np.ndarray   # (W+1, state_dim)
    window_actions: np.ndarray  # (W, action_dim)
    embedding: np.ndarray       # (embed_dim,) latent vector used by retrievers


@dataclass
class Query:
    query_id: int
    episode_id: int
    regime_id: int
    t: int                         # step in the episode being predicted
    state: np.ndarray              # (state_dim,) current state
    action: np.ndarray             # (action_dim,) action about to be taken
    embedding: np.ndarray          # (embed_dim,) same space as Memory.embedding
    target_next_state: np.ndarray  # (state_dim,) the true next state (for prediction error)


@dataclass
class MemorySet:
    memories: list[Memory]
    queries: list[Query]
    embed_dim: int
    source: str = "real"  # "real" or "stub"
    _index: dict = field(default=None, init=False, repr=False)

    def memory_ids(self) -> np.ndarray:
        return np.array([m.memory_id for m in self.memories], dtype=np.int64)

    def query_ids(self) -> np.ndarray:
        return np.array([q.query_id for q in self.queries], dtype=np.int64)

    def memory_embeddings(self) -> np.ndarray:
        """(n_memories, embed_dim) matrix, rows in the order of self.memories."""
        return np.stack([m.embedding for m in self.memories])

    def get_memory(self, memory_id: int) -> Memory:
        if self._index is None:
            self._index = {m.memory_id: m for m in self.memories}
        return self._index[memory_id]

    def validate(self) -> None:
        if len(set(self.memory_ids().tolist())) != len(self.memories):
            raise ValueError("memory_id values must be unique")
        if len(set(self.query_ids().tolist())) != len(self.queries):
            raise ValueError("query_id values must be unique")
        for m in self.memories:
            if m.embedding.shape != (self.embed_dim,):
                raise ValueError(f"memory {m.memory_id}: embedding must be ({self.embed_dim},)")
        for q in self.queries:
            if q.embedding.shape != (self.embed_dim,):
                raise ValueError(f"query {q.query_id}: embedding must be ({self.embed_dim},)")
        if self.source not in ("real", "stub"):
            raise ValueError("source must be 'real' or 'stub'")
