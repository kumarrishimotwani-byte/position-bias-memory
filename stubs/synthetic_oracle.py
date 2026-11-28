"""STUB for Member 2's oracle utility table.

Hidden utility = (cosine similarity, clipped at 0) x (bonus if same regime)
plus noise. The noise matters: it means embedding similarity is only a rough
guide to true usefulness, just as text similarity is only a rough guide to
relevance in web search.
"""
from __future__ import annotations

import numpy as np

from contracts import MemorySet, OracleUtility


def make_synthetic_oracle(memset: MemorySet, regime_bonus: float = 0.5, noise: float = 0.2,
                          seed: int = 0) -> OracleUtility:
    rng = np.random.default_rng([seed, 4])  # salted: independent of other stubs
    M = memset.memory_embeddings()
    Q = np.stack([q.embedding for q in memset.queries])
    cos = (Q @ M.T) / (np.linalg.norm(Q, axis=1, keepdims=True) * np.linalg.norm(M, axis=1))
    same = (np.array([q.regime_id for q in memset.queries])[:, None]
            == np.array([m.regime_id for m in memset.memories])[None, :])
    u = np.clip(cos, 0, None) * (1 + regime_bonus * same) + noise * rng.normal(size=cos.shape)
    return OracleUtility(query_ids=memset.query_ids(), memory_ids=memset.memory_ids(),
                         utility=u.astype(np.float32), definition="synthetic_cosine_regime",
                         seed=seed, source="stub")
