"""STUB for Member 1's task-success scorer: returns random success.

Real version: given a rollout, report whether the goal was reached and how
many hazards were hit.
"""
from __future__ import annotations

import numpy as np


def score(rollout, seed: int = 0) -> dict:
    rng = np.random.default_rng([seed, 2])  # salted: independent of other stubs
    return {"goal_reached": bool(rng.random() < 0.5),
            "hazard_hits": int(rng.poisson(1.0)),
            "source": "stub"}
