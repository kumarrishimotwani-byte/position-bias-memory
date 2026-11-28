"""Downstream task scoring for simulator and externally supplied rollouts."""

from __future__ import annotations

from collections.abc import Collection, Iterable

import numpy as np

from contracts.episode import Episode
from sim.terrain import Point


def score(rollout: Episode, seed: int = 0) -> dict[str, bool | int | str]:
    """Read a contract rollout's observed outcomes and compute hazard-free success.

    The optional seed keeps the scorer interchangeable with the random stub.
    """
    rollout.validate()
    goal_reached = bool(rollout.goal_reached)
    hazard_hits = int(np.count_nonzero(rollout.hazard_hits))
    return {
        "goal_reached": goal_reached,
        "hazard_hits": hazard_hits,
        "success": goal_reached and hazard_hits == 0,
        "source": rollout.source,
    }


def score_path(
    positions: Iterable[Point],
    goal: Point,
    active_hazards: Collection[Point],
) -> dict[str, bool | int | str]:
    """Score a supplied coordinate path against its intended goal and hazard mask.

    Every post-start visit to a hazardous cell counts, including repeated visits.
    """
    path = iter(positions)
    start = next(path, None)
    if start is None:
        raise ValueError("a rollout must contain an initial position")
    reached = tuple(start) == goal
    hits = 0
    for position in path:
        point = tuple(position)
        reached |= point == goal
        hits += point in active_hazards
    return {
        "goal_reached": reached,
        "hazard_hits": hits,
        "success": reached and hits == 0,
        "source": "real",
    }
