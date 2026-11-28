"""Reproducible terrain and changing hazards for the rover simulator."""

from __future__ import annotations

import random
from collections.abc import Iterator

Point = tuple[int, int]
Terrain = tuple[tuple[str, ...], ...]

MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))
TERRAIN_CODES = {"plain": 0.0, "slope": 0.5, "sand": 1.0}
REGIME_NAMES = ("clear", "dust_storm", "winter")
REGIME_HAZARDS = (
    frozenset({"sand"}),
    frozenset({"sand", "slope"}),
    frozenset({"slope"}),
)


def neighbors(terrain: Terrain, point: Point) -> Iterator[Point]:
    """Yield traversable orthogonal neighbors in a fixed order."""
    x, y = point
    for dx, dy in MOVES:
        nx, ny = x + dx, y + dy
        if 0 <= ny < len(terrain) and 0 <= nx < len(terrain[ny]):
            if terrain[ny][nx] != "rock":
                yield nx, ny


def largest_region(terrain: Terrain) -> set[Point]:
    """Find the largest connected region of traversable cells."""
    seen: set[Point] = set()
    largest: set[Point] = set()
    for y, row in enumerate(terrain):
        for x, tile in enumerate(row):
            point = (x, y)
            if tile == "rock" or point in seen:
                continue
            component = {point}
            seen.add(point)
            stack = [point]
            while stack:
                for nearby in neighbors(terrain, stack.pop()):
                    if nearby not in seen:
                        seen.add(nearby)
                        component.add(nearby)
                        stack.append(nearby)
            if len(component) > len(largest):
                largest = component
    return largest


def generate_terrain(seed: int, width: int, height: int) -> Terrain:
    """Generate one row-major map; coordinates are (x, y) from the top left."""
    if width < 4 or height < 4:
        raise ValueError("terrain width and height must each be at least 4")
    rng = random.Random(seed)
    rows = [
        [rng.choices(("plain", "rock", "slope", "sand"), (51, 13, 20, 16))[0]
         for _ in range(width)]
        for _ in range(height)
    ]
    terrain = tuple(map(tuple, rows))
    region = largest_region(terrain)
    if len(region) < 2:
        rows[0][0] = rows[0][1] = "plain"
        region = largest_region(tuple(map(tuple, rows)))
    if sum(rows[y][x] == "plain" for x, y in region) < 2:
        for x, y in sorted(region)[:2]:
            rows[y][x] = "plain"
    return tuple(map(tuple, rows))


def hazard_cells(terrain: Terrain, regime_id: int) -> frozenset[Point]:
    """Get the active hazard mask for a contract regime ID."""
    if not 0 <= regime_id < len(REGIME_NAMES):
        raise ValueError(f"unknown regime ID: {regime_id}")
    tiles = REGIME_HAZARDS[regime_id]
    return frozenset(
        (x, y) for y, row in enumerate(terrain)
        for x, tile in enumerate(row) if tile in tiles
    )
