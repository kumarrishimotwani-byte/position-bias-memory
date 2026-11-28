# Step 1 · Seeded rover terrain

**What we are doing.** Generate a 2D rover map with plain ground, rocks, slopes, and sand. The same seed and dimensions always reconstruct the same map.

**Why.** Simulation lets us control the ground truth. For example, a drive on seed 469 can be compared to a later drive on the same map without moving a rock to a different cell.

**What I built.** `sim/terrain.py` samples a row-major map from a seed. Rocks block motion. The generator guarantees at least two plain cells in the largest traversable region for candidate endpoints.

**How to check it.** From the repo root, run `python -c "from sim.terrain import generate_terrain; print(*generate_terrain(469, 8, 6), sep=chr(10))"`. Repeat it and compare the rows. A different seed gives a different map.

**Decisions.** Used categorical tiles with four-neighbor movement, instead of continuous elevation and dynamics (D-007).

**What the next person needs.** Coordinates are `(x, y)` measured from the upper left. Index the map as `terrain[y][x]`. Reconstruct it with both the seed and run dimensions.
