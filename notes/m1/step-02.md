# Step 2 · Recurring terrain regimes

**What we are doing.** Vary the terrain hazards over blocks of rover drives on the same map.

**Why.** Non-stationarity changes which memories are relevant. For example, a slope is safe in clear weather and hazardous in winter. When familiar conditions return, an older drive can again predict what will happen.

**What I built.** `sim/terrain.py` exposes masks for clear (0, sand), dust storm (1, sand and slopes), and winter (2, slopes). The episode producer cycles through the configured names in equal-sized blocks. It keeps one mask fixed during any single drive.

**How to check it.** Run `python -c "from sim.terrain import generate_terrain, hazard_cells; t=generate_terrain(469, 14, 10); print([len(hazard_cells(t, i)) for i in range(3)])"`. The dust mask is the union of the clear and winter masks.

**Decisions.** Used recurring, named masks instead of randomly replacing the map between drives (D-007).

**What the next person needs.** The contract stores the numeric regime ID separately from each trajectory. A one-name schedule gives a static control. With 12-episode blocks, indices 0–11 are clear, 12–23 are dust storms, 24–35 are winter, and index 36 returns to clear.
