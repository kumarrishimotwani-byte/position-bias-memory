# Step 3 · Rover drives and episode dataset

**What we are doing.** Turn routes through the terrain into the shared Episode dataset used to build a memory collection.

**Why.** Each route contributes state and action windows that the world model can retrieve later. For example, a winter drive contains examples of what happens when the rover enters a slope cell during winter.

**What I built.** `sim/episodes.py` selects distinct plain-cell endpoints from a connected region, then follows shortest-distance moves with seeded exploratory deviations. The rover ignores the active hazard mask when choosing moves. The run logs a hazard for every move onto an active cell and stops at its goal or the step cap. `sim/dataset.py` saves the shared compressed `.npz` format.

**How to check it.** Run `python -m sim.dataset generate --config experiments/member1-simulator.json --output data/member1/episodes.npz`, then load it with `contracts.episode.load_episodes("data/member1/episodes.npz")`. The default run has 144 episodes, with 48 per regime. The focused checks run with `python -m pytest -q sim/test_simulator.py`.

**Decisions.** Used the existing contract with 4D states and 2D actions. Kept one terrain fixed per run, and kept the default dataset small for Colab (D-008).

**What the next person needs.** State columns are `[x, y, terrain_code, active_hazard]` and action columns are `[dx, dy]`. Plain, slope, and sand are represented by 0.0, 0.5, and 1.0. Treat the code as a category. Hazard flags align with the next state after each action. Length counts actions, so every trajectory has one more state than actions. Use `episode_endpoints(terrain, episode_id, terrain_seed)` to reconstruct the intended goal, including when the rover times out. `source="real"` identifies the actual simulator producer in the shared contract.
