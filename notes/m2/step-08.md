# Step 8: integration on real episodes

**Status: the pipeline runs on Member 1's episodes, but the oracle table is NOT ready to publish.**

**What we are doing.** Running everything on the real dataset.

**Why.** End-to-end check of the contracts.

**What I built.** `worldmodel/integrate.py`, `experiments/rq1/components.yaml`.

**How to check it.** `python -m worldmodel.integrate`, then `python -m worldmodel.oracle`.

**What works.** 144 episodes load; 141 memories, 170 queries; oracle top 5 gives lower mean error (4.59) than random 5 (5.49) or none (5.51). That comparison is partly circular, since the oracle is built from this error.

**What is wrong (seed 7).**
- Ten of 170 queries make about 72% of the total error (mean 5.5, median 0.47).
- 56% of queries have no useful memory.
- Hazard on the next cell: without memory the decoded flag catches 30% of hazards on evaluation queries; with memories of that cell, 48%, whether they come from the same regime or another.
- On separate validation queries: same regime 57% vs other 43% (current model), 62% vs 62% (with a LayerNorm latent), 76% vs 76% (576 episodes). So neither change gives regime-specific memory use. Neither was adopted.

**Likely causes (unverified).** Little data (about 700 training steps); most next states are predictable from the map alone; hazard is a rare yes/no flag that the latent loss weighs unevenly.

**Next options.** (1) Ask Member 1 whether regimes can change something a memory must reveal and the current state cannot. (2) Predict the hazard outcome with its own loss term. (3) More episodes. Choose with the team, then judge on validation queries only.
