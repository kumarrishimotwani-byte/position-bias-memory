# Step 8: integration on real episodes

**Status: the pipeline runs on Member 1's episodes, but the oracle table is NOT ready to publish.**

**What we are doing.** Running everything on the real dataset.

**Why.** End-to-end check of the contracts.

**What I built.** `worldmodel/integrate.py`, `experiments/rq1/components.yaml`.

**How to check it.** `python -m worldmodel.integrate`, then `python -m worldmodel.oracle`.

**What works.** 144 episodes load; 141 memories, 170 queries. On Member 2's laptop, mean error with the oracle top 5 is 3.50, against 4.16 for random 5 and 4.57 for none. This comparison is partly circular, since the oracle is built from this error.

**What is wrong (seed 7).**
- Member 2's laptop: 52% of queries have no useful memory; mean error without memory 4.57 but median 0.49; useful share 0.364 (same regime) against 0.340 (other).
- Results change between machines with the same seed. The agent's machine gave 4.59 / 5.49 / 5.51 for oracle / random / none, and 0.323 against 0.323.
- Agent's machine only, not re-run on the laptop: ten of 170 queries made about 72% of the total error; hazard on the next cell was caught 30% of the time without memory and 48% with memories of that cell, from any regime.
- Agent's machine only, validation queries: same against other regime 57% / 43% (current model), 62% / 62% (LayerNorm latent), 76% / 76% (576 episodes). Neither change was adopted.

**Likely causes (unverified).** Little data (about 700 training steps); most next states are predictable from the map alone; hazard is a rare yes/no flag that the latent loss weighs unevenly.

**Next options.** (1) Ask Member 1 whether regimes can change something a memory must reveal and the current state cannot. (2) Predict the hazard outcome with its own loss term. (3) More episodes. Choose with the team, then judge on validation queries only.
