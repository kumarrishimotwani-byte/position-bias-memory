# Step 9 · Check integration

**What we are doing.** Feed saved simulator episodes through the shared loader
and scorer, and connect the configured panel functions to the demo.

**Why.** Matching interfaces let the team replace stub implementations without
rewriting the simulator or the demo. For example, the prediction panel
receives the same frame state whether it plots test data or real predictions.

**What I built.** The real episodes can be loaded through
`contracts.load_episodes`. The demo uses the panel roles in
`experiments/components.yaml`. The RQ3 smoke run also drives the shared
synthetic feedback and prediction components and checks the real task scorer.

**How to check it.** Follow the generation and demo commands in the simulator
and demo notes. Run the stub command in `experiments/rq3/MEMBER1.md`.

**Decisions.** D-012 defines the evidence required before a run is labeled
as real.

**What the next person needs.** The Member 2 memory/prediction code, Member 3
learner, and Member 4 metrics/runner and their panels must land before the
team can run the full pipeline. Point a copy of the panel config at their
renderer functions and rerun with the same real episodes.
