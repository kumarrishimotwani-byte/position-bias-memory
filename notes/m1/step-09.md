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

**Verified with Member 4.** On the combined checkout with Member 4's
`92d19cd`, the live metrics renderer accepts the saved runner records in
the rover replay. The preview uses a simulator episode and labels the
metrics, ranking, and prediction panels as stub data.

To reproduce once the metrics panel is in the checkout, copy
`experiments/components.yaml` to `data/member1/demo-components.yaml` and set
`panel_metrics: evaluation.panel:render` in that copy. Run from the repo root:

```sh
python -m sim.dataset generate --output data/member1/episodes.npz
python -m evaluation.runner --config experiments/rq4/panel.yaml --out-dir data/member1/team-preview
python -m demo --episodes data/member1/episodes.npz --episode-id 12 \
  --sim-config experiments/member1-simulator.json \
  --components data/member1/demo-components.yaml \
  --metrics-csv data/member1/team-preview/stub_panel_metrics.csv \
  --output data/member1/team-preview/poster-demo-member4-stub-data.html
```

**What the next person needs.** The full replay also needs the Member 2
prediction panel, the Member 3 ranking panel, and experiment data aligned
to their feedback rounds. Use the full replay's `frame_data(step)` callback
for these round mappings. The CLI preview maps the rover step to the round
and passes one condition's metrics records to the configured panels.
