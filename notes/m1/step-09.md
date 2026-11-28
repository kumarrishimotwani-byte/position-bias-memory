# Step 9 · Check integration

**What we are doing.** Feed saved simulator episodes through the shared loader
and scorer, and connect the configured panel functions to the demo.

**Why.** Matching interfaces let the team replace stub implementations without
rewriting the simulator or the demo. For example, the prediction panel
receives the same frame state whether it plots test data or real predictions.

**What I built.** The standard replay loads the panel roles in
`experiments/components.yaml`. The `--team-replay` mode connects Member 2's
trained world model and prediction panel, Member 3's closed feedback loop and
ranking panel, and Member 4's metrics panel. It uses one drive from the world
model's held-out query-episode split. Member 3's cosine retriever and naive
learner rerank all queries from that drive each feedback round. The rover
preview pins the D-026 blended ranking, table-wide attractiveness, and
zero candidate exploration to reproduce its original settings. The rover
frame for step `t` shows that step's query in feedback round `t`. The
prediction panel receives the exact memory IDs shown in the ranking panel.
The metrics panel plots mean NDCG over the drive's shown rankings in each
round and cumulative Gini over the same feedback log. The last frame retains
the latest retrieval and stops making predictions.

**How to check it.** In a checkout with the team modules and their
dependencies from `requirements.txt` and `worldmodel/requirements.txt`, run
from the repository root:

```sh
python -m sim.dataset generate --output data/member1/episodes.npz
python -m demo --team-replay --episodes data/member1/episodes.npz \
  --sim-config experiments/member1-simulator.json \
  --output data/member1/team-preview/poster-demo-team-provisional.html
```

Open the self-contained HTML. Look for the provisional-oracle notice above
the controls. The demo selects the first drive in the held-out query split
by default. A supplied `--episode-id` must be in that split. Use `--worldmodel-config` to supply
another Member 2 config. The model trains or loads from its cache according
to that config. The stock demo can still run independently with the stub
panels. `--metrics-csv` supports a single condition from a separate runner
for the standard replay.

**Decisions.** D-012 defines the evidence required for experimental results.
The team replay is a single-drive integration preview using Member 2's
provisional oracle. Its metrics describe the shown feedback interaction.
RQ3 readiness and evaluation are tracked in step 10.

**What the next person needs.** `demo.team_replay.build_team_replay` returns the
selected episode, the three renderers, and the `frame_data(step)` callback.
Use that callback with `demo.shell.write_demo` to export the same replay from
Python. For a different run, supply the feedback log, per-round metrics,
query ID and shown memory IDs from that run in the callback.
