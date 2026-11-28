# Step 9 · Integration

**Status (2026-11-28): done.** Retrieval runs on every real component it needs from Members 1, 2 and 4. `panel_metrics` (Member 4, not on `main`) is the only stub left in `experiments/rq2/components.yaml`, and my code does not use it.

**What we are doing.** Replacing stubs with the real components that have reached `main`, and rerunning the tests.

**Why.** It checks that the contracts hold end to end. Example: Member 4's metrics take the same call as the stub, so swapping them is one line in a components file.

**What I built.**
- `experiments/rq2/components.yaml`: the real components, including Member 2's memories, oracle, prediction error and prediction panel.
- `experiments/rq2/components_stub.yaml`: Member 2's roles as stubs, for the RQ2 rehearsal and quick tests.
- `retrieval/integration_report.py` and `experiments/rq2/integration.yaml`.
- `retrieval/test_integration.py`.

**How to check it.**

```sh
python -m pytest -q
python -m sim.dataset generate --output data/member1/episodes.npz
python -m retrieval.integration_report --config experiments/rq2/integration.yaml
```

The report needs torch. The first run trains one world model per data seed (about 3 minutes in all on a laptop) and caches it.

**What integrated cleanly.**
- My naive learner gives the same estimates as Member 4's reference, and my PBM estimate matches theirs when both get the same γ.
- Member 4's Cascade learner runs inside my loop.
- My ranking panel plugs into Member 1's demo shell without changing it.
- Member 4's `compute_metrics` scores my logs.

**Tokenizer on REAL episodes.** Windows cut by me, not Member 2's memories: 446 windows from 144 episodes, 4,529 tokens, token vocabulary 120. Zipf s = 0.70 (R² = 0.84); Heaps β = 0.58 (R² = 0.97). All 118 grid positions in these windows keep distinct symbols. **Neither law should be claimed:** the vocabulary is capped at the base symbols plus 100 merges, and on stub data both fits moved strongly with the merge limit (step 1 note). The merge limit has not been varied on real episodes. All query terms occur in the windows, as expected with so few symbols.

**Loop scored by Member 4's metrics (REAL components, integration check only).** NDCG@5 of the ranking each method would show after 50 rounds, mixed rule, cosine start, mean over data seeds 7 to 9:

| Method | PBM exposure | Cascade exposure |
|---|---|---|
| No learning | 0.541 | 0.541 |
| Naive | 0.676 | 0.636 |
| PBM | 0.685 | 0.646 |
| Cascade | 0.642 | 0.662 |

Three seeds, one loop seed each, no intervals: **do not quote these as RQ2.** RQ2 uses ten data seeds fixed in advance (step 10, D-037). A rerun on the same machine with the cached models gave an identical file. Output: `experiments/rq2/results/integration_metrics.csv`. The earlier stub run is kept in `stub_integration_metrics.csv`.

**After review (PR #27).** If no memory is useful for any query, NDCG is undefined and the report crashed with a `KeyError`. It now prints N/A for any missing metric and finishes; a test runs the whole report on such a table.

**Decisions.** D-035, D-038.

## Check made before the switch

On `main` at `33e5a07`, with the world model at data seed 7 (141 memories, 170 queries), a one-off script confirmed that BM25, cosine, hybrid and PageRank give valid rankings with finite `prediction_error`, that the three learners and `compute_metrics` run, and that Member 1's demo renders with both panels. `retrieval/test_integration.py` now covers the real roles with a briefly trained model.

**Limits.**
- Rebuilding the world model gives different numbers on different machines (review of PR #24), so the table above will not reproduce exactly elsewhere. Memory sets and oracle tables must share one grid.
- The world model barely separates regimes (D-058).
- Not run on Colab.

**What the next person needs.** To use real inputs now, start from `worldmodel.memory:make_memories` and `worldmodel.oracle:make_oracle`, with Member 1's episodes at `data/member1/episodes.npz` (`python -m sim.dataset generate --output data/member1/episodes.npz`). For repeatable experiments use saved tables instead of rebuilding.
