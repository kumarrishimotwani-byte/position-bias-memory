# Step 9 · Integration (partial)

**What we are doing.** Replacing stubs with the real components that have reached `main`, and rerunning the tests.

**Why.** It checks that the contracts hold end to end. Example: Member 4's metrics take the same call as the stub, so swapping them is one line in a components file.

**What I built.**
- `experiments/rq2/components.yaml`: real episodes, scorer, metrics and Cascade learner; my retriever, loop, learners and panel; stubs for memories, oracle, prediction error and two panels.
- `retrieval/integration_report.py` and `experiments/rq2/integration.yaml`.
- `retrieval/test_integration.py`.

**How to check it.**

```sh
python -m pytest -q
python -m retrieval.integration_report --config experiments/rq2/integration.yaml
```

**What integrated cleanly.**
- My naive learner gives the same estimates as Member 4's reference, and my PBM estimate matches theirs when both get the same γ.
- Member 4's Cascade learner runs inside my loop.
- My ranking panel plugs into Member 1's demo shell without changing it.
- Member 4's `compute_metrics` scores my logs.

**Tokenizer on REAL episodes.** Windows cut by me, not Member 2's memories: 446 windows from 144 episodes, 4,529 tokens, token vocabulary 120. Zipf s = 0.70 (R² = 0.84); Heaps β = 0.58 (R² = 0.97). All 118 grid positions in these windows keep distinct symbols. **Neither law should be claimed:** the vocabulary is capped at the base symbols plus 100 merges, and on stub data both fits moved strongly with the merge limit (step 1 note). The merge limit has not been varied on real episodes. All query terms occur in the windows, as expected with so few symbols.

**Loop scored by Member 4's metrics (STUB memories and oracle, workflow check only).** NDCG@5 of the ranking each method would show after 50 rounds, mean over seeds 0 to 4, with the paired difference from the fixed ranking (SD):

| Method | PBM exposure | minus fixed | Cascade exposure | minus fixed |
|---|---|---|---|---|
| Fixed ranking | 0.859 | | 0.859 | |
| Naive | 0.851 | −0.008 (0.012) | 0.801 | −0.058 (0.010) |
| PBM | 0.867 | +0.008 (0.008) | 0.801 | −0.058 (0.026) |
| Cascade | 0.845 | −0.014 (0.026) | 0.877 | +0.018 (0.007) |

On these stubs, only the correction that matches the exposure model ends above the fixed ranking: PBM under PBM exposure (4 of 5 seeds, a difference about the size of its SD) and Cascade under Cascade exposure (5 of 5 seeds). Five seeds on synthetic data cannot settle this.

**After review (PR #27).** If no memory is useful for any query, NDCG is undefined and the report crashed with a `KeyError`. It now prints N/A for any missing metric and finishes; a test runs the whole report on such a table.

**Decisions.** D-035.

**Still blocked.** Member 2's memories, oracle table and `prediction_error` are not on `main`, and Member 2's results differ between machines (review of PR #24). Memory sets and oracle tables must share one grid. Not run on Colab.

**What the next person needs.** When Member 2's work merges, change the `memories`, `oracle` and `prediction_error` lines in `experiments/rq2/components.yaml` and rerun both commands. Their memory factory takes `seed` and optional size limits; check the `memories:` settings in `integration.yaml` then.
