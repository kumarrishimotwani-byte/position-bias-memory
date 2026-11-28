# Step 9: RQ1, does the loop hurt?

**Status: run under Member 3's per-query attractiveness mapping (D-033). No direction is
claimed: the effect on prediction error is smaller than the spread across world models, and
it had the opposite sign on Member 3's machine under the earlier mapping.**

**What we are doing.** Running Member 3's feedback loop (D-026) on the real memories for 50
rounds and asking whether the world model's prediction error ends up worse than under a
fixed cosine ranking.

**Why.** Only examined ranks can be clicked, so clicks flow to memories that already rank
highly. If that pushes useful memories out of the top k, the world model should get worse.

**The protocol, as the code actually runs it.** The memory set is fixed: every memory is
available from round 0, and the same held-out query cohort is ranked every round. Memories
do **not** accumulate over phases; that was the old mock loop (D-054), and an earlier
write-up wrongly described it, which Member 3 caught.

**What I built.** `worldmodel/rq1_loop.py` compares four rankings:

- `cosine`: the loop with the prior only, so the ranking never moves
- `naive`: the same loop, re-ranked each round by the naive click-through estimate
- `no_clicks`: a control with every click erased, leaving only the effect of being shown (D-057)
- `oracle`: a **reference** ranking by measured single-memory utility. Not an optimum:
  utilities are measured one memory at a time and need not compose for a set of five.

`worldmodel/rq1_report.py` rebuilds the tables from the saved CSV, aggregating by data seed
(D-059). `loop_settings` in the config pins `rule=blend`, `explore_prob=0.0`,
`alpha_scale=query`, `min_best=0.02`, so Member 3's #21 defaults cannot change the
experiment silently.

**How to check it.** `bash worldmodel/run_step9.sh`, or just the loop with
`python -m worldmodel.rq1_loop experiments/rq1/worldmodel_chosen.yaml`. To re-report without
rerunning: `python -m worldmodel.rq1_report --metrics
experiments/rq1/results/stub_rq1_loop_metrics.csv`.

**Result (Member 2's laptop, 50 rounds, k = 5, PBM with eta = 1, n0 = 2, three data seeds
times three loop seeds).** Click rate 0.1629 per impression, against 0.0108 under the old
table-wide mapping.

| ranking | latent error | NDCG@5 |
|---|---|---|
| cosine (fixed) | 3.5545 | 0.497 |
| naive (the loop) | 3.5678 | 0.630 |
| no clicks (control) | 3.6145 | 0.514 |
| reference (utility) | 3.1724 | 1.000 |

Naive minus cosine error, averaged over the loop seeds of each data seed: -0.0720, -0.0047,
+0.1165. Mean +0.0133 with a spread of 0.0955 across the three, so the spread is seven times
the mean and one data seed carries it. Higher error with the loop in 1 of 3 data seeds.

**What the loop does do.** Ranking quality improves clearly: NDCG at 5 goes from 0.497 to
0.630, a gain of 0.133 that holds in every one of the nine runs. And the clicks are the
reason: with them erased the error is 3.6145, so the clicks lower error by 0.0467 while the
re-ranking rule's churn raises it. That reverses what the earlier low-click run suggested,
and the earlier claim that "the clicks are not the cause" stays withdrawn.

**What it does not do.** The better ranking does not turn into a better prediction: the error
difference is within the spread across world models. And there is no rich-get-richer
concentration. Every memory is shown by the last round and the Gini of retrieval counts is
0.128, up from 0.080 but still low.

**Why the earlier numbers differed.** Under the table-wide mapping (the old D-025 formula)
one huge utility shrank every other click probability, so the loop was fed almost nothing.
The same configuration also gave a different sign on Member 3's machine (-0.0132 against
+0.0425): the published table is byte-identical everywhere, but `rq1_loop` retrains the
predictor, and that is not bitwise reproducible across platforms. Member 3's rebuild of the
table from the same episodes had a mean per-query rank correlation of 0.49 with the
published one, and 57.6% against 51.8% of queries with no useful memory.

**What the control can and cannot do.** Erasing clicks separates the clicks from the
re-ranking rule's churn. It holds the examination decay fixed, so it cannot isolate position
bias; that needs a paired run with uniform examination (Member 1's point).

**Honest answer to RQ1.** With realistic click volume the loop makes the ranking markedly
better and leaves the world model's error unchanged within noise. We find no evidence that
the loop degrades the world model in this setting, and no evidence of exposure collapse.
Whether that survives a world model that actually distinguishes regimes is open.

**Decisions.** D-054 (protocol), D-057 (control), D-058 (publishing the table), D-059
(reporting unit and the withdrawn claim).

**What the next person needs.** Member 3's #19 learner gives identical numbers to the
stand-in, so swapping it in is one import; the records stay labelled `stub` until a rerun
reproduces on two machines. The obvious next run is `eta = 0`, which removes position bias
altogether and should leave no difference at all.
