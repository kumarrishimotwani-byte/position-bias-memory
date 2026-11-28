# Step 9: RQ1, does the loop hurt?

**Status: run, but the result does not reproduce across machines, so no direction is
claimed. Reviews of PR #24 (Members 3 and 1) are addressed here.**

**What we are doing.** Running Member 3's feedback loop (D-026) on the real memories for 50
rounds and asking whether the world model's prediction error ends up worse than under a
fixed cosine ranking.

**Why.** Only examined ranks can be clicked, so clicks flow to memories that already rank
highly. If that pushes useful memories out of the top k, the world model should get worse.

**The protocol, as the code actually runs it.** The memory set is fixed: every memory is
available from round 0, and the same held-out query cohort is ranked every round. Memories
do **not** accumulate over phases; that was the old mock loop (D-054) and the earlier
write-up wrongly described it, which Member 3 caught.

**What I built.** `worldmodel/rq1_loop.py` compares four rankings:

- `cosine`: the loop with the prior only, so the ranking never moves
- `naive`: the same loop, re-ranked each round by the naive click-through estimate
- `no_clicks`: a control with every click erased, leaving only the effect of being shown (D-057)
- `oracle`: a **reference** ranking by measured single-memory utility. Not an optimum:
  utilities are measured one memory at a time and need not compose for a set of five.

`worldmodel/rq1_report.py` rebuilds the tables from the saved CSV and aggregates by data
seed (D-059). The loop's settings are pinned explicitly so that Member 3's #21 defaults
cannot change the experiment silently.

**How to check it.** `python -m worldmodel.rq1_loop experiments/rq1/worldmodel_chosen.yaml`,
or `bash worldmodel/run_step9.sh` for steps 8 and 9 together. To re-report without rerunning:
`python -m worldmodel.rq1_report --metrics experiments/rq1/results/stub_rq1_loop_metrics.csv`.

**Result, and why it is not a finding.** Three data seeds each have their own world model;
the three loop seeds inside one share it, so the data seed is the unit of evidence and
"7 of 9 runs" overstated the support.

| ranking | latent error | NDCG@5 |
|---|---|---|
| cosine (fixed) | 3.5545 | 0.497 |
| naive (the loop) | 3.5971 | 0.514 |
| no clicks (control) | 3.6145 | 0.514 |
| reference (utility) | 3.1724 | 1.000 |

Naive minus cosine, per data seed: -0.0385, +0.0106, +0.1556. Mean +0.0425 with a spread of
0.1009 across the three, so the spread is larger than the mean. On Member 3's machine the
same config and seeds give +0.016, +0.018, -0.074, mean -0.0132. In both runs one data seed
carries the mean and the sign of that mean differs between machines.

**Why it differs between machines.** The published table is byte-identical everywhere (its
SHA-256 is in `MANIFEST.sha256`), but `rq1_loop` retrains the predictor, and that is not
bitwise reproducible across platforms and BLAS libraries. Member 3 rebuilt the table from
the same episodes and seed and got a mean per-query rank correlation of 0.49 against mine,
with 57.6% against 51.8% of queries having no useful memory. Loading the saved table would
not fix this on its own, because the error that scores a ranking comes from the retrained
model.

**What does hold on both machines.** NDCG improves slightly under the loop, and exposure
does not concentrate (every memory shown, Gini 0.080). There is no rich-get-richer collapse
in this setting.

**Clicks are scarce, and that bounds everything.** The utility table is heavy-tailed, so
under the attractiveness mapping only about 5% of queries have a memory likely to be
clicked and the click rate is 0.0108 per impression. Member 3's per-query mapping (their
D-033, PR #21) raises it to about 0.18, and under it their machine finds the loop slightly
*helpful*. No conclusion about the role of clicks should be drawn from this setting, and the
earlier claim that "the clicks are not the cause" is withdrawn.

**What the control can and cannot do.** Erasing clicks separates the clicks from the
re-ranking rule's churn. It holds the examination decay fixed, so it cannot isolate position
bias; that needs a paired run with uniform examination (Member 1's point).

**Decisions.** D-054 (protocol), D-057 (control), D-058 (publishing the table), D-059
(reporting unit and the withdrawn claim).

**What is needed before this is a result.** Member 3's #21 mapping and #19 learner merged,
then one rerun on at least two machines with the per-seed table reported. Until then the
records stay labelled `stub`.
