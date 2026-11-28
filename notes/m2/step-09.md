# Step 9: RQ1, does the loop hurt?

**Status: done, with a stand-in naive learner.**

**What we are doing.** Running Member 3's feedback loop on the real memories for 50 rounds
and asking whether the world model's prediction error ends up worse than it would have been
under a fixed cosine ranking.

**Why.** Only examined ranks can be clicked, so clicks flow to memories that already rank
highly. If that pushes genuinely useful memories out of the top k, the agent's world model
should get worse over time. That is RQ1.

**What I built.** `worldmodel/rq1_loop.py` compares four rankings on the same held-out
queries, with the loop, the exposure model and the re-ranking rule all Member 3's (D-026):

- `cosine`: the loop with the prior only, so the ranking never moves
- `naive`: the same loop, re-ranked each round by the naive click-through learner
- `no_clicks`: a control, the same loop with every click erased, so only the effect of
  having been shown remains (D-057)
- `oracle`: memories ranked by measured utility, an upper bound

The naive learner is Member 4's stand-in (D-014), so every record is labelled `stub`.

**How to check it.** `python -m worldmodel.rq1_loop experiments/rq1/worldmodel_chosen.yaml`.
Outputs: `experiments/rq1/results/stub_rq1_loop.md`, `.png` and `_metrics.csv`.

**Result (Member 2's laptop, 50 rounds, k = 5, PBM with eta = 1, n0 = 2, three data seeds
times three loop seeds).** Mean click rate per impression 0.0108.

| ranking | latent error | NDCG@5 |
|---|---|---|
| cosine (fixed) | 3.5545 | 0.497 |
| naive (the loop) | 3.5971 | 0.514 |
| no clicks (control) | 3.6145 | 0.514 |
| oracle | 3.1724 | 1.000 |

The loop raised prediction error in 7 of 9 runs, by 0.0425 on average. That is small: the
gap between the fixed ranking and the oracle is 0.38, so the loop costs about a ninth of
what perfect retrieval would gain. The harm is concentrated in one data seed, where all
three runs lost about 0.155; for seed 7 two of three runs improved.

Two things cut against the simple story. NDCG at 5 went slightly **up** under the loop
(0.514 against 0.497), so the ranking got closer to the oracle's order while the prediction
got worse. And the control is the larger effect: erasing every click left error at 3.6145,
higher than the loop with clicks (3.5971), so the clicks themselves helped by 0.017 and the
damage came from the re-ranking rule's churn rather than from biased feedback. Exposure was
not concentrated: every memory was shown at least once by the last round and the Gini of
retrieval counts was 0.080.

**Honest answer to RQ1.** On this setup the loop does slightly hurt the world model, but
not through the mechanism we predicted, and the effect is small next to the oracle gap and
unstable across data seeds. We cannot claim a rich-get-richer collapse here.

**Caveat raised in review of PR #15 (Member 3).** The utility table is heavy-tailed: 54%
of pairs have |u| below 1e-4 and ten queries hold about 75% of the summed per-query best
utility. Their click probability is max(0, u) divided by the largest utility in the table,
so a few huge values shrink everything else, and only about 5% of queries have any memory
worth clicking. That is why our click rate is 0.0108 per impression: the loop here is fed
very sparse feedback, which is a further reason the effect we measure is small. A per-query
or winsorised mapping would give the loop more to work with; that is Member 3's D-025 to
change, and the comparison should be rerun afterwards.

**Decisions.** D-054 (protocol), D-057 (the no-clicks control), D-058 (publishing the
table this is measured against).

**What the next person needs.** Member 3: swapping your real naive learner in is a one-line
change in `run_one`, and the `stub` label comes off once it is yours. With `eta = 0` the
position bias disappears and the loop should become harmless, which is the obvious next
run. The result is bounded by the world model's weakness, so read step 8 first.
