# Step 7 · Swap-based γ estimation and PBM correction

**What we are doing.** Learn how often each rank is examined from random swaps, then divide that effect out of the clicks.

**Why.** Under the position-based model P(click) = γ(rank) × α(memory). Random swaps move a memory without changing its quality, so click differences reveal γ; then α ≈ CTR / γ.

Examples:
- Memories from rank 1 get 60/100 clicks when they stay and 12/40 when moved to rank 2, so γ₂ = 0.30 / 0.60 = 0.5.
- Lecture example: CTR 0.40 at γ = 0.80 gives 0.50.
- Memory B from step 6: 0.30 / 0.5 = 0.60, now above A.

**What I built.**
- `retrieval/learners.py`: `original_ranks`, `estimate_gamma`, `pbm_estimate` (for a given γ), `pbm_learner`.
- `retrieval/learner_report.py` and `experiments/rq2/learners.yaml`.
- `retrieval/test_learners.py`.

**How to check it.**

```sh
python -m pytest -q
python -m retrieval.learner_report --config experiments/rq2/learners.yaml
```

For the review: `test_pbm_reproduces_the_lecture_example`.

**Result on STUB memories and oracle (workflow check, not a finding).** 200 memories, 20 queries, 50 rounds, k = 10, seeds 0 to 4. Means over seeds.

| PBM exposure | Fixed ranking | Naive in loop | PBM in loop |
|---|---|---|---|
| True attractiveness of top 10, last 10 rounds | 0.645 | 0.435 | 0.578 |
| Share of top 10 kept to the next round | 1.00 | 0.33 | 0.63 |
| Share of memories ever examined | 0.56 | 0.99 | 0.94 |

| Cascade exposure | Fixed ranking | Naive in loop | PBM in loop |
|---|---|---|---|
| True attractiveness of top 10, last 10 rounds | 0.645 | 0.383 | 0.522 |
| Share of top 10 kept to the next round | 1.00 | 0.19 | 0.27 |
| Share of memories ever examined | 0.35 | 0.95 | 0.85 |

Estimates compared on the same fixed-ranking log (cells shown at least 10 times):

| | PBM logs | Cascade logs |
|---|---|---|
| Naive mean error | 0.451 | 0.548 |
| PBM mean error | 0.222 | 0.475 |
| PBM estimates above 1 | 11% | 5% |
| γ̂ mean error, ranks 2–10 | 0.058 | 0.132 |

About 103 swapped sessions per run. On PBM logs γ̂ is close to the truth on average but noisy at rank 2 (0.56, SD 0.16; true 0.5). On Cascade logs γ̂ drops to the 0.05 floor at low ranks, because the model is wrong there.

**Surprise, needs a team decision.** Learning makes the shown memories *worse* than not learning, and exposure spreads out instead of concentrating. The project expects the opposite. Member 4 found the same in the review of PR #13. The likely cause is the D-026 score, (clicks + n0 · prior) / (evidence + n0): the prior is rescaled so that top memories are near 1, while click rates are lower, so a memory that has been shown tends to fall below unseen ones. On these stubs the cosine prior is also close to the oracle, so replacing it with other memories costs quality. This explanation has not been isolated by an experiment. Nothing was changed or re-tuned.

**Second ranking rule (D-031).** score = prior + 1.0 × estimate, with no bonus for an unshown memory. Added after seeing the results above, which are kept. Run with `experiments/rq2/learners_additive.yaml`.

| True attractiveness of top 10 / share kept to next round | Fixed | Naive | PBM |
|---|---|---|---|
| PBM exposure, D-026 rule | 0.645 / 1.00 | 0.435 / 0.33 | 0.578 / 0.63 |
| PBM exposure, additive rule | 0.645 / 1.00 | 0.645 / 1.00 | 0.645 / 1.00 |
| Cascade exposure, D-026 rule | 0.645 / 1.00 | 0.383 / 0.19 | 0.522 / 0.27 |
| Cascade exposure, additive rule | 0.645 / 1.00 | 0.645 / 1.00 | 0.645 / 1.00 |

The additive rule locks the top 10 completely. This is forced by its design: a shown memory's score can only rise and nothing outside the top 10 is ever shown, so the set cannot change. It is not evidence about the data. The learners can only reorder within the top 10, which these two measures do not see (NDCG from `evaluation/` would). The D-026 rule rotates memories too freely; the additive rule never lets a new one in. Measuring whether a correction recovers a buried memory needs some way for memories below the top k to be shown, which is a team decision.

**Mixed rule with exploration (D-032) and per-query α (D-033).** score = half the D-026 score + half the additive score, and in 10% of sessions a memory from below the top 10 is shown. Both values were fixed before running. Run with `experiments/rq2/learners_mixed.yaml`, which also sets `min_best: 0.02` (the numbers below are the same with 0). These numbers are **not comparable** with the tables above, because α changed too.

| PBM exposure | Fixed ranking | Naive | PBM |
|---|---|---|---|
| Final top 10: true attractiveness | 0.750 | 0.695 | 0.717 |
| Final top 10: share not in the starting top 10 | 0.00 | 0.57 | 0.50 |
| Top 10 kept between rounds (last 10) | 0.98 | 0.68 | 0.92 |
| Memories ever examined | 0.62 | 0.89 | 0.76 |

| Cascade exposure | Fixed ranking | Naive | PBM |
|---|---|---|---|
| Final top 10: true attractiveness | 0.750 | 0.651 | 0.677 |
| Final top 10: share not in the starting top 10 | 0.00 | 0.53 | 0.64 |
| Top 10 kept between rounds (last 10) | 0.98 | 0.28 | 0.31 |
| Memories ever examined | 0.30 | 0.43 | 0.39 |

"Final top 10" is the ranking after all feedback, without exploration or swaps. The fixed ranking also explores, so it keeps slightly less than all of its top 10 between rounds. Estimate error on the same fixed-ranking log: naive 0.523 and PBM 0.238 on PBM logs, 0.651 and 0.605 on Cascade logs.

What this shows on stubs: new memories can now enter, and PBM stays ahead of naive. Learning still ends with a slightly worse top 10 than not learning. A likely reason, untested, is that the stub cosine prior is already close to the stub oracle, leaving little to recover.

**Decisions.** D-030 to D-033.

**Limitations.** PBM cannot correct a memory that was never shown. With γ̂ = 1 for the first rounds, PBM behaves like naive until 20 swapped sessions exist. Not run on real memories or on Colab.

**What the next person needs.**
- Member 4: set `learner_pbm: retrieval.learners:pbm_learner` and `learner_naive: retrieval.learners:naive_learner` in your runner overrides. Your runner passes the true γ only to your stand-in.
- Everyone running an RQ: agree on the ranking rule (D-032) and `min_best` (D-033). `run_loop` defaults changed, so pin the settings in your config.
