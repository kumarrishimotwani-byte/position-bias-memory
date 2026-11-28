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

**Decisions.** D-030.

**Limitations.** PBM cannot correct a memory that was never shown. With γ̂ = 1 for the first rounds, PBM behaves like naive until 20 swapped sessions exist. Not run on real memories or on Colab.

**What the next person needs.**
- Member 4: set `learner_pbm: retrieval.learners:pbm_learner` and `learner_naive: retrieval.learners:naive_learner` in your runner overrides. Your runner passes the true γ only to your stand-in.
- Everyone running an RQ: settle the D-026 score first.
