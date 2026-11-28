# Step 10 · RQ2 rehearsal on STUBS (step 10 is not done)

**What we are doing.** Running the whole RQ2 comparison, "can we debias it?", on synthetic memories and a synthetic oracle.

**Why.** To have the pipeline, the figure and the rules ready before real inputs arrive. The course idea is comparing ranking methods fairly: same queries, same random numbers, same metric, differences paired by seed. Example: PBM 0.87 and naive 0.85 on one seed is a difference of +0.02; we judge the mean of those differences and its interval.

**What I built.** `retrieval/rq2.py`, `experiments/rq2/rq2_stub.yaml`, `retrieval/test_rq2.py`.

**How to check it.** (about 8 minutes on a laptop)

```sh
python -m pytest -q
python -m retrieval.rq2 --config experiments/rq2/rq2_stub.yaml
```

Outputs in `experiments/rq2/results/`: `stub_rq2_metrics.csv`, `stub_rq2_summary.csv`, `stub_rq2.png`.

**Design.** Fixed in D-036 before the full run. During testing, before that run, a test caught a missing √df factor in the t interval; it was fixed.

**Results (STUB, 20 seeds, not findings).** NDCG@5 of the ranking each method would show after 50 rounds, mixed rule:

| Exposure, starting retriever | No learning | Naive | PBM | Cascade | PBM, true γ |
|---|---|---|---|---|---|
| PBM, cosine | 0.860 | 0.860 | **0.882** | 0.837 | 0.886 |
| PBM, BM25 | 0.272 | 0.559 | **0.619** | 0.497 | 0.618 |
| Cascade, cosine | 0.860 | 0.804 | 0.818 | **0.877** | n/a |
| Cascade, BM25 | 0.272 | 0.494 | 0.549 | **0.567** | n/a |
| No bias, cosine | 0.860 | **0.964** | 0.963 | 0.877 | **0.964** |
| No bias, BM25 | 0.272 | **0.750** | 0.743 | 0.567 | **0.750** |

Verdicts against naive by the D-036 rule, counting both ranking rules (own loop):

| Method | Exposure matches its model | Exposure does not match | No position bias |
|---|---|---|---|
| PBM | helps 4 of 4 | helps 4 of 4 (Cascade exposure) | hurts 1, unclear 3 |
| Cascade | helps 4 of 4 | hurts 3, helps 1 (PBM exposure) | hurts 4 of 4 |

Control: with no position bias, PBM given the true γ equalled naive in all 40 runs (difference 0).

**What to be careful about.**

1. **The same-log comparison disagrees in places.** On one identical log, PBM against naive is "unclear" under PBM exposure with the cosine retriever (−0.002), although its own loop shows +0.022. Cascade under Cascade exposure with cosine is *worse* than naive on the same log (−0.058), although its own loop shows +0.073. So part of the own-loop advantage comes from how the loop uses an estimate, not from the estimate alone. A likely cause, not tested, is the limitation named in D-036: PBM and Cascade count less evidence than naive, so their rankings stay closer to the starting retriever, which on these stubs is good when it is cosine.
2. **Beating naive is not beating no learning.** Under Cascade exposure with cosine, naive (0.804) and PBM (0.818) end below no learning (0.860). This comparison with no learning was not part of D-036.
3. **Estimating γ costs something.** On the same log under PBM exposure with cosine, the true γ helps (+0.010) and the estimated γ does not.
4. **Cascade gives identical scores under Cascade exposure and under no bias.** This is expected: runs share random numbers, the Cascade learner reads only up to the first click, and the first click is the same in both. Checked directly.
5. With a weak starting retriever (BM25, 0.272), every learner gains a great deal; the correction adds a smaller amount on top.
6. Twelve cells per method per comparison set and no correction for multiple comparisons.

**Decisions.** D-036.

**Not done.** FAR-lite (its slot is empty), real memories and oracle, Colab.

**What the next person needs.** For the real run, change `memories` and `oracle` in `experiments/rq2/components.yaml`, set `far_lite`, copy the config and keep the other settings. A saved oracle table needs a small loader, and its memory set must have the same ids. `min_best = 0.02` still needs Member 2's agreement.

---

## Draft results paragraph (STUB numbers: do not paste into the paper)

*The structure to reuse once real results exist; every number and verdict must be replaced.*

> **RQ2: Can the loop be debiased?** We compare no learning, naive click-through rate, position-based (PBM) and cascade corrections over 20 seeds, calling a correction helpful when its paired difference from naive in NDCG@5 has a 95% interval above zero. [STUB] Under position-based browsing, the PBM correction exceeded naive with both starting retrievers (0.882 against 0.860 with cosine; 0.619 against 0.559 with BM25), while the cascade correction fell below it. Under cascade browsing, both corrections exceeded naive, the cascade one by more (+0.073 with either retriever). Without position bias, neither correction helped. These differences were smaller or reversed in some cells when all methods estimated from one shared log, so the advantage depends partly on how the ranking loop uses each estimate.
