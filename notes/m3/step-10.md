# Step 10 · RQ2: can we debias the loop?

**What we are doing.** Comparing no learning, naive click-through rate, the PBM correction, the Cascade correction, FAR-lite and the oracle on real rover memories.

**Why.** It answers whether position-bias corrections recover memory usefulness from biased feedback. The course idea is comparing ranking methods fairly: same queries, same random numbers, differences paired by seed. Example: PBM 0.87 and naive 0.85 on one seed is a difference of +0.02; we judge the mean of those differences and its interval.

**What I built.**
- `retrieval/rq2_inputs.py`: builds, saves, checks and loads the world model's oracle tables and FAR-lite scores.
- `retrieval/rq2.py`: data and loop seeds, the clickable-query measure, parallel runs.
- `experiments/rq2/rq2_real.yaml`, `components_real.yaml`, `inputs/` (20 files with checksums).
- `paper/member3-rq2.tex` and `paper/member3-rq2.png`.

**How to check it.** About 8 minutes with 10 workers.

```sh
python -m sim.dataset generate --output data/member1/episodes.npz
python -m retrieval.rq2 --config experiments/rq2/rq2_real.yaml --workers 10
```

The run reads the saved inputs and does not retrain anything. To rebuild one seed and compare (about 2 to 8 minutes): `python -m retrieval.rq2_inputs verify --seed 10`.

**Design.** D-037, fixed before any method was scored on real data. One correction to the entry (memory and query counts differ by seed) was made before the run. Code, config and input hashes were recorded before the run and matched after it. All 20 input files pass their checksums, and a from-scratch rebuild of seed 10 was identical.

## Results (real episodes, 10 data seeds x 3 loop seeds)

NDCG@5 after 50 rounds, own loop, mixed rule (the main measure):

| Exposure, starting retriever | No learning | Naive | PBM | Cascade | PBM, true γ | FAR-lite |
|---|---|---|---|---|---|---|
| PBM, cosine | 0.373 | 0.524 | **0.532** | 0.486 | 0.529 | 0.401 |
| PBM, BM25 | 0.380 | 0.473 | **0.499** | 0.451 | 0.499 | 0.401 |
| Cascade, cosine | 0.373 | 0.483 | 0.484 | **0.513** | n/a | 0.401 |
| Cascade, BM25 | 0.380 | 0.453 | 0.468 | **0.482** | n/a | 0.401 |
| No bias, cosine | 0.373 | **0.591** | 0.590 | 0.513 | **0.591** | 0.401 |
| No bias, BM25 | 0.380 | **0.548** | **0.548** | 0.482 | **0.548** | 0.401 |

Verdicts against naive (D-036 rule), main measure, mixed rule:

| Method | Exposure matches its model | Exposure does not match | No position bias |
|---|---|---|---|
| PBM | helps 2 of 2 | helps 1, unclear 1 (Cascade exposure) | unclear 2 of 2 |
| Cascade | helps 2 of 2 | hurts 2 of 2 (PBM exposure) | hurts 2 of 2 |
| FAR-lite | | hurts 6 of 6 (all settings) | |

Secondary measures, all reported in `rq2_real_summary.csv`:

- **Blend rule.** PBM helps in 2 of the 4 biased cells and is unclear in 2. Cascade as under the mixed rule.
- **Same log.** PBM helps in all 4 biased cells (+0.004 to +0.007 in NDCG@5). Cascade is unclear under Cascade exposure and hurts under PBM exposure and no bias, so its own-loop gain comes from how the loop uses its estimates.
- **Clickable queries only.** Cascade as above. PBM helps in 5 of 8 biased cells across both rules, hurts in 2 (BM25, blend rule) and is unclear in 1.
- **Kendall τ** stays below 0.05 for every method in every setting. Under the mixed rule in the own loop the click learners are below 0.02 and FAR-lite is at 0.046; under the blend rule the learners reach 0.043. No method recovers the ordering of the whole memory set.
- **Exposure.** Nearly every memory is examined at least once under every method. Retrieval Gini is lower with learning than without (0.28 to 0.30): about 0.18 to 0.25 under the mixed rule and 0.07 to 0.18 under the blend rule. Neither rule concentrates exposure here.
- **Control.** With no position bias, PBM with the true γ equalled naive in all 60 runs.

## What this does and does not show

1. A correction that matches the examination model helps, but little: at most about 6% of the gap between naive and the oracle.
2. Learning from clicks, even biased ones, beats not learning in every cell (naive minus fixed, mixed rule: +0.07 to +0.22).
3. A mismatched correction can be worse than none: Cascade under PBM exposure loses to naive.
4. The FAR-lite comparison is **not like for like**. The click learners are scored on the same queries they collected feedback from; FAR-lite has to generalise from separate training queries. It is also a simplified version of FAR.
5. Clicks are simulated from the same utility used for scoring.
6. The world model barely separates regimes (D-058). Queries that can ever be clicked range from 11 to 136 per seed.
7. Many cells, no correction for multiple comparisons. One same-log cell without bias shows a tiny nominal "helps" for PBM (+0.0006), which is a reminder of this.
8. The numbers come from models trained on one Windows machine; the saved inputs make the run repeatable, not the training identical across machines. Not run on Colab.

**Review of PR #28 (relayed to Member 3, 2026-11-29).** The reviewer reports 206 tests passing, a full rerun on Linux that reproduced every verdict and every quoted number to three decimals (the PBM learner differs by at most 0.0006, put down to floating-point noise in its γ estimate), and identical CSVs before and after Member 1's tie-break commit `0e04ce8`. Member 3 has not repeated the Linux run. The four small points raised are addressed here (D-039):

1. The paper section now includes its figure.
2. Corrections and baselines are drawn in separate panels, each pair sharing one scale.
3. **Estimated against true γ**, PBM exposure, cosine start, mixed rule, own loop. Against naive: estimated +0.0075 [0.0021, 0.0130], true +0.0044 [−0.0012, 0.0101]. A comparison *added after seeing the results*: estimated minus true is +0.0031 [0.0011, 0.0051], ahead on 10 of 10 data seeds. So part of the estimated version's gain there does not come from the right propensities. Why is not tested; one possibility is that a different evidence weight changes how far the ranking stays from the prior (D-036). On the same log the two are close (+0.0071 and +0.0081 against naive).
4. The τ and Gini statements above now say which rule and method they cover.

Member 2 agreed to D-037 in a comment on PR #28 and asked for the uneven seeds to be said aloud: seed 14 has 11 clickable queries and seed 13 has 136, so one seed may move a paired mean. The secondary measure over clickable queries addresses the unclickable queries, not the unequal weight of seeds.

**Decisions.** D-036, D-037, D-039.

**What the next person needs.** Member 4 (reviewer): the check is that results reproduce from the config and the figure supports the paragraph. Member 2: D-037 departs from the saved seed-7 table and needs your agreement.

---

# Appendix: the earlier rehearsal on STUBS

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
