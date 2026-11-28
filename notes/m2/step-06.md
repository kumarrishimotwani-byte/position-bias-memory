# Step 6: FAR-lite baseline

**What we are doing.** A retriever that learns to rank memories from measured predictive utility.

**Why.** Learning to rank with no bias correction; the closest competitor in the draft.

**What I built.** `worldmodel/far_lite.py`: `FarLiteRetriever` (Retriever contract), `far_estimate` (EstimatedUtility). NDCG is Member 4's.

**How to check it.** `python -m worldmodel.far_lite`.

**Result (real episodes, seed 7, one run, Member 2's laptop).** NDCG@5: random 0.557, cosine 0.553, FAR-lite 0.542, oracle 1.000. FAR-lite does not beat random on NDCG, although its mean error (4.04) is lower than cosine's (4.15). On the agent's machine FAR-lite scored 0.710 against 0.649 for random, so this result does not hold across machines.

**Decisions.** D-053.

**What the next person needs.** Do not report these numbers until the predictor is fixed.
