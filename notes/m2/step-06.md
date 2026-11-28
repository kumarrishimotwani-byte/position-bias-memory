# Step 6: FAR-lite baseline

**What we are doing.** A retriever that learns to rank memories from measured predictive utility.

**Why.** Learning to rank with no bias correction; the closest competitor in the draft.

**What I built.** `worldmodel/far_lite.py`: `FarLiteRetriever` (Retriever contract), `far_estimate` (EstimatedUtility). NDCG is Member 4's.

**How to check it.** `python -m worldmodel.far_lite`.

**Result (real episodes, seed 7, one run).** NDCG@5: random 0.649, cosine 0.654, FAR-lite 0.710, oracle 1.000. Random is high because about a third of all memories count as useful. FAR-lite's mean error (5.42) is worse than cosine's (5.39).

**Decisions.** D-053.

**What the next person needs.** Do not report these numbers until the predictor is fixed.
