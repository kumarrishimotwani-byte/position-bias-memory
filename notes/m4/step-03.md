# Member 4, step 3: Cascade correction learner

**What we are doing:** estimating how useful each memory really is from
biased feedback, assuming the agent reads top-down and stops at the first
helpful memory (the Cascade model).

**Why:** this is one of the two debiasing methods compared in RQ2; Member 3
builds the other (PBM). Course idea: the Cascade click model, and the fact
that a missing click below the first click is not evidence of irrelevance.

**What I built:**
- `evaluation/cascade.py`
  - `cascade_examination(log)` applies E(1)=1, E(i+1)=E(i)(1−C(i)) in each
    session.
  - `cascade_learner(log, ...)` estimates α = clicks / inferred examinations
    and returns an EstimatedUtility.
- `evaluation/reference_learners.py` holds stand-in naive and PBM learners
  until Member 3's land.

A small example:
- Memory A always sits at rank 1 (clicked 60% of the time) and B at rank 2
  (true attractiveness 50%).
- B is examined only when A isn't clicked, which is 40% of sessions.
- Naive CTR for B is 0.4 × 0.5 = 0.20. Cascade gives 0.50, the true value.

**How to check it:** `python -m pytest -q evaluation/test_cascade.py`. The
tests cover the lecture rule on one session, the worked example above,
accuracy against the true click probability, and the lecture's PBM example
(0.40 / 0.80 = 0.50).

**Decisions:** D-014 (Proposed).

**Surprise, reported rather than tuned away:** on stub data, Cascade's
estimates are much more accurate than naive CTR. But when the logging ranker
is already good, naive CTR scores *higher* on Kendall τ: its position penalty
happens to agree with true relevance, while Cascade has few examinations at
low ranks. With a random logging ranker, Cascade clearly wins (τ ≈ 0.60 vs
0.07). This needs checking on real data, and it means RQ2 and RQ4 should
report both ranking and accuracy metrics.

**What the next person needs:** Member 3 should compare their PBM learner
against `cascade_learner` with the same `(query_ids, memory_ids)` grid.
