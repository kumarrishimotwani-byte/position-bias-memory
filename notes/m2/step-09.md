# Step 9: RQ1, does the loop hurt?

**Status: NOT DONE.** Only a harness with a MOCK loop; waits for Member 3's steps 5 and 6 and for step 8 to be fixed.

**What we are doing.** Comparing naive feedback learning with the oracle ranking over time.

**Why.** The rich-get-richer effect.

**What I built.** `worldmodel/rq1.py`: writes a FeedbackLog and MetricsRecords using Member 4's metrics.

**How to check it.** `python -m worldmodel.rq1`.

**MOCK run (not a result).** Mean error: naive 5.09, cosine 4.99, oracle 4.67. Naive minus cosine grows from +0.02 (first half) to +0.17 (second half). Do not read this as an answer to RQ1: the predictor is weak and the loop is a stand-in.

**Decisions.** D-027.

**What the next person needs.** Replace `MockLoop` with Member 3's loop and learner.
