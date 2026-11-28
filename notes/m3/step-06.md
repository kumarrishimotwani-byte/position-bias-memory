# Step 6 · Naive feedback learner

**What we are doing.** Estimate each memory's value as its raw click-through rate.

**Why.** It is the baseline that treats a click as relevance. The course idea is CTR as a naive implicit-feedback signal: a memory nobody looked at is counted the same as one that did not help.

Example: A (true value 0.45) sits at rank 1 and gets 45 clicks in 100 showings. B (true value 0.60) sits at rank 2, is examined half the time and gets 30. Naive estimates 0.45 and 0.30, and ranks the better memory lower.

**What I built.** `naive_learner` in `retrieval/learners.py`: clicks / impressions, NaN where never shown.

**How to check it.** `python -m pytest -q retrieval/test_learners.py` (the example above is a test). Results in the loop are in the step 7 note.

**Decisions.** D-029.

**What the next person needs.** Call `naive_learner(log, query_ids, memory_ids, upto_round=None)`. Member 2: this and `run_loop` replace the mock loop in `worldmodel/rq1.py`. `run_loop` ranks every query every round over a fixed memory set; it does not yet add memories over time or sample queries, which your protocol does.
