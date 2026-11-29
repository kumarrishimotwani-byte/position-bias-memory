# Member 4, step 4: noisy self-grading injector

**What we are doing:** adding controlled "lying" to the feedback. The agent
grades its own memories, and a lenient grader says a memory helped when it
didn't.

**Why:** RQ4 asks which bias hurts more: exposure (position) bias or noisy
self-grading. To separate them we need a dial for each. Course idea: a
click is not satisfaction; implicit feedback is noisy.

**What I built:** `evaluation/bias_injection.py`, with
`inject_self_grading(log, leniency, harshness, reinforce, seed)`. A small
example: with leniency 0.3, each examined memory that did *not* help is
still marked helpful 30% of the time. Unexamined rows never change.

**How to check it:** `python -m pytest -q evaluation/test_bias_injection.py`.
The tests check that zero noise changes nothing, that only the intended rows
flip at the intended rates, and that reinforce inflates frequently retrieved
memories more.

**Decisions:** D-015 (Proposed).

**What the next person needs:** the injector takes any FeedbackLog, so it
works unchanged on Member 3's real loop logs.
