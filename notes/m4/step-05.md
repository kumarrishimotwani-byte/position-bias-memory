# Member 4, step 5: LUCID-style verifier baseline

**What we are doing:** a baseline that fixes inflated self-grades by
checking the top-credited memories with independent evidence and demoting
the ones that fail.

**Why:** if the agent's own grades are lenient, no click-based correction
can fix them, because the clicks themselves are wrong. Course idea: a click
is not satisfaction; independent judgments beat implicit feedback.

**What I built:** `evaluation/verifier.py`
- `lucid_verify(estimate, verify, n_verify, demotion)` checks the top
  memories and multiplies a failed one's value by `demotion`.
- `oracle_verifier(oracle, noise)` is a noisy stand-in for an independent
  check. At integration it becomes "does Member 2's world model predict
  better with this memory?"

A small example: naive gives memories 1, 2, 3 the values 0.9, 0.8, 0.1. With
`n_verify=2`, memories 1 and 2 are checked. Memory 1 fails, so its value
becomes 0 and memory 2 is now on top.

**How to check it:** `python -m pytest -q evaluation/test_verifier.py`.

**Decisions:** D-016 (Proposed).

**Bug found and fixed (D-017):** the stubs shared one random stream when
given the same seed, which made "random" rankings secretly favour lucky
memories. Fixed on the step 1 branch (PR #1) with a regression test.

**What the next person needs:** Member 2: a `verify(query_id, memory_id)`
built from `prediction_error` plugs straight in.
