# Member 4, step 9: integration (partial) and closed-loop RQ4

**What we are doing:** plugging the team's real components into the
evaluation. Only Member 3's feedback loop is ready, so that's what this step
integrates.

**Why:** the replay RQ4 couldn't show a feedback loop at all, because bad
grades never changed what was shown next. Course idea: the popularity
feedback loop, where ranking → exposure → clicks → ranking.

**What I built:**
- `evaluation/closed_loop.py`: every method learns *inside* Member 3's
  `run_loop`, with self-grading noise applied each round.
- `experiments/rq4/stub_closed_loop.yaml`: the same six conditions as the
  replay.
- `naive_fixed`: the same loop with the ranking frozen, so naive vs
  naive_fixed measures what the loop itself adds.
- Merged Member 3's steps 1–5 into this branch.

**How to check it:**
`python -m evaluation.rq4 --config experiments/rq4/stub_closed_loop.yaml`
reproduces `experiments/rq4/results/stub_rq4_closed_loop_*` (about 1 minute).
`evaluation/test_closed_loop.py` checks the labels, reproducibility, and that
corrupted grades change later rankings.

**Decisions:** D-071 (closed loop) and D-070 (a bug fix found here: the
familiarity-biased grader saturated to "everything is helpful").

**Results (stub data, not findings), scoring each policy's deployed ranking
(D-073):**
- Without bias, learning from feedback beats the frozen ranking (0.945 vs
  0.859).
- With position bias the adaptive policy falls below the frozen ranking
  (0.725), and further with both biases (0.647).
- PBM recovers much of the damage (0.826; 0.751).
- Position bias costs 0.221, against 0.034 for uniform grading.
- A previous version claimed the loop "amplifies damage 3–4×". It scored the
  learners' raw estimates, not the deployed rankings, and is withdrawn (review
  of #18). See `experiments/rq4/README.md`.

**Not done (blocked):**
- Member 2's real memories and oracle: their step 8 notes say not to use
  the table yet.
- Member 3's estimated-γ PBM learner (their step 7).
- An independent verifier from Member 2's world model.
