# Member 4, step 10: RQ4 (which bias is the culprit?)

**What we are doing:** switching exposure bias and self-grading bias on and
off independently, and measuring how much each one damages the memory
ranking.

**Why:** the closest paper (Memory Reward Inflation) blames self-grading for
the feedback loop; our project blames exposure. RQ4 separates the two.
Course ideas: the examination hypothesis, and that a click is not
satisfaction.

**What I built:**
- `evaluation/rq4.py`: the runner plus a per-seed paired damage table.
- `experiments/rq4/stub.yaml`: the 2×2 design plus two reinforced-grader
  conditions.
- `experiments/rq4/README.md`: the commands, the stub table and the caveats.
- `custom:kendall_tau_shown` in `evaluation/metrics.py`.

**How to check it:** `python -m evaluation.rq4 --config experiments/rq4/stub.yaml`
reproduces `experiments/rq4/results/stub_rq4_*` exactly; the seeds are fixed.

**Decisions:** D-019 (Proposed). After the first run I added the
reinforced-grader conditions and τ on shown memories. Both are reported
alongside the original design; nothing was tuned.

**Status: open-loop replay on stubs, not a result.**
- The feedback stub has a fixed ranking, and grades are corrupted after the
  log is built, so corrupted clicks never change later rankings.
- PBM gets the true γ, and the verifier uses the oracle.
- The mechanisms in the README must be re-checked once Members 2 and 3's
  components land and round-level injection is wired in.

**Corrections:**
- **D-070:** the familiarity-biased grader saturated to "everything examined
  is helpful" as the log grew. The bounded version gives NDCG damage 0.033,
  far below exposure bias (0.137).
- **PBM claim withdrawn:** under familiarity-biased combined bias PBM and
  naive are now equal (0.595 vs 0.597). The earlier "PBM falls below naive"
  came from the saturated grader.

**What the next person needs:**
- The real run needs Member 3's loop (step 5) and learners (steps 6–7), and
  Member 2's real oracle (step 8).
- Then copy `stub.yaml` to `real.yaml` and rerun.
