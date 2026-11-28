# Step 3: prediction_error and the panel

**What we are doing.** One function for the error with the top-k memories of a ranking, and a panel showing predicted vs true next position.

**Why.** Downstream effectiveness: what ranking quality does to the end task.

**What I built.** `worldmodel/error.py`, `worldmodel/panel.py` (`render(frame_state, ax)`).

**How to check it.** `python -m worldmodel.error`. With Member 1's demo: use `--components experiments/rq1/components.yaml`.

**Decisions.** D-051 (order inside the top-k has no effect).

**What the next person needs.** The demo episode may be one the predictor trained on, so the panel is an illustration, not a test. The title does not show the drive's data split.
