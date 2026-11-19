# Step 5 · Task-success scorer

**What we are doing.** Score rover rollouts using whether the rover reached its intended goal and how many hazard hits occurred.

**Why.** This measures downstream rover performance. A drive that reaches its destination after crossing two hazardous steps records a goal reached, two hazard hits, and a failed task.

**What I built.** `sim/scorer.py` exposes `score(rollout, seed=0)` for a shared Episode and `score_path(positions, goal, active_hazards)` for a coordinate rollout. Each returns `goal_reached`, `hazard_hits`, `success`, and `source`. The scorer keeps the shared stub's optional seed argument for compatibility and computes the outcome from the rollout.

**How to check it.** Run `python -m pytest -q sim/test_scorer.py`. This checks unfinished drives and repeated hazard hits.

**Decisions.** Success requires the goal plus zero hazard hits. Count each hazardous post-start visit, including repeated visits to the same cell (D-009).

**What the next person needs.** When scoring a contract Episode, provide its observed goal and hazard flags. When scoring an external coordinate path, provide the intended goal and active cells explicitly.
