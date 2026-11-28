# Step 5: utility report

**What we are doing.** Counting useful memories per regime and phase.

**Why.** It should show that old memories become useful again when a regime returns.

**What I built.** `worldmodel/utility_report.py`.

**How to check it.** `python -m worldmodel.utility_report`.

**Result (real episodes, seed 7, Member 2's laptop).** Weak and not stable. Among older phases, the share of useful memories is 0.364 for the same regime and 0.340 for a different one. On the agent's machine the same code and seed gave 0.323 for both.

**Decisions.** "Useful" means u > 0.02 (D-052).

**What the next person needs.** Treat this as an open problem, not as evidence against the idea: the predictor itself is weak (step 8).
