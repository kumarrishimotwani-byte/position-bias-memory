# Step 5: utility report

**What we are doing.** Counting useful memories per regime and phase.

**Why.** It should show that old memories become useful again when a regime returns.

**What I built.** `worldmodel/utility_report.py`.

**How to check it.** `python -m worldmodel.utility_report`.

**Result (real simulator episodes, seed 7).** It does NOT show that. Among older phases, 0.323 of memories are useful whether the phase has the same regime as the query or a different one.

**Decisions.** "Useful" means u > 0.02 (D-052).

**What the next person needs.** Treat this as an open problem, not as evidence against the idea: the predictor itself is weak (step 8).
