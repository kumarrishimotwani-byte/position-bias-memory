# Step 4 · Exposure model

**What we are doing.** Simulate which ranks the agent looks at, and which memories it then credits.

**Why.** This is where position bias is created. The course idea is the examination hypothesis (a click needs examination and attractiveness), with two models: PBM, where rank i is examined with probability γ_i = 1/i^η, and Cascade, where the agent reads from the top and stops at the first click, E(i+1) = E(i)(1 − C(i)).

Example with attractiveness 0.2, 0.8, 0.5 and η = 1:

| Rank | α | PBM examined | PBM click | Cascade examined | Cascade click |
|---|---|---|---|---|---|
| 1 | 0.2 | 1.00 | 0.20 | 1.00 | 0.20 |
| 2 | 0.8 | 0.50 | 0.40 | 0.80 | 0.64 |
| 3 | 0.5 | 0.33 | 0.17 | 0.16 | 0.08 |

**What I built.** `retrieval/exposure.py`: `attractiveness` (oracle utility to α), `pbm_gamma`, `examination_probability` (exact values) and `simulate_session` (random draws). Tests in `retrieval/test_exposure.py`.

**How to check it.** `python -m pytest -q retrieval/test_exposure.py` reproduces the table and checks that 40,000 simulated sessions agree with the exact probabilities.

**Decisions.** D-025: α = max(0, utility) / largest utility, so unhelpful memories are never clicked. Alternatives were the stub's min-max rescaling and rescaling per query.

**Limitations.** Each memory's attractiveness is independent of what else is shown, although the world model reads the top k together. One very large real utility would make other clicks rare; check this on Member 2's oracle table.

**Seen on a real table (review of Member 2's step 4, commit `4bc8953`).** Member 2's unpublished table has utilities from −42 to 44 with a median of 0. Dividing by the largest value (the D-025 formula) leaves only 4.7% of queries with any memory clicked with probability above 0.1; 20 rounds at k = 5 gave 81 clicks in 3,400 sessions. The risk named above is real for this table, and the α mapping needed changing.

**Changed (D-033).** α = max(0, utility) / largest utility *for that query* is now the default (`alpha_scale="query"`); `"table"` keeps the first formula. Example: for a query with utilities −1, 0, 2 the attractiveness is 0, 0, 1, whatever other queries contain. On the same table, same loop settings:

| Setting | Queries with some α > 0.1 | Clicks in 3,400 sessions |
|---|---|---|
| Whole table (old) | 4.7% | 81 |
| Per query, `min_best=0` (default) | 77.6% | 4,585 |
| Per query, `min_best=0.02` | 42.4% | 2,175 |

Of 170 queries, 38 have no positive utility and 60 have a best utility between 0 and 0.02. With `min_best=0` those 60 give full-strength clicks to what Member 2 would call useless memories. Member 3 set `min_best: 0.02`, their threshold, in `experiments/rq2/learners_mixed.yaml`; Member 2 has not yet agreed, and the `run_loop` default stays 0. Per-query scaling also removes differences in usefulness between queries.

**After review (D-034).** If no query has a useful memory, for example on a small time slice, α is now 0 everywhere and the loop records examinations with no clicks. It used to stop with an error. `eta`, `n0`, `weight` and `min_best` must be finite.

**What the next person needs.** α and γ belong to the simulated environment. Learners must not read them.
