# Step 8: integration on real episodes

**Status: done. The oracle table is published, with the limitation below stated (D-058).**

**What we are doing.** Running the whole world model on Member 1's real rover episodes and
publishing the oracle utility table the other members need.

**Why.** Every later number, mine and Member 3's and Member 4's, is measured against this
table, so it has to be built from real episodes and its weaknesses have to be known.

**What I built.** `worldmodel/integrate.py`, `experiments/rq1/components.yaml`, and the
published outputs in `experiments/rq1/results/`.

**How to check it.** `python -m worldmodel.integrate`, then
`python -m worldmodel.oracle experiments/rq1/worldmodel_chosen.yaml`, or `bash run_step9.sh`
for everything at once.

**Result (real episodes, seed 7, Member 2's laptop).** 144 episodes give 141 memories and
170 queries. The table has 35.6% useful pairs (u > 0.02) and 10.9% harmful ones, and 51.8%
of queries have no useful memory at all.

| context | mean latent error | median latent error |
|---|---|---|
| no memory | 4.5717 | 0.4932 |
| random 5 | 4.1593 | 0.1912 |
| oracle top 5 | 3.5029 | 0.1340 |
| oracle bottom 5 | 5.4819 | 0.8324 |

Retrieval therefore matters: the best five memories beat the worst five by a wide margin.
That comparison is partly circular, since the oracle is defined from this same error.

**The limitation.** The model barely distinguishes regimes. Mean utility is 0.469 for
memories from the query's own regime against 0.299 for other regimes, but among older
phases the share of useful memories is 0.364 for the same regime and 0.340 for a different
one, a gap of only 0.024. Across three data seeds that gap averaged +0.005 and was negative
for one seed. The table is a sound measurement of what each memory does to this model's
prediction; it is not evidence that memories are regime-specific. Nobody should use it for
a claim about regimes.

**The fix we tried, and rejected (D-056).** Adding a hazard-flag target to the latent was
judged by a rule fixed before the run, on validation queries only: the same-minus-other
regime gap had to be positive for every data seed and beat the current model on average.
It raised the mean gap (+0.025 against +0.005) but was negative for seed 8 (-0.036), so the
rule rejected it and the model was left unchanged. Earlier attempts on the agent's machine
(a LayerNorm latent, and four times the episodes) were also not adopted.

**Decisions.** D-055 is superseded by D-058. D-056 records the rejected change.

**What the next person needs.** Load `experiments/rq1/results/oracle_utility.npz` with
`contracts.oracle.OracleUtility.load`. Quote the error table freely; do not quote the
regime split as a finding. Results differ between machines with the same seed, so rerun
rather than copying numbers from these notes.
