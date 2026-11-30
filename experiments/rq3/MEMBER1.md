# RQ3 sensitivity sweep

Vary retrieval cutoff `k`, the PBM examination exponent `eta` in
`P(examine rank i) = i**(-eta)`, and the terrain regime schedule.
Compare the mean paired difference in prediction error between the naive
feedback ranking and the oracle ranking. Positive values are worse for
the naive method. Error bars show the sample standard deviation of the
paired seed differences. The CSVs retain both methods' scores and seeds.

The grid includes a single-item cutoff, uniform examination, and a
fixed-regime control. Each seed and regime schedule reuses the same
simulator episodes across all cutoff and decay settings.
Compare the two recurring schedules to study shift timing at the same
regime mix. The static-clear control also changes that mix, so its contrast
with a shifting schedule combines timing and regime composition.

## Team run

`member1.yaml` configures the chronological benchmark proposed in D-041.
One prediction model and embedder are trained on a separate simulator
map with all three regimes (seed 2026) and frozen for every evaluation.
The first eight episodes warm up the memory pool. Each later batch uses
the memory windows from completed batches and up to two queries per
episode. The team cosine retriever, naive learner and PBM loop see the
same queries for 50 feedback rounds within a batch. The next batch starts
with its own query-specific estimates. This measures performance under
chronological memory availability, without estimating transfer of learned
relevance to previously unseen queries.

The frozen model scores both the deployed naive ranking and the oracle
ranking using latent mean squared error. Oracle utility is the reduction
in error from adding one memory. The run compares sampled entries in each
batch against direct singleton scoring and reports no-memory and seeded
random controls. For larger cutoffs, the marginal oracle ranks individual
memories and can select a set whose joint effect is weaker than another set.

The current episode generator holds the route policy fixed across regimes.
Shifts change the active-hazard state feature. Goal and hazard outcomes from
these open-loop episodes describe the dataset. A task-success comparison
between ranking methods requires rollouts in which retrieved predictions
actually influence route choices.

```sh
python -m sim.rq3 --config experiments/rq3/member1.yaml --output-dir experiments/rq3/results
```

## Results

The grid produced 162 method records and 27 summary rows. The naive
ranking had higher latent error than the marginal oracle in all 81 paired
cases. At cutoffs 3 and 8, the mean gap widened as examination decay rose
in every schedule. At cutoff 1, the gap was identical across decays, as
expected for rank-one examination.

The two shifting schedules differed by at most 0.26 latent MSE in their
mean gaps. This is a descriptive comparison across three simulator seeds.

The oracle beat seeded random and empty context in all 81 cases. Between
90.6% and 96.7% of queries had an eligible memory whose marginal utility
exceeded 0.02. The maximum sampled discrepancy between batched and direct
singleton checks was 0.0000992 latent MSE. A rerun at cutoff 3 and decay
1.6 reproduced all 18 corresponding method records exactly.

The run used Windows CPU, Python 3.14.6, PyTorch 2.15.0+cpu, NumPy 2.5.2,
and two PyTorch threads. The figure and both CSVs are in `results/`.

## Workflow check

```sh
python -m sim.rq3 --config experiments/rq3/member1-stub.yaml --output-dir data/rq3-stub
```

This runs the supplied synthetic memory, oracle, feedback, and prediction
stubs plus a raw-CTR plumbing baseline. The scorer check uses open-loop
simulator episodes and is the same for both methods. The synthetic feedback
has a fixed ranking. Its plots and scores can verify the sweep and output
format only. In particular, the two shifting schedules have the same
regimes and the synthetic feedback stub does not model their timing.
The feedback stub keeps a fixed top-`k` candidate set and the prediction
stub sorts utility gains internally. Examination can change without
changing the plotted prediction-error gap.

Member 4's adapter is on `main` through PR #7. To exercise its replay
path, copy the stub config and set
`backend: evaluation.rq3_adapter:rq3_backend` in the copy. Keep
`source: stub` for that check. The chronological benchmark computes its
own oracle tables from the frozen model and each batch's eligible memories.
