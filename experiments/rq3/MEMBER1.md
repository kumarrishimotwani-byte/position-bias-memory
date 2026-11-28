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

Set `backend` in `member1.yaml` to the adapter for the integrated
experiment runner. It receives `(case, episodes)`, with `episodes` a
list of real `contracts.Episode` records. Use `case.k` and
`case.examination_decay` for retrieval and PBM exposure, and
`case.seed` and `case.rounds` for feedback learning. Build the memories
and oracle on those episodes, use the team feedback learner and evaluation
runner, and evaluate both rankings on the same query split. Return
`case.record(method, {"prediction_error": error}, source="real")` for
each of `naive` and `oracle`, using the same prediction-error definition
for both. Include the scorer's `task_success` metric if the downstream
runner produces policy rollouts for each ranking.

The current episode generator holds the route policy fixed across regimes.
Shifts change the active-hazard state feature. Goal and hazard outcomes from
these open-loop episodes describe the dataset. A task-success comparison
between ranking methods requires rollouts in which retrieved predictions
actually influence route choices.

The current team retrieval loop sees all supplied queries every round.
Comparing two pooled corpora can test how their composition affects a
fixed evaluation, but interpreting regime frequency as temporal adaptation
requires controlling when memories become available and which queries are
active. Keep prediction error comparable across schedules by using a
shared frozen model or an agreed, fixed evaluation scale. See D-040.

```sh
python -m sim.rq3 --config experiments/rq3/member1.yaml --output-dir data/rq3
```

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

To check the connection to Member 4's runner after it is available in your
checkout, copy the stub config and set
`backend: evaluation.rq3_adapter:rq3_backend` in the copy. Keep
`source: stub` for that check. Member 2's checksummed seed-7 oracle in
PR #24 belongs to a fixed corpus. The real sweep needs evidence that the
oracle is valid across the configured schedules, plus a closed-loop
adapter that supplies Member 3's memory set, retriever, and learner.
