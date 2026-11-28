# Member 4, step 6: experiment runner and plot templates

**What we are doing:** one command that runs a whole experiment from a
config file and produces a results CSV and a figure.

**Why:** every number in the paper must be reproducible from (config, seed),
and all four RQs should share one figure style. Course idea: reproducible
evaluation, with the same protocol for every method compared.

**What I built:**
- `evaluation/runner.py`: config → memories → oracle → feedback → optional
  self-grading noise → learners (naive, PBM, Cascade, LUCID, oracle) →
  metrics at checkpoint rounds → CSV + figure.
- `evaluation/plots.py`: fixed colour and marker per method, direct labels,
  and a STUB banner whenever stub data is used.
- `evaluation/rq3_adapter.py`: the `backend(case, episodes)` that Member 1's
  RQ3 sweep needs.
- `experiments/rq4/smoke.yaml`: a tiny config for the tests.

**How to check it:**
`python -m evaluation.runner --config experiments/rq4/smoke.yaml --out-dir /tmp/smoke`
writes `stub_smoke_metrics.csv` and `stub_smoke.png`. The tests in
`evaluation/test_runner.py` check reproducibility (two runs give identical
numbers) and stub labelling.

**Decisions:** D-018 (Proposed).

**What the next person needs:**
- Member 3: set `overrides: {learner_naive: retrieval...., learner_pbm: ...}`
  in a config to use your learners.
- Member 1: point `backend:` in `experiments/rq3/member1.yaml` at
  `evaluation.rq3_adapter:rq3_backend` once the real roles are in
  components.yaml.

**Update (D-073, review of #7):** the RQ3 adapter now has two paths.
- **Closed loop:** used when the component file has a `loop` role. It runs
  Member 3's `run_loop` with the configured retriever and naive learner, and
  scores the *deployed policy*: the ranking the loop would show next. See
  `evaluation/policy.py`.
- **Replay:** without a `loop` role, the fixed-log path remains. It is always
  labelled stub.
