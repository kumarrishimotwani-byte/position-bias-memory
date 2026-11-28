# DECISIONS.md

Append only, newest at the bottom. One entry per decision or change to the
plan.

## Entry format
### D-XXX: short title
- Date:
- By: member and agent
- Status: Proposed | Accepted | Superseded by D-YYY
- Context: what question or problem came up
- Decision: what we chose
- Alternatives: what else we considered
- Impact: files, contracts or members affected
- Commit: hash

## Entries

### D-001: Project topic
- Date: 2026-11-01
- Status: Accepted
- Context: a literature search found no work applying click-model debiasing
to the memory retrieval of a world-model agent. The closest papers are FAR,
MemRL, Memory Reward Inflation and CoRocchio.
- Decision: study position bias in retrieval-augmented world-model memory.
- Alternatives: PageRank for debris removal; BPE and Zipf analysis of robot
trajectories.
- Impact: whole project.

### D-002: Ground truth from simulation
- Date: 2026-11-01
- Status: Accepted
- Decision: use a simulated Mars-like rover world, so the true utility of
every memory (the oracle) can be computed and used to score each method.
- Impact: Member 1 builds the simulator; Member 2 builds the oracle utility.

### D-003: Research questions
- Date: 2026-11-01
- Status: Accepted
- Decision: RQ1 does the loop hurt; RQ2 can we debias it; RQ3 when does it
matter; RQ4 which bias is the culprit, exposure or self-grading.
- Impact: Members 2, 3, 1 and 4 run RQ1 to RQ4 respectively.

### D-004: Parallel work on frozen contracts
- Date: 2026-11-11
- Status: Proposed
- Decision: seven fixed contracts, four subsystems built against stubs,
integration pair by pair, and a review ring (1 by 2, 2 by 3, 3 by 4, 4 by 1)
at checkpoint steps.
- Impact: all members; contracts/ changes only through a new entry.

### D-005: Tie the retrieval side to course topics
- Date: 2026-11-11
- Status: Proposed
- Decision: tokenise memory windows with BPE and search them with BM25 over
an inverted index, report the Zipf exponent of retrieval frequency, and treat
a PageRank graph retriever as an optional stretch.
- Alternatives: cosine and learned retrievers only.
- Impact: Member 3 steps 1 to 3; Member 4 step 2.

### D-006: Field-level contract definitions and stub set
- Date: 2026-11-11
- By: Member 4 and agent (step 1)
- Status: Proposed (all four members must approve before it is Accepted)
- Context: the guidelines name the seven contracts but not their fields.
Step 1 had to choose field names, types and file formats so stubs could run.
- Decision:
  - Contracts are Python dataclasses in contracts/, one file each, with a
    validate() method and npz/CSV save and load. Every object carries
    source = "real" | "stub" so stub outputs are always labelled.
  - Episode: states (T+1, state_dim), actions (T, action_dim), hazard_hits
    (T,), goal_reached, regime_id, terrain_seed.
  - Memory and query: a Memory is a window (states, actions) plus an
    embedding; a Query is the current state, action, embedding and the true
    next state. Both live in a MemorySet.
  - Oracle utility: dense (n_queries, n_memories) matrix, definition
    "error_drop_vs_empty" = error(no memory) - error(with this memory).
  - Retriever: protocol with fit(MemorySet) and retrieve(Query, k) -> Ranking
    (ids best first, non-increasing scores).
  - Feedback log: one row per impression (round, query_id, rank, memory_id,
    examined, click, swapped). click is 0/1 and is 0 for unexamined memories,
    as in a real click log. examined is the simulator's hidden truth, kept
    only for tests and analysis; learners must not read it.
  - Estimated utility: same grid as the oracle, NaN where there is no
    evidence, plus impression counts.
  - Metrics: MetricsRecord (method, round, k, values dict, config, seed,
    source) saved as CSV; standard metric names listed in contracts/metrics.py.
  - experiments/components.yaml maps each role to an implementation, so a
    stub is swapped for the real component by changing one line.
  - Demo panels use the provisional interface render(frame_state, ax); Member 1
    may redefine it in demo/ step 6.
- Alternatives: pydantic models (extra dependency); a sparse oracle table
(only needed if the memory store gets large); exposing examination to
learners (rejected: real click logs never show it).
- Unverified: these fields are not yet checked against the Task Tracker
table. Fix any mismatch before this entry is Accepted.
- Impact: contracts/, stubs/, tests/, experiments/components.yaml; all members.
- Commit:

### D-013: Metric definitions
- Date: 2026-11-20
- By: Member 4 and agent (step 2)
- Status: Proposed
- Context: NDCG, Kendall tau and the loop metrics each have several common
  variants, and graded oracle utility can be negative.
- Decision: NDCG@k uses linear gain = oracle utility clipped at 0 and the
  log2(i+1) discount; queries with no positive utility are skipped (NDCG is
  undefined there). Kendall tau is tau-b over all memories for each query,
  with memories that have no estimate tied below every estimated one.
  Gini and the Zipf exponent use retrieval counts (times shown in the
  top-k), including zeros for Gini; Zipf is a least-squares log-log fit over
  memories shown at least once. share_examined reads the log's hidden
  `examined` column, which is allowed for evaluation but not for learners.
- Alternatives: exponential gain 2^u - 1; tau over observed memories only;
  counting examinations instead of retrievals for Gini.
- Impact: evaluation/metrics.py; every RQ figure.
- Commit:

### D-014: Cascade estimator and reference naive/PBM learners
- Date: 2026-11-20
- By: Member 4 and agent (step 3)
- Status: Proposed
- Context: the Cascade learner needs comparison partners, and RQ4 needs
  naive and PBM estimates before Member 3's steps 6 and 7 land.
- Decision: the Cascade learner infers examination from clicks with
  E(1) = 1 and E(i+1) = E(i)(1 - C(i)) per (round, query) session, and
  estimates alpha = clicks on examined impressions / inferred examinations.
  Clicks after the first one in a session are ignored, as the model says.
  `evaluation/reference_learners.py` holds stand-in naive (CTR) and PBM
  (clicks / sum of gamma(rank)) learners. PBM is given the TRUE simulator
  gamma, so it is a best case. They are replaced by Member 3's learners
  through the runner config.
- Alternatives: the DBN click model; putting the stand-ins in stubs/
  (rejected: stubs/ changes need all four members).
- Observed (stub data, unverified on real data): Cascade estimates are far
  closer to the true attractiveness than naive CTR. On Kendall tau, though,
  naive can beat Cascade when the logging ranker is already good, because
  naive's position penalty then mirrors true relevance. With an
  uninformative logging ranker, Cascade wins clearly. RQ2 and RQ4 should
  report both ranking and calibration metrics.
- Impact: evaluation/cascade.py, evaluation/reference_learners.py; Member 3
  (RQ2 comparison).
- Commit:

### D-015: Self-grading noise model
- Date: 2026-11-20
- By: Member 4 and agent (step 4)
- Status: Proposed
- Context: RQ4 needs self-grading bias that can be switched on and off
  independently of exposure bias.
- Decision: corrupt clicks only on examined rows. Leniency flips an
  examined non-click to a click (false "helped"), harshness flips a click
  to a non-click, and an optional reinforce term raises leniency with
  log(1 + prior retrievals) of the memory, a grader that trusts familiar
  memories. Exposure bias stays controlled by the examination model (eta).
- Alternatives: noise on unexamined rows too (rejected: it breaks the
  Feedback contract); utility-dependent grader noise.
- Impact: evaluation/bias_injection.py; RQ4.
- Commit:

### D-016: LUCID-style verifier baseline
- Date: 2026-11-20
- By: Member 4 and agent (step 5)
- Status: Proposed
- Context: the proposal lists a verifier-based demotion "in the spirit of
  LUCID" as a baseline; it needs an independent signal, not clicks.
- Decision: for each query, verify the n_verify highest-estimated memories
  with verify(query_id, memory_id) -> bool, and multiply a failed memory's
  value by `demotion` (default 0). In experiments the verifier is a noisy
  check of oracle utility > 0; at integration it becomes Member 2's
  prediction-error test (error without the memory > error with it).
- Alternatives: verifying a random sample; re-weighting instead of demoting.
- Observed (stub data): with lenient grading (0.6), the verifier raises
  NDCG@5 from 0.535 to 0.578 (rank_noise 1.0) and from 0.287 to 0.371
  (random ranker). It changes nothing when the logging ranker shows only
  useful memories.
- Impact: evaluation/verifier.py; RQ2/RQ4 baselines.
- Commit:

### D-017: Independent random streams in stubs
- Date: 2026-11-20
- By: Member 4 and agent
- Status: Proposed (stubs/ change; needs all four members)
- Context: stubs seeded with the same `seed` drew identical random numbers,
  so the feedback stub's ranking noise equalled the oracle stub's utility
  noise. A "random" ranker then picked exactly the luckiest memories.
- Decision: each stub salts its generator, default_rng([seed, salt]), with
  a distinct salt; there is a regression test in tests/test_stubs.py. Stub
  outputs for a given seed change; real components are unaffected.
- Impact: stubs/*; Member 1's RQ3 stub check numbers will shift slightly.
- Commit: on branch m4/step-01-skeleton

### D-018: Experiment runner, plot style and RQ3 adapter
- Date: 2026-11-20
- By: Member 4 and agent (step 6)
- Status: Proposed
- Context: every RQ must regenerate from a config with fixed seeds, in one
  figure style, and Member 1's RQ3 sweep needs a backend(case, episodes).
- Decision:
  - `python -m evaluation.runner --config experiments/<rq>/<name>.yaml`
    runs memories -> oracle -> feedback -> optional self-grading ->
    learners -> metrics at checkpoint rounds. It writes
    `experiments/<rq>/results/[stub_]<name>_metrics.csv` and a figure.
  - Components come from experiments/components.yaml plus per-config
    `overrides`; naive and PBM default to the D-014 stand-ins. Output is
    prefixed `stub_` and the figure title says STUB whenever a stub is used.
  - Plots use one fixed colour, marker and line style per method, validated
    for colour-vision deficiency. Every line gets a direct end label and a
    marker, since two colours are low contrast; there are never dual axes.
  - `evaluation.rq3_adapter:rq3_backend` implements Member 1's backend
    contract and labels its records "stub" while any role is a stub, so
    Member 1's sweep refuses it for a real run.
- Alternatives: notebook-only experiments (not reproducible); Hydra configs
  (extra dependency).
- Impact: evaluation/runner.py, plots.py, rq3_adapter.py; experiments/rq4/;
  Member 1 RQ3 integration.

### D-019: RQ4 design additions after the stub workflow check
- Date: 2026-11-20
- By: Member 4 and agent (step 10)
- Status: Proposed
- Context: the first 2 x 2 stub run showed that uniform leniency is
  order-preserving (CTR -> l + (1-l) rel), so it barely changes rankings, and
  that Kendall tau over all memories is dominated by ties among never-shown
  memories.
- Decision: keep the 2 x 2 design and add two conditions with a
  familiarity-reinforced grader (reinforce = 1.0, D-015). Report all six.
  Add `custom:kendall_tau_shown` (tau over the memories shown for each
  query) next to the all-memory tau. Nothing was removed or re-tuned.
- Alternatives: change leniency until self-grading "matters" (rejected:
  tuning toward a result).
- Impact: experiments/rq4/stub.yaml, evaluation/metrics.py, evaluation/rq4.py.
- Commit:

### D-020: Review fixes to evaluation interfaces (PRs #6–#9)
- Date: 2026-11-28
- By: Member 4 and agent
- Status: Proposed
- Context: Member 1's and Member 2's reviews found checkpoint leakage,
  provenance gaps, a signed-demotion bug, learner-config overrides, a
  non-portable temp path and an early-frame panel bug.
- Decision:
  - compute_metrics scores loop metrics on rounds <= estimate.round when
    estimate.round >= 0.
  - The D-014 stand-in learners always label estimates "stub".
  - Provenance is derived from every object a run uses, not only module
    names: the RQ3 adapter checks the memory set, oracle, log and estimates
    it gets back, and RQ4 labels each damage row from both sides of the
    comparison.
  - The RQ3 adapter passes episodes to any non-stub memories factory, and
    a non-stub factory that cannot take them is an error.
  - Reference learners are defaults only; configured learners are not
    overwritten, and the true gamma goes only to the reference PBM.
  - Verifier demotion uses v - (1 - demotion)|v|, which equals v * demotion
    for v >= 0 and never raises a negative score.
  - The panel uses the OS temp directory and stays empty before the first
    checkpoint.
  - The RQ4 README describes the current run as an open-loop replay (fixed
    ranking, post-hoc grade corruption, true gamma, oracle-based verifier)
    and lists the wiring the closed-loop comparison needs. It also corrects
    the PBM-below-naive claim: that holds only under reinforced combined bias.
- Impact: evaluation/metrics.py, reference_learners.py, runner.py,
  rq3_adapter.py, verifier.py, panel.py, rq4.py; D-014, D-016, D-018, D-019.
- Commit:

### D-029: Bounded familiarity term in the self-grading injector
- Date: 2026-11-28
- By: Member 4 and agent
- Status: Proposed
- Context: the reinforced grader of D-015 used
  p = leniency * (1 + reinforce * log(1 + prior retrievals)). The count grows
  with the log, so by round 5 of a 60-round run 99.5% of examined memories
  were graded helpful (100% by the end). The "reinforced" RQ4 conditions
  therefore measured "everything examined is helpful", not a grader that
  favours familiar memories. (Numbered D-029 to avoid D-021 to D-028, which
  Members 2 and 3 use.)
- Decision: p = leniency * (1 + reinforce * f), with f = prior retrievals of
  the memory / (1 + prior retrievals of the most-retrieved memory so far), so
  p <= leniency * (1 + reinforce) for any log length. There is a regression
  test on a 400-round log. RQ4 results that used the old form are withdrawn
  and rerun.
- Alternatives: a fixed cap on p (still saturates at the cap, with no
  relative effect); normalising by round number.
- Impact: evaluation/bias_injection.py; D-015; all reinforced RQ4 conditions.
- Commit:
