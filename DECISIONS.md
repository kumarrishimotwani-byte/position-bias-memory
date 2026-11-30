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

### D-007: Seeded map and recurring hazard masks
- Date: 2026-11-19
- By: Member 1 and agent
- Status: Accepted
- Context: Compare rover observations as recurring conditions change.
- Decision: Keep one seeded four-terrain grid, with rocks impassable. Clear
  conditions activate sand hazards, dust storms activate sand and slope
  hazards, and winter activates slope hazards. Apply one regime per episode
  and cycle through configurable blocks of episodes.
- Alternatives: Redraw the map at each shift or change the regime mid-drive.
- Impact: Simulator geometry, episode labels, and poster replay.
- Commit: Recorded in Git by the D-007 commit message.

### D-008: Episode observations and rover policy
- Date: 2026-11-19
- By: Member 1 and agent
- Status: Accepted
- Context: Member 2 needs labeled trajectories through the shared Episode contract.
- Decision: Store x, y, a categorical terrain code, and an active-hazard
  flag in the state vector. Store dx and dy in each action. Generate a
  shortest-path drive with seeded exploration and save using the shared NPZ
  writer. The default config generates 144 episodes across three regimes.
- Alternatives: A random walk or a larger dataset.
- Impact: Member 2 can load the dataset directly. The shared contract is unchanged.
- Commit: Recorded in Git by the D-008 commit message.

### D-009: Visit statistics and task outcomes
- Date: 2026-11-19
- By: Member 1 and agent
- Status: Accepted
- Context: The dataset report needs interpretable visitation statistics and
  evaluation needs a rover outcome.
- Decision: Group visits by grid coordinate and count initial positions in
  visitation. Count each hazardous arrival after the initial position,
  including repeated arrivals. Task success requires reaching the goal and
  zero hazard hits.
- Alternatives: Group visits by the full feature vector or count distinct
  hazardous cells.
- Impact: Dataset tables, the rank-frequency figure, and the task-success scorer.
- Commit: Recorded in Git by the D-009 commit message.

### D-010: Poster replay and panel configuration
- Date: 2026-11-19
- By: Member 1 and agent
- Status: Accepted
- Context: The three teammate panels need the same rover frame during replay.
- Decision: Keep the scaffold's Matplotlib render(frame_state, ax) signature.
  Resolve renderer roles from the shared YAML and export a self-contained HTML
  replay. Allow real feedback data to be supplied per frame and label stub panels.
- Alternatives: A live server or an animation that requires a video encoder.
- Impact: The three existing stub modules and future teammate panels can plug in.
- Commit: Recorded in Git by the D-010 commit message.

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
- Impact: evaluation/metrics.py, reference_learners.py, runner.py,
  rq3_adapter.py, verifier.py, panel.py, rq4.py; D-014, D-016, D-018, D-019.
- Commit:

### D-021: State tokenizer, BPE within a time step
- Date: 2026-11-28
- By: Member 3 and agent (step 1)
- Status: Proposed
- Context: BM25 needs discrete terms. A Memory is a window of steps, but a
  Query is a single step (D-006, treated as final), so tokens that span
  several steps could never appear in a query.
- Decision:
  - Each state or action number becomes a symbol. A column with at most
    max_categories distinct values in the memories is categorical; any other
    column is cut into quantile bins. Bins and merges are fitted on memories
    only.
  - One time step is a "word": state symbols, then action symbols. BPE merges
    adjacent symbols within a word only; ties go to the pair that sorts first.
  - Index and query terms are the base symbols plus every merged piece created
    while applying the merges, so partial matches count.
  - Query.target_next_state is never read.
  - Zipf and Heaps are fitted by least squares on log-log axes over the final
    BPE tokens (not the expanded index terms); Heaps at log-spaced n, reading
    memories in stored order. No end-of-word symbol, since words are never
    joined back into text.
- Alternatives: BPE across time steps (a one-step query cannot match them);
  rebuilding the query history from its episode (may be missing and can leak
  the answer); tokenising the embedding (merges over vector dimensions mean
  little and BM25 would largely repeat cosine search).
- Observed (stub data only): both fits depend strongly on num_merges. From 0
  merges to no limit, the Zipf exponent moves from 0.07 to about 0.73 and the
  Heaps beta from 0.24 to 0.81. The vocabulary is capped by base symbols plus
  merges, so it flattens at the default of 100 merges. Neither law should be
  claimed from these fits. See notes/m3/step-01.md.
- Impact: retrieval/tokenizer.py, laws.py, tokenizer_report.py;
  experiments/rq2/tokenizer.yaml; Member 3 step 2. No contract change.
- Commit:

### D-022: BM25, cosine and hybrid retrievers
- Date: 2026-11-28
- By: Member 3 and agent (step 2)
- Status: Proposed
- Context: step 2 needs three retrievers behind the Retriever contract, and
  BM25 and score fusion each have several common variants.
- Decision:
  - BM25 over an inverted index of the D-021 terms, k1 = 1.2, b = 0.75, with
    IDF ln(1 + (N - df + 0.5) / (df + 0.5)), natural log. Each distinct query
    term counts once.
  - Cosine over Memory.embedding; a zero vector scores 0.
  - Hybrid = w * cosine + (1 - w) * BM25, each min-max rescaled per query over
    all memories, w = 0.5. Not tuned.
  - Every retriever scores all memories; ties go to the smaller memory_id.
  - experiments/components.yaml keeps the stub retriever for now.
- Alternatives: the probabilistic IDF ln((N - df + 0.5) / (df + 0.5)), tried
  first; the same floored at 0; reciprocal rank fusion for the hybrid.
- Observed (stub data, 5 seeds): with the probabilistic IDF, 66% of query term
  occurrences had negative weight and nearly every memory got a negative
  score. Its top 10 shared 3.4 query terms on average, fewer than the 5.6 of
  an average memory, so the ranking favoured memories that matched LESS. The
  chosen form shares 8.3. A one-off comparison gave 8.2 for the floored form,
  which scored 42% of memories exactly 0. The choice rests on this term
  overlap, which does not use the oracle; mean oracle utility of BM25 stayed
  at about the random level (0.32 before, 0.30 after).
- Impact: retrieval/bm25.py, retrievers.py, retriever_report.py;
  experiments/rq2/retrievers.yaml; Members 2 and 4; RQ2. No contract change.
- Commit:

### D-023: Personalised PageRank graph retriever (stretch step)
- Date: 2026-11-28
- By: Member 3 and agent (step 3)
- Status: Proposed (logged before building, as the task doc requires)
- Context: D-005 lists a PageRank graph retriever as an optional stretch.
  Member 3 chose to build it.
- Decision:
  - Nodes are memories. Each links to its 10 most similar other memories by
    embedding cosine, keeping only positive similarities; a memory with none
    is a sink. A walker picks among a node's links uniformly.
  - Personalisation: the 10 memories most similar to the query (positive
    cosine only), weighted by that cosine. If there are none, uniform.
  - r = d (P^T r + s v) + (1 - d) v, where s is the score on sinks, d = 0.85,
    by power iteration. No setting is tuned.
  - Ties (including unreached memories at 0) go to the smaller memory_id.
  - It is an extra retriever; no research question depends on it.
- Alternatives: deferring the step; edges between consecutive windows of an
  episode (not testable on stub memories, whose episode ids are random) or by
  shared tokens; BM25 or hybrid seeds; cosine-weighted edges.
- Impact: retrieval/pagerank.py, retriever_report.py;
  experiments/rq2/pagerank.yaml. No contract change.
- Commit:

### D-024: Tokenizer settings after the review of PRs #10 and #11
- Date: 2026-11-28
- By: Member 3 and agent
- Status: Proposed (amends D-021)
- Context: Member 4's review found that max_categories = 8 bins the rover's
  x (14 values) and y (10 values) columns, so nearby positions become
  indistinguishable to BM25.
- Decision:
  - max_categories = 16 in the code default and the experiments/rq2 configs.
  - Recorded from D-021: BPE merges only neighbouring columns, in the order
    state columns then action columns.
  - Recorded from D-021 and D-022: indexing base symbols plus merged pieces
    weights closer matches more and lengthens documents for BM25's b.
- Alternatives: naming categorical columns explicitly in the config.
- Impact: retrieval/tokenizer.py; experiments/rq2/*.yaml; notes/m3. Stub
  results are unchanged. No contract change.
- Commit:

### D-025: Exposure model and attractiveness
- Date: 2026-11-28
- By: Member 3 and agent (step 4)
- Status: Proposed
- Context: the loop needs examination probabilities and the probability that
  an examined memory is clicked, derived from the signed oracle utility.
- Decision:
  - PBM: gamma_i = 1 / i**eta. Cascade: examine from the top and stop at the
    first click.
  - alpha = max(0, utility) / largest utility in the oracle table, so a memory
    that does not help is never clicked. A table with no positive utility is
    rejected.
  - Both models use the same number of random draws per session.
- Alternatives: the stub's min-max rescaling (harmful memories get clicks);
  rescaling per query.
- Risk (untested on real data): one very large utility would make all other
  clicks rare.
- Impact: retrieval/exposure.py. Clicks differ from stubs/synthetic_feedback.
- Commit:

### D-026: Feedback loop and re-ranking rule
- Date: 2026-11-28
- By: Member 3 and agent (step 5)
- Status: Proposed
- Context: the loop must turn estimates into the next ranking, and how it
  treats memories without feedback strongly affects RQ1 and RQ2.
- Decision:
  - Score = (clicks + n0 * prior) / (evidence + n0), n0 = 2, fixed before any
    learner was run. prior = the retriever's score min-max rescaled per query.
    evidence = the estimate's `evidence` array if present, else its counts.
  - Every query is ranked each round; estimates update at the end of the round.
  - With probability swap_prob (0.1) a session swaps two ranks of the top k.
  - Random numbers depend on (seed, round, query), so runs with different
    learners share them.
  - An optional grade(log) hook changes the newest round's clicks before the
    learner sees them; it may change nothing else.
  - run_loop needs the memory set, oracle and retriever, which the call shape
    in evaluation/runner.py (oracle only) cannot provide. Member 4 to adapt.
  - The log is labelled stub if the memory set, oracle, retriever or any
    estimate is a stub.
  - experiments/components.yaml keeps the stub feedback and panel for now.
- Alternatives: unseen memories scored 0 (stronger lock-in, partly by
  construction); exploring memories below the top k.
- Limitation: swaps stay within the top k, so a memory below it is shown only
  if the scores move it up.
- Impact: retrieval/loop.py, panel.py, loop_report.py;
  experiments/rq2/loop.yaml; Members 1, 2 and 4. No contract change.
- Commit:

### D-029: Naive feedback learner
- Date: 2026-11-28
- By: Member 3 and agent (step 6)
- Status: Proposed
- Context: RQ1 and RQ2 need the uncorrected baseline. Ids D-027 and D-028 are
  used on Member 2's branches, so Member 3 continues at D-029.
- Decision: alpha = clicks / impressions per (query, memory), NaN if never
  shown; `evidence` = impressions. Reads clicks and ranks only.
- Alternatives: MemRL-style incremental value updates.
- Impact: retrieval/learners.py; replaces the naive stand-in of D-014 and
  Member 2's mock learner of D-027.
- Commit:

### D-030: PBM propensity correction with gamma from randomised swaps
- Date: 2026-11-28
- By: Member 3 and agent (step 7)
- Status: Proposed
- Context: the correction needs examination probabilities that a real system
  would have to estimate.
- Decision:
  - alpha = clicks / sum of gamma_hat(rank) over impressions (ratio form), not
    clipped; `evidence` = that sum.
  - gamma_hat comes from the log so far: P(click) = gamma[rank shown] *
    a[original rank], fitted to all impressions by alternating updates, with
    gamma[1] = 1. Original ranks are recovered from the swapped pairs.
  - gamma_hat = 1 until 20 swapped sessions exist; a rank not connected to
    rank 1 by swaps keeps 1; values are clipped to [0.05, 1].
  - Settings were fixed before any run.
- Alternatives: inverse propensity scoring, mean of click / gamma_hat; a
  separate calibration run for gamma; ratios against rank 1 only.
- Observed (stub data, 5 seeds, 50 rounds): PBM beats naive on estimate error
  (0.22 against 0.45 on PBM logs) and on the true attractiveness of the top k
  (0.58 against 0.44). Both learner loops show LESS attractive memories than
  the fixed ranking (0.65), and keep fewer of the top k between rounds (naive
  0.33, PBM 0.63), as Member 4 reported in the review of PR #13. This comes
  from the D-026 score, not from these estimators alone, and needs a team
  decision before RQ1 or RQ2. On Cascade logs gamma_hat falls to the floor at
  low ranks.
- Impact: retrieval/learners.py, learner_report.py;
  experiments/rq2/learners.yaml. No contract change.
- Commit:

### D-031: Second ranking rule, reported alongside the D-026 rule
- Date: 2026-11-28
- By: Member 3 and agent
- Status: Proposed (needs Members 2 and 4; RQ1, RQ2 and RQ4 use the loop)
- Context: under the D-026 score a memory that was shown tends to fall below
  unshown ones, so the stub loop spreads exposure instead of entrenching it
  (review of PR #13; D-030). The proposal describes credited memories ranking
  higher the next time.
- Decision:
  - run_loop takes rule = "blend" (the D-026 score, still the default) or
    "additive": score = prior + w * estimate, where a memory with no estimate
    gets no bonus. n0 is not used by the additive rule.
  - w = 1.0, the value in Member 2's stand-in loop (D-027), fixed before the
    first run and not tuned. PBM estimates above 1 are not clipped.
  - Every comparison reports both rules. Earlier results are kept.
- Alternatives: replacing the D-026 rule; lowering the prior's scale; a score
  that grows with the number of clicks.
- Note: this rule was added after seeing the D-026 results.
- Observed (stub data, 5 seeds): the additive rule freezes the set of shown
  memories. Bonuses are never negative and only the top k are shown, so no
  other memory can ever enter; top-k attractiveness equals the fixed ranking
  and every top k is kept between rounds, for naive and PBM alike. This
  follows from the design, not from the data. It only reorders within the top
  k. Neither rule alone tests whether a correction can recover a buried memory.
- Impact: retrieval/loop.py; experiments/rq2/learners_additive.yaml.
- Commit:

### D-032: Mixed ranking rule with guaranteed exploration below the top k
- Date: 2026-11-28
- By: Member 3 and agent
- Status: Proposed (needs Members 2 and 4; RQ1, RQ2 and RQ4 use the loop)
- Context: the D-026 rule rotates memories too freely and the D-031 rule never
  lets a new memory into the top k.
- Decision:
  - rule = "mixed" (new default): (1 - mix) * blend + mix * additive, mix = 0.5.
    A shown, unclicked memory can fall, but never below mix * prior.
  - explore_prob = 0.1 (new default): in that share of sessions, one randomly
    chosen rank shows a memory drawn uniformly from below the top k, replacing
    the memory there. It applies to every rule, uses its own random stream and
    happens before the rank swap, so swaps stay random with respect to it.
  - Both values were fixed before the first run. "blend", "additive" and
    explore_prob = 0 remain available; earlier configs pin them.
- Alternatives: exploration only into rank k (rarely examined); inserting and
  shifting lower ranks; a score that grows with the number of clicks.
- Note: designed after seeing the D-026 and D-031 results.
- Limitation: the Feedback contract has no column marking explored rows.
- Observed (stub data, 5 seeds, PBM exposure): new memories enter the final top
  10 (57% naive, 50% PBM). Learning still does not beat the fixed ranking: true
  attractiveness of the final top 10 is 0.750 fixed, 0.695 naive, 0.717 PBM.
- Impact: retrieval/loop.py, learner_report.py; experiments/rq2/. Changes the
  defaults of run_loop, which Member 4's closed loop calls.
- Commit:

### D-033: Attractiveness scaled within each query
- Date: 2026-11-28
- By: Member 3 and agent
- Status: Proposed (changes D-025)
- Context: on Member 2's unpublished table, dividing by the largest utility in
  the table left 4.7% of queries with any memory clicked with probability above
  0.1.
- Decision: alpha = max(0, utility) / largest utility FOR THAT QUERY
  (alpha_scale = "query", new default). A query whose best utility is not above
  min_best (default 0) gets no clicks. "table" keeps the D-025 formula and
  earlier configs pin it.
- Alternatives: the D-025 formula; clipping large utilities; a fixed utility
  value that maps to alpha = 1.
- Consequence: differences in usefulness BETWEEN queries are lost, and with
  min_best = 0 a query whose best utility is tiny still gets alpha = 1 for that
  memory. Member 2 treats utility above 0.02 as useful; whether to set min_best
  to that is a team decision.
- Observed on the unpublished table (commit 4bc8953; 170 queries, 20 rounds,
  k = 5, PBM learner): clicks rise from 81 to 4585 in 3400 sessions. 60 queries
  have a best utility between 0 and 0.02; with min_best = 0.02 there are 2175
  clicks.
- Setting for experiments: experiments/rq2/learners_mixed.yaml uses
  min_best = 0.02 (chosen by Member 3, after the counts above; Member 2 has not
  yet agreed). The run_loop default stays 0. The stub results of that config are
  the same at 0 and 0.02.
- Impact: retrieval/exposure.py, loop.py, learner_report.py.
- Commit:

### D-034: Zero clicks when nothing is useful; numeric settings must be finite
- Date: 2026-11-28
- By: Member 3 and agent
- Status: Proposed (changes D-025 and D-033)
- Context: Member 1's reviews of PRs #13 and #20. A contract-valid oracle with
  no positive utility stopped the loop, and weight = inf produced inf and nan
  scores.
- Decision:
  - attractiveness returns zeros, instead of raising, when no query (or the
    whole table) has utility above min_best. Memories are still examined.
  - eta, n0, weight and min_best must be finite.
- Alternatives: keep the error and make every caller filter such slices.
- Impact: retrieval/exposure.py, loop.py. Earlier configs give the same output.
> **Member 2's decisions were renumbered on 2026-11-28** to clear the clash with
> Members 3 and 4: D-023 to D-031 became D-050 to D-058, in order. Commit messages and
> some step notes written before that date cite the old numbers. Members 3 and 4 keep
> D-021 to D-034; Member 1 keeps D-040.

### D-050: Memory and query construction
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: The Memory and Query contracts leave the window size, splits and embedding open.
- Decision: Windows of 4 steps, stride 2. A fixed seeded embedding of (state, action), averaged over a memory's steps. Disjoint episode splits inside every phase: predictor 50%, memory 25%, queries 15%, FAR training 10%.
- Alternatives: Learned embeddings; padding short episodes.
- Impact: worldmodel/memory.py; Members 3 and 4.
- Commit:

### D-051: Predictor design
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: The predictor must accept any number of memories, including none.
- Decision: Attention over memory transitions with a null slot, EMA target, variance term. Training contexts come from drives close in time and at random; regime labels are not read. Order inside top-k has no effect.
- Alternatives: Position-weighted context.
- Impact: prediction_error, oracle.
- Commit:

### D-035: Step 9 integration of retrieval with the components on main
- Date: 2026-11-28
- By: Member 3 and agent (step 9)
- Status: Proposed
- Context: Members 1 and 4 have real components on main; Member 2's memories,
  oracle and prediction error do not.
- Decision:
  - experiments/rq2/components.yaml names what retrieval runs with: the real
    episodes, task scorer, metrics and Cascade learner, Member 3's retriever,
    loop, learners and panel, and stubs for the rest. The shared components
    file is unchanged.
  - The tokenizer is checked on real episodes with windows cut by Member 3
    (window 4, stride 2; every 5th episode supplies queries). These are not
    Member 2's memories and have no embeddings.
  - The loop is scored with Member 4's metrics twice per method: the ranking
    it would show next, and the learner's estimates alone.
  - Also removed from REVIEWS.md a placeholder row that the merge of PR #20
    had brought back.
- Alternatives: waiting for Member 2; changing experiments/components.yaml.
- Impact: experiments/rq2/, retrieval/integration_report.py. No contract change.
- Commit:

> **Member 2's decisions are D-050 to D-059.** They were renumbered from D-023 to
> D-031 on 2026-11-28 to clear a clash with Members 3 and 4, so commit messages and
> some step notes written before that date cite the old numbers.

### D-052: Oracle utility
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: D-006 names error_drop_vs_empty.
- Decision: u(q,m) = latent MSE with no memory minus latent MSE with only m. Negative values kept. Useful means u > 0.02.
- Alternatives: Marginal utility over random contexts.
- Impact: Members 3 and 4.
- Commit:

### D-053: FAR-lite training
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: FAR-lite must not train on evaluation judgments.
- Decision: Two-tower retriever, listwise loss, separate far_train queries, utility observed for all memories (cosine_top_n available).
- Alternatives: Utility only for retrieved candidates.
- Impact: RQ2; Member 3.
- Commit:

### D-054: RQ1 protocol on a mock loop
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: Member 3's loop does not exist yet.
- Decision: Memories accumulate phase by phase; PBM with eta = 1; naive value = clicks / times shown added to cosine. Outputs labelled stub.
- Alternatives: Wait for Member 3.
- Impact: Replace before any result.
- Commit:

### D-055: Oracle table not published yet
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: On real episodes the predictor does not use memories in a regime-specific way (notes/m2/step-08.md).
- Decision: Do not hand the real table to Members 3 and 4 until fixed; they keep the stubs.
- Alternatives: Publish with caveats.
- Impact: Members 1, 3, 4. Needs team input.

### D-056: Hazard flag as a second target, tested and rejected
- Date: 2026-11-28
- By: Member 2 and agent (step 8)
- Status: Rejected
- Context: With only the latent next-state objective, memories from the query's own regime
  were barely more useful than memories from other regimes (D-055).
- Decision: A linear head on the latent predicting the state's hazard flag was tried, under
  a rule fixed before the run (worldmodel/model_choice.py) and judged on the far_train
  split only: adopt only if the same-minus-other regime gap is positive for every data seed
  and beats the current model on average. It raised the mean gap (+0.025 against +0.005)
  but was negative for seed 8, so the rule rejected it. The code stays, switched off by
  `predictor.hazard_weight = 0`, so the test can be repeated with more data.
- Alternatives tried earlier and not adopted: a LayerNorm latent; four times the episodes.
- Impact: worldmodel/predictor.py, worldmodel/model_choice.py,
  experiments/rq1/worldmodel_chosen.yaml (generated, do not edit by hand). No contract change.

### D-057: A no-clicks control for RQ1
- Date: 2026-11-28
- By: Member 2 and agent (step 9)
- Status: Proposed
- Context: In the loop a memory's score changes both because of clicks and because being
  shown adds evidence to the denominator of the re-ranking rule (Member 3's D-026). Without a control,
  any change in prediction error would be credited to the clicks.
- Decision: Every RQ1 run is repeated with a grader that erases all clicks; the difference
  is what the clicks themselves contribute and is reported beside the headline numbers. On
  our run it was -0.017, so the clicks helped slightly and the churn did the damage.
- Impact: worldmodel/rq1_loop.py. No contract change.

### D-058: Publish the oracle table, with its limitation stated
- Date: 2026-11-28
- By: Member 2 and agent (step 8)
- Status: Proposed, supersedes D-055
- Context: D-055 held the real table back because the world model did not clearly prefer
  memories from the query's own regime. The attempted fix was rejected (D-056), and RQ1,
  RQ2 and RQ4 all need a real table to measure against.
- Decision: Publish `experiments/rq1/results/oracle_utility.npz` and the sanity and utility
  reports as real results. The error table (no memory 4.57, random 5 4.16, oracle top 5
  3.50, oracle bottom 5 5.48) may be quoted. The regime split (useful share 0.364 same
  against 0.340 other among older phases; mean gap over three data seeds +0.005, negative
  for one) may NOT be quoted as evidence that memories are regime-specific, and any paper
  or poster text using the table must carry that limitation.
- Impact: notes/m2/step-08.md, paper/member2-rq1.tex, poster/member2-panel.md,
  experiments/rq1/results/. No contract change.

### D-059: The data seed is the unit of evidence, and the RQ1 claim is withdrawn
- Date: 2026-11-28
- By: Member 2 and agent (step 9, after the reviews of PR #24)
- Status: Proposed
- Context: The first RQ1 write-up counted nine runs, but the three loop seeds inside a data
  seed share one world model, one memory split and one query cohort, so they are not
  independent. Member 3 also reran the same config on another machine and got the opposite
  sign, and Member 1 found the protocol paragraph described the old mock loop.
- Decision: Average the loop seeds within a data seed first and report the spread across
  data seeds; worldmodel/rq1_report.py rebuilds the tables that way from the saved CSV.
  Report both machines side by side and state that the sign is not stable. Withdraw the
  claim that the loop degrades the world model, and withdraw "the clicks are not the cause",
  which rested on a click rate of 0.0108 that Member 3's D-033 mapping raises to about 0.18.
  Keep every record labelled stub until a rerun reproduces on two machines.
- Alternatives: more data seeds (the honest fix, but each costs a full retraining run);
  loading the published table instead of rebuilding it (does not help, since the predictor
  that scores a ranking is retrained too).
- Outcome (2026-11-28, after the rerun under D-033): with attractiveness scaled per query
  the click rate is 0.1629 and the loop's effect on prediction error is -0.0720, -0.0047 and
  +0.1165 per data seed, mean +0.0133 against a spread of 0.0955. NDCG@5 rises from 0.497 to
  0.630 in all nine runs, and erasing the clicks raises error by 0.0467, so the clicks help
  and the churn hurts. The withdrawal stands: the error difference is inside the spread, and
  the earlier low-click run gave the opposite sign on another machine.
- Impact: worldmodel/rq1_report.py, rq1_loop.py, notes/m2/step-09.md, paper/member2-rq1.tex.
  No contract change.

### D-011: Common-map poster comparison
- Date: 2026-11-19
- By: Member 1 and agent
- Status: Accepted
- Context: A poster reader needs to see what changes when a regime recurs.
- Decision: Show a simulator-generated route next to the three hazard
  overlays on the same seeded map.
- Alternatives: Use different terrains for each illustrated regime.
- Impact: Member 1 poster visual and simulator methods handoff.
- Commit: Recorded in Git by the D-011 commit message.

### D-036: RQ2 design, fixed before the first run (stub rehearsal)
- Date: 2026-11-28
- By: Member 3 and agent (step 10 rehearsal)
- Status: Proposed
- Context: RQ2 asks whether PBM and Cascade corrections recover true memory
  utility from biased feedback. The comparison is rehearsed on stubs so that
  its rules are set before any real result exists. Stub results for seeds 0-4
  had already been seen (D-035): only the correction matching the exposure
  model beat no learning.
- Decision:
  - Methods: no learning, naive, PBM with gamma from swaps, Cascade, PBM with
    the true gamma (diagnostic, PBM exposure only), oracle (reference). A slot
    for FAR-lite stays empty until its retriever is on main.
  - Two comparisons: "own loop" (each learner drives its loop; the ranking it
    would show after the last round is scored) and "same log" (every learner
    estimates from the one log of the no-learning run; estimates alone scored).
  - Conditions: exposure PBM (eta 1), Cascade, and no position bias (PBM, eta
    0); starting retriever cosine and BM25; ranking rule mixed and blend.
  - Seeds 100-119, 50 rounds, k = 10, exploration 0.1, per-query
    attractiveness with min_best 0.02; other settings as D-030 and D-032.
  - Main measure: NDCG@5, own loop, mixed rule. A method "helps" in a cell if
    the mean paired difference from naive is above 0 and its two-sided 95%
    t interval excludes 0; "hurts" if the interval lies below 0; otherwise
    "unclear". No correction for the number of cells, which is reported.
  - Secondary: Kendall tau, the same-log comparison, share examined, Gini.
  - Control: with no position bias, PBM given the true gamma equals naive on
    the same log; the run fails if it does not.
  - Every condition is reported.
- Alternatives: a single exposure model and prior; reporting only the matched
  corrections; bootstrap intervals.
- Limitations known in advance: in the own loop PBM weighs the prior more than
  naive does, because its evidence is a sum of gamma; the pairing is by seed.
- Impact: retrieval/rq2.py, experiments/rq2/rq2_stub.yaml. Uses Member 4's
  metrics and Cascade learner. No contract change.
- Observed (stub data): PBM helps in all four biased cells of the own loop
  under both rules; Cascade helps in all four cells with Cascade exposure.
  The same-log comparison disagrees in some of these cells, so part of the
  own-loop advantage comes from the loop. The control passed. See
  notes/m3/step-10.md.
- Commit:

### D-037: RQ2 real run, design fixed before any method is scored
- Date: 2026-11-28
- By: Member 3 and agent (step 10)
- Status: Proposed (approved by Member 3 on 2026-11-28 before the run; Member
  2 agreed in a comment on PR #28, without retracting D-058)
- Context: Member 2's memories, oracle and FAR-lite are on main. A fit check,
  which scored no method, found: the saved seed-7 table matches the memory
  ids, but a rebuild on Member 3's machine correlates with it at only 0.49 per
  query (rank). FAR-lite trains on utilities from the locally rebuilt model, so
  judging it by the saved table would compare it with a different model. One
  saved table also covers only one trained world model (D-059).
- Decision:
  - For data seeds 10 to 19 (not used in D-056's model choice), build on one
    machine the world model, oracle table and FAR-lite scores, with
    experiments/rq1/worldmodel_chosen.yaml, and save the tables and scores
    with SHA-256 checksums. The comparison reads only these files.
  - Three loop seeds (0, 1, 2) per data seed, averaged first. The data seed is
    the unit: paired differences from naive over 10 data seeds, two-sided 95%
    t interval, and the D-036 verdict rule.
  - Every other setting as D-036: the same methods, plus FAR-lite as a fixed
    ranking; exposure PBM, Cascade and no bias; priors cosine and BM25; mixed
    rule (main) and blend; 50 rounds, k = 10, exploration 0.1, per-query
    attractiveness with min_best 0.02; NDCG@5 main measure.
  - All memories and queries of each seed as built; no subsampling.
    (Corrected before the run: the counts differ by seed, 120 to 163 memories
    and 145 to 169 queries. An earlier draft gave seed 7's 141 and 170.)
    Queries that can be clicked range from 11 (seed 14) to 136 (seed 13). The
    saved files passed their checksums, and a rebuild of seed 10 was identical.
  - Added secondary measure: NDCG@5 over only the queries that can be clicked
    (best utility above 0.02).
  - Every condition is reported, including unfavourable ones. Nothing is
    changed after results are seen; a rerun is allowed only for a bug, logged
    here.
- Alternatives: the single saved seed-7 table with 20 loop seeds (one world
  model; unfair to FAR-lite); waiting for Member 2 to publish tables and
  scores for several seeds.
- Limitations known in advance: the world model barely separates regimes
  (D-058); on seed 7, 138 queries count in NDCG but only 82 can be clicked;
  numbers depend on the machine that built the tables, though the run is
  repeatable from the saved files.
- Impact: retrieval/rq2.py, experiments/rq2/. No contract change.
- Observed (after the run; main measure, mixed rule): PBM helps in both PBM
  exposure cells and one of two Cascade cells; Cascade helps in both Cascade
  cells and hurts in both PBM cells; neither helps without bias; FAR-lite is
  below naive in all six. Gains are small (at most about 6% of the gap to the
  oracle) and Kendall tau stays near zero. See notes/m3/step-10.md.
- Commit:

### D-038: Step 9 completed: retrieval runs on Member 2's components
- Date: 2026-11-28
- By: Member 3 and agent (step 9)
- Status: Proposed (extends D-035)
- Context: Member 2's memories, oracle, prediction error and prediction panel
  reached main. The RQ2 rehearsal (D-036) reads the same components file.
- Decision:
  - experiments/rq2/components.yaml points those four roles at Member 2's code.
  - experiments/rq2/components_stub.yaml keeps them as stubs; the rehearsal and
    the quick tests use it, and the rehearsal's outputs are unchanged.
  - The integration report runs on data seeds 7, 8 and 9 with all memories.
    It is an integration check, not RQ2.
  - A test runs the real roles end to end with a briefly trained world model,
    so it needs torch but no episode file.
- Alternatives: leaving the file on stubs; using the saved inputs of D-037,
  which would tie step 9 to the RQ2 pull request's files.
- Impact: experiments/rq2/, retrieval/integration_report.py,
  retrieval/test_integration.py. Running the integration report now needs torch
  and data/member1/episodes.npz. The shared components file is unchanged.
- Commit:

### D-039: RQ2 write-up changes after the review of PR #28
- Date: 2026-11-29
- By: Member 3 and agent (step 10)
- Status: Proposed
- Context: the review asked for the figure to appear in the paper, for a
  readable scale, for a sentence on PBM with estimated against true gamma, and
  for two loose statements in the step note to be tightened.
- Decision:
  - Presentation only: the figures are redrawn from the saved summary
    (--replot), with corrections and baselines in separate panels on shared
    scales. No result file, input, setting or verdict rule changes.
  - The paper section includes the corrections figure.
  - One comparison not in D-037 is reported and labelled as added afterwards:
    estimated minus true gamma in the PBM exposure, cosine, mixed cell.
- Alternatives: one shared scale for all methods (the corrections become
  unreadable).
- Impact: retrieval/rq2.py, paper/member3-rq2.tex and .png,
  experiments/rq2/results/rq2_real.png, notes. No contract change.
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

### D-070: Bounded familiarity term in the self-grading injector
- Date: 2026-11-28
- By: Member 4 and agent
- Status: Proposed
- Context: the reinforced grader of D-015 used
  p = leniency * (1 + reinforce * log(1 + prior retrievals)). The count grows
  with the log, so by round 5 of a 60-round run 99.5% of examined memories
  were graded helpful (100% by the end). The "reinforced" RQ4 conditions
  therefore measured "everything examined is helpful", not a grader that
  favours familiar memories. (Renumbered from D-029: Members 1-3 use
  D-021 to D-058, so Member 4 uses D-07x from here on.)
- Decision: p = leniency * (1 + reinforce * f), with f = prior retrievals of
  the memory / (1 + prior retrievals of the most-retrieved memory so far), so
  p <= leniency * (1 + reinforce) for any log length. There is a regression
  test on a 400-round log. RQ4 results that used the old form are withdrawn
  and rerun.
- Alternatives: a fixed cap on p (still saturates at the cap, with no
  relative effect); normalising by round number.
- Impact: evaluation/bias_injection.py; D-015; all reinforced RQ4 conditions.

### D-073: Score the deployed policy; RQ3 adapter closed-loop path
- Date: 2026-11-28
- By: Member 4 and agent
- Status: Proposed
- Context: Member 1's reviews of #7 and #18. The RQ3 adapter called the
  feedback role with the oracle only, so it could not use Member 3's
  run_loop (memset, oracle, retriever, learner), and both the adapter and the
  closed-loop runner scored the learner's raw estimate, while the loop shows
  ranking_scores(prior, estimate, rule, ...). That compared post-hoc
  inferences, not the deployed adaptive and frozen rankings.
- Decision: evaluation/policy.py defines the deployed policy at a checkpoint
  as ranking_scores(prior, estimate, rule, n0, weight, mix) on the memory
  set's grid: the ordering shown next, before exploration and swaps. The
  RQ3 adapter takes a closed-loop path when the component file has a `loop`
  role: it passes the configured retriever, naive learner and optional
  `loop_settings` to run_loop (unknown keys are an error) and scores the
  deployed policy after the last round. Without a `loop` role it keeps the
  fixed-log replay path, which is always labelled stub. Provenance comes
  from the roles and every returned object.
  The deployed policy is returned as Member 3's PolicyEstimate, so equal
  scores rank by ascending memory ID exactly as run_loop shows them
  (Member 1's review of #7; regression test evaluation/test_policy.py).
- Alternatives: labelling the raw estimate as post-hoc (kept only for the
  replay path).
- Impact: evaluation/policy.py, evaluation/rq3_adapter.py; Member 1's RQ3
  sweep; the closed-loop runner (#18).
- Commit:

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

### D-071: Closed-loop RQ4 on Member 3's feedback loop
- Date: 2026-11-28
- By: Member 4 and agent (step 9)
- Status: Proposed
- Context: the replay RQ4 corrupted grades after the log was built, so
  corrupted clicks never changed later rankings (review of #9).
- Decision: a `loop:` section in an experiment config makes the runner
  closed-loop (evaluation/closed_loop.py). Each method (naive, pbm, cascade,
  lucid) is the learner inside `retrieval.loop:run_loop`, with
  `inject_self_grading` as the per-round `grade`. The same seed is used, so
  methods share randomness. `naive_fixed` (the loop with no learner) isolates
  the effect of the loop, and `oracle` is the ranking ceiling. Checkpoint
  estimates use the log up to that round, matching what the loop used to rank
  the next round. Memory and oracle stay on stubs until Member 2's step 8 is
  fixed; PBM keeps the true gamma and the verifier stays oracle-based.
- Alternatives: wrapping the stub feedback in a loop of my own (rejected:
  it would duplicate Member 3's step 5).
- Impact: evaluation/closed_loop.py, runner.py, plots.py;
  experiments/rq4/stub_closed_loop.yaml; depends on PR #13.
- Commit:

### D-072: Closed-loop RQ4 pins every run_loop setting in its config
- Date: 2026-11-28
- By: Member 4 and agent
- Status: Proposed
- Context: Member 3 changed run_loop's defaults on main (rule mixed,
  explore_prob 0.1, alpha_scale query). The closed-loop RQ4 relied on the
  defaults, so its numbers would have changed silently.
- Decision: evaluation/closed_loop.py passes every key of the config's
  `loop:` section (except `run` and `retriever`) to run_loop, and rejects
  keys run_loop does not accept. experiments/rq4/stub_closed_loop.yaml pins
  rule: blend, explore_prob: 0.0, alpha_scale: table and n0: 2.0; with them
  the committed results reproduce byte for byte on the new loop. Running
  RQ4 under the new rules is a separate config, not a silent default change.
- Alternatives: following run_loop's defaults (results would drift with
  every upstream change).
- Impact: evaluation/closed_loop.py; experiments/rq4/*closed_loop.yaml.

### D-012: RQ3 design and output provenance
- Date: 2026-11-19
- By: Member 1 and agent
- Status: Accepted
- Context: RQ3 needs an experiment grid now and a real integrated backend
  before it can produce a research result.
- Decision: Pair seeds across naive and oracle rankings, sweep cutoff,
  examination decay, and regime schedule, and report the paired
  prediction-error gap. Keep a separate, visibly labeled stub check.
  The real run requires an explicit adapter and real provenance.
- Alternatives: Change one factor at a time or use one run configuration for
  both the test and integrated pathways.
- Impact: Steps 9 to 11, including the RQ3 plot and paper results paragraph.
- Commit: Recorded in Git by the D-012 commit message.

### D-040: Validate the regime treatment before reporting RQ3
- Date: 2026-11-28
- By: Member 1 and agent
- Status: Proposed
- Context: Member 2's provisional oracle has weak regime separation and its
  results vary across machines. The current loop pools phases and sees all
  queries in every round.
- Decision: Measure the observed regime signal using identical state and
  action inputs before tuning the simulator. For the final RQ3 sweep, agree
  on a reproducible model and a shared error scale. Release memories and
  queries in chronological order if interpreting shift frequency as an
  online treatment.
- Alternatives: Treat the existing pooled implementation as a comparison
  of offline corpora and use a separate result for temporal adaptation.
- Impact: RQ3 preview, validation protocol, and interpretation.
- Commit: `c47d430` (renumbered from D-031 after Member 3's proposal in PR #20).

### D-041: Chronological RQ3 benchmark and oracle checks
- Date: 2026-11-30
- By: Member 1
- Status: Proposed
- Context: D-040 requires comparable errors and a time-ordered treatment.
- Decision: Train one model on a separate simulator map containing all
  weather regimes and freeze it for all evaluation seeds and schedules.
  Release memories only from completed eight-episode batches. In each
  new batch sample two queries per episode, and run the shared feedback
  loop on its queries with the memory pool frozen for that batch.
  Query-specific learning starts fresh in each batch. Report the paired
  latent-error gap, with empty-context and seeded-random controls and a
  direct check of single-memory utility against the model scorer.
- Alternatives: Pool every query and memory in advance, or fit a different
  prediction model to each schedule. Both confound the comparison.
- Impact: RQ3 measures within-batch feedback under chronological memory
  availability. It cannot measure transfer of learned relevance to
  unseen queries. The marginal oracle is a reference for multi-memory
  rankings even if it scores worse than a control.
- Commit: Recorded in Git by the D-041 commit message.
