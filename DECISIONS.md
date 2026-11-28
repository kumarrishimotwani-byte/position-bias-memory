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
- Commit:
