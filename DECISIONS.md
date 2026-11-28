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
