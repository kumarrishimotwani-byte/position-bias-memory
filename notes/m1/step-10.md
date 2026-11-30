# Step 10 · RQ3 sensitivity

**What we are doing.** Compare naive and oracle rankings over retrieval
cutoff, position-examination decay, and terrain regime schedules.

**Why.** A large naive-to-oracle gap under a steep examination curve would
indicate a setting where recovering useful feedback matters. A uniform
examination curve and a static terrain regime provide controls.

**What I built.** The grid, seed pairing, adapter entry point, CSVs, and
sensitivity figure are described in `experiments/rq3/MEMBER1.md`.

**How to check it.** Run the stub sweep twice into separate directories and
compare the per-run and summary CSVs. After the real backend lands, repeat
with the real configuration.

**Verified locally.** The workflow check ran 81 cases with two method
records each. Running it twice produced byte-identical per-run and summary
CSVs. The plot is labeled as stub output.

After PR #7 merged, both the Member 1 stub and Member 4 adapter replay
reproduced their own per-run and summary CSVs byte for byte across two
runs. Each produced 162 stub records and 27 summary rows. A separate
smoke check used the shared retrieval loop and BM25 with synthetic
memories, oracle, and prediction errors. It produced 12 stub records
across all three schedules using seed 7, cutoffs 1 and 5, uniform
examination, and two feedback rounds. These runs verify the integration
path. The real sweep still needs the D-040 validation below.

**Decisions.** D-012 records the sweep and the provenance check.

**Regime input audit.** Run `python -m sim.regime_audit --episodes data/member1/episodes.npz`.
On the default generated archive, 233 of 400 distinct state-and-action
inputs occurred in more than one regime. For 49 of those inputs, the same
observation and action led to both hazardous and safe next steps in
different regimes. Those 49 inputs account for 261 of 1,423 transitions.
This measures ambiguity in the simulator's next-step hazard, before any
model or retrieval method is fitted.

**Provisional oracle check.** On Member 2's default seed 7 setup, the
Windows CPU run produced 141 memories and 170 queries. Of those queries,
57.6% had no memory above the configured utility threshold of 0.02.
Across all query-memory pairs, the useful fractions were 0.332 in the
same regime and 0.329 across regimes. These checks support keeping the
oracle validation open. They do not measure feedback learning.

**What the next person needs.** Member 2 published a checksummed seed-7
oracle in PR #24 for its fixed corpus. Its documented regime difference
is small. Before reporting RQ3, agree on comparable prediction errors
across schedules and how the feedback loop receives memories and
queries in time order (D-040). In
the current loop every round includes queries from all phases. Use the
oracle top-`k` ranking as a reference defined by marginal single-memory
utility, since a set of memories can have interacting effects.

**Chronological benchmark completed.** D-041 records the proposed
protocol. One frozen model scores all schedules and each query batch sees
only earlier episodes' memories. The completed 81-case run and oracle
checks are in `experiments/rq3/results/`. A separate nine-case recheck
reproduced all 18 method records exactly. The suite passed 248 tests with
CPU PyTorch. The paper section reports the decay effect at cutoffs 3 and
8 and the smaller descriptive schedule differences. Member 2's review
is the remaining checkpoint.
