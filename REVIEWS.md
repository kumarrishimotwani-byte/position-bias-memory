# REVIEWS.md

One row per review at a checkpoint step. Ring: Member 1 reviewed by 2,
2 by 3, 3 by 4, 4 by 1.

| Date | Author (member, step) | Reviewer | Commit | Outcome | Notes |
|------|-----------------------|----------|--------|---------|-------|
| 2026-11-19 | Member 4, step 1 (repo skeleton) | Member 1 | `db3c943` | Pending | Read AGENTS.md and reviewed the contract and stub layout. All 16 stub tests passed locally. Field-by-field comparison with the Task Tracker is still pending (D-006). |
| 2026-11-28 | Member 4, step 1 (repo skeleton) | Member 1 | `43d7960` | Approved, merged (#1) | Changes requested 2026-11-19: the feedback stub crashed at k=1 with swaps. Fixed with a regression test; Member 1 confirmed the fix 2026-11-24. Also fixed: shared random stream between stubs (D-017). D-006 Accepted; the Task Tracker field comparison was not recorded. |
| 2026-11-28 | Member 4, step 3 (metrics, Cascade) | Member 1 | `333dfef` | Approved, merged (#6) | Changes requested 2026-11-24: checkpoint metrics read the full log; stand-in learners could be labelled real. Both fixed with tests (D-020). |
| 2026-11-28 | Member 3, step 2 (retrievers) | Member 4 | `15bdc93` | Approved, merged (#11) | Independent checks: BM25 equals brute force to 1.8e-15; Retriever contract holds for k in {0, 1, 10, n, >n}; target_next_state never affects scores. Noted: default bins collapsed the rover grid (fixed in D-024). |
| 2026-11-28 | Member 3, step 5 (feedback loop) | Member 4 | `7b6b091` | Approved, merged (#13) | Feedback log validates; no clicks on unexamined rows (PBM and Cascade, with learner and grader); PBM examination matches gamma. Open question for D-026: the shrunk-mean rule makes ranks 2-10 churn (top-10 kept 29% round to round). |
| 2026-11-28 | Member 3, step 7 (naive and PBM learners) | Member 4 | `859f949` | Approved, merged (#19) | Lecture example gives 0.500; naive and true-gamma PBM equal my reference learners exactly; swap-based gamma within 0.015 for eta 0.5, 1, 2, also under lenient grading; PBM error 0.115 vs naive 0.423. Asked to log the `evidence` attribute. |
| 2026-11-28 | Member 2, step 2 (predictor) | Member 3 | `b180acf` | Changes requested | Empty and arbitrary memory lists work on real episodes; 66 tests pass. Log D-023/D-024 here with free ids; add torch to requirements. Colab not checked. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/14#pullrequestreview-6097701842) |
| 2026-11-28 | Member 2, step 4 (oracle table) | Member 3 | `4bc8953` | Changes requested | Contract met, 200 pairs recomputed, loads in the loop; 69 tests pass. Results differ across machines, recorded seed is unused, D-025 not logged, heavy-tailed utilities. Colab not checked. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/15#pullrequestreview-6097701919) |
