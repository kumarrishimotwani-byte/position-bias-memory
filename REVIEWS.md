# REVIEWS.md

One row per review at a checkpoint step. Ring: Member 1 reviewed by 2,
2 by 3, 3 by 4, 4 by 1.

| Date | Author (member, step) | Reviewer | Commit | Outcome | Notes |
|------|-----------------------|----------|--------|---------|-------|
| 2026-11-28 | Member 2, step 2 (predictor) | Member 3 | `b180acf` | Changes requested | Empty and arbitrary memory lists work on real episodes; 66 tests pass. Log D-023/D-024 here with free ids; add torch to requirements. Colab not checked. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/14#pullrequestreview-6097701842) |
| 2026-11-28 | Member 2, step 4 (oracle table) | Member 3 | `4bc8953` | Changes requested | Contract met, 200 pairs recomputed, loads in the loop; 69 tests pass. Results differ across machines, recorded seed is unused, D-025 not logged, heavy-tailed utilities. Colab not checked. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/15#pullrequestreview-6097701919) |
| 2026-11-19 | Member 4, step 1 (repo skeleton) | Member 1 | `db3c943` | Pending | Read AGENTS.md and reviewed the contract and stub layout. All 16 stub tests passed locally. Field-by-field comparison with the Task Tracker is still pending (D-006). |
| 2026-11-28 | Member 1, step 3 (episodes) | Member 2 | `6cbc07f` | Approved | Tested at `adbc1d8`: tests pass (21), dataset identical on rerun, 144 episodes (48 per regime). Median drive is 9 steps and all 144 reach the goal. Colab and Task Tracker not checked. |
| 2026-11-28 | Member 1, step 6 (demo shell) | Member 2 | `adbc1d8` | Approved | Demo plays; Member 2's prediction panel plugged in with no change to demo/ and updates with the rover. Colab and Task Tracker not checked. |
| 2026-11-20 | Member 4, step 1 (repo skeleton) | Member 1 | `db3c943` | Changes requested | All 16 tests passed and 11 component roles loaded. The feedback stub crashes at `k=1` when a swap triggers. The D-006 field comparison awaits the Task Tracker. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/1#pullrequestreview-5981135963) |
| 2026-11-24 | Member 4, step 1 (repo skeleton) | Member 1 | `7613f65` | Retested, tracker check pending | All 18 tests passed. Forcing swaps at `k=1` produced 1,000 valid impressions and no swaps. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/1#pullrequestreview-6036934061) |
| 2026-11-24 | Member 4, step 3 (Cascade) | Member 1 | `f745809` | Changes requested | Verified the Cascade recurrence. Fix checkpoint loop metrics and label stand-in estimates. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/6#pullrequestreview-6036963410) |
| 2026-11-24 | Member 4, step 6 (runner) | Member 1 | `6d6f7cc` | Changes requested | Config-driven CSV and plot generation passed. Fix real episode handoff and provenance, learner wiring, and signed verifier demotion. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/7#pullrequestreview-6036964069) |
| 2026-11-24 | Member 4, step 10 (RQ4) | Member 1 | `d306e02` | Changes requested | Stub reruns reproduced. Fix mixed-source labeling and document the requirements for a closed-loop RQ4 run. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/9#pullrequestreview-6036964790) |
| 2026-11-28 | Member 4, step 1 (repo skeleton) | Member 1 | `2bdf37e` | Approved after merge | All 18 tests passed on the final head. The Task Tracker comparison remains unrecorded. [GitHub approval](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/1#pullrequestreview-6097910568) |
| 2026-11-28 | Member 4, step 3 (Cascade) | Member 1 | `1591e7c` | Approved | The round cutoff and reference learner provenance fixes pass. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/6#pullrequestreview-6097726907) |
| 2026-11-28 | Member 4, step 6 (runner) | Member 1 | `b4864f1` | Changes requested | Previous fixes pass. The RQ3 adapter needs to call the real feedback loop with memories, retriever, and learner. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/7#pullrequestreview-6097727028) |
| 2026-11-28 | Member 4, steps 7–8 (metrics panel and methods) | Member 1 | `314c35d` | Changes requested | Panel fixes pass. The paper still describes the previous familiarity formula. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/8#pullrequestreview-6097727146) |
| 2026-11-28 | Member 4, step 10 (RQ4 replay) | Member 1 | `cb6513d` | Approved | The stub workflow's revised CSVs reproduce. Closed-loop results are reviewed separately. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/9#pullrequestreview-6097727246) |
| 2026-11-28 | Member 4, step 9 (closed-loop RQ4) | Member 1 | `6cf5736` | Changes requested | Fix mixed learner provenance, identify the ranking being scored, and make the path assertion portable. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/18#pullrequestreview-6097727339) |
| 2026-11-28 | Member 3, step 2 (retrievers) | Member 4 | `1deb8b0` | Approved | BM25 equals a brute-force implementation to 1.8e-15; Retriever contract holds for k in {0, 1, 10, n, >n}; target_next_state never affects scores. Noted that the default bins collapsed the rover grid (fixed in D-024). [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/11#pullrequestreview-6097245581) |
| 2026-11-28 | Member 3, step 5 (feedback loop) | Member 4 | `fce1b97` | Approved | Feedback log validates; no clicks on unexamined rows (PBM and Cascade, with learner and grader); PBM examination matches gamma. Open question for D-026: the shrunk-mean rule makes ranks 2-10 churn. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/13#pullrequestreview-6097602284) |
| 2026-11-28 | Member 3, step 7 (naive and PBM learners) | Member 4 | `0e64044` | Approved | Lecture example gives 0.500; naive and true-gamma PBM equal Member 4's reference learners exactly; swap-based gamma within 0.015 for eta 0.5, 1, 2, also under lenient grading. Asked to log the `evidence` attribute. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/19#pullrequestreview-6097881415) |

| 2026-11-28 | Member 4, step 6 (runner) | Member 1 | `b547072` | Changes requested | 197 tests passed, one skipped. Align policy-score ties with the retrieval loop. [Review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/7#pullrequestreview-6098460875) |
| 2026-11-28 | Member 4, steps 7–8 (metrics panel and methods) | Member 1 | `8c52a22` | Approved | Updated methods match the bounded grader. Merge after the runner. [Review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/8#pullrequestreview-6098470462) |
| 2026-11-28 | Member 4, step 9 (closed-loop RQ4) | Member 1 | `6a1b704` | Changes requested | 201 Windows tests passed. Align policy-score ties and update the oracle limitations. [Review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/18#pullrequestreview-6098472270) |
| 2026-11-29 | Member 4, step 6 (runner) | Member 1 | `13d0796` | Approved | Equal scores use ascending memory ID in both the loop and scorer. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/7#pullrequestreview-6103801825) |
| 2026-11-29 | Member 4, steps 7–8 (metrics panel and methods) | Member 1 | `18af27c` | Approved | Verified the panel tests and the bounded familiarity formula. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/8#pullrequestreview-6103809904) |
| 2026-11-29 | Member 4, step 10 (RQ4 replay) | Member 1 | `85fca02` | Approved | Synthetic replay metrics and damage CSVs reproduced exactly. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/9#pullrequestreview-6103814214) |
| 2026-11-29 | Member 4, step 9 (closed-loop RQ4) | Member 1 | `bd33872` | Approved | Synthetic ranking and damage outputs reproduced. Zipf exponent differences were below 2e-15. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/18#pullrequestreview-6103818505) |

## Merge commits

Merge SHAs are listed separately from the reviewed commits above.

| PR | Step | Merged into main as |
|----|------|---------------------|
| #1 | Member 4, step 1 | `43d7960` at 18:12 IST, with no GitHub approval at the time; Member 1's approval (given outside GitHub, per the team) was recorded on GitHub at 18:35 IST |
| #6 | Member 4, step 3 | `333dfef` |
| #11 | Member 3, step 2 | `15bdc93` |
| #13 | Member 3, step 5 | `7b6b091` |
| #19 | Member 3, step 7 | `859f949` |
| #7 | Member 4, step 6 | `0cf5e68` |
| #8 | Member 4, steps 7–8 | `161142b` |
| #9 | Member 4, step 10 | `1bef068` |
| #18 | Member 4, step 9 | `6ef2171` |

Prem [confirmed the original off-GitHub approval before merging #1](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/1#issuecomment-7239413279).
The [18:35 IST GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/1#pullrequestreview-6097910568)
records Member 1's approval of head `2bdf37e`. D-006 remains Proposed.
The team's contract sign-off and the field-by-field Task Tracker comparison
are separate from the Member 1 checkpoint approval.
