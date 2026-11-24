# REVIEWS.md

One row per review at a checkpoint step. Ring: Member 1 reviewed by 2,
2 by 3, 3 by 4, 4 by 1.

| Date | Author (member, step) | Reviewer | Commit | Outcome | Notes |
|------|-----------------------|----------|--------|---------|-------|
| 2026-11-20 | Member 4, step 1 (repo skeleton) | Member 1 | `db3c943` | Changes requested | All 16 tests passed and 11 component roles loaded. The feedback stub crashes at `k=1` when a swap triggers. The D-006 field comparison awaits the Task Tracker. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/1#pullrequestreview-5981135963) |
| 2026-11-24 | Member 4, step 1 (repo skeleton) | Member 1 | `7613f65` | Retested, tracker check pending | All 18 tests passed. Forcing swaps at `k=1` produced 1,000 valid impressions and no swaps. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/1#pullrequestreview-6036934061) |
| 2026-11-24 | Member 4, step 3 (Cascade) | Member 1 | `f745809` | Changes requested | Verified the Cascade recurrence. Fix checkpoint loop metrics and label stand-in estimates. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/6#pullrequestreview-6036963410) |
| 2026-11-24 | Member 4, step 6 (runner) | Member 1 | `6d6f7cc` | Changes requested | Config-driven CSV and plot generation passed. Fix real episode handoff and provenance, learner wiring, and signed verifier demotion. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/7#pullrequestreview-6036964069) |
| 2026-11-24 | Member 4, step 10 (RQ4) | Member 1 | `d306e02` | Changes requested | Stub reruns reproduced. Fix mixed-source labeling and document the requirements for a closed-loop RQ4 run. [GitHub review](https://github.com/kumarrishimotwani-byte/position-bias-memory/pull/9#pullrequestreview-6036964790) |
