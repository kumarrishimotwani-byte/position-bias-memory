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
