# Step 5 · Feedback logger and multi-round loop

**What we are doing.** Rank, show, collect clicks, re-estimate and rank again, over many rounds, writing every impression to the Feedback log.

**Why.** Clicks are implicit feedback and they are biased: no click can mean "unhelpful" or "never examined". The loop is where credit for top ranks can feed back into the next ranking.

**The re-ranking rule.** score = (clicks + n0 · prior) / (evidence + n0), with n0 = 2. The prior is the retriever's score rescaled to 0–1 for each query. Example: memory A (prior 0.9, 2 clicks in 8 showings) scores (2 + 1.8) / 10 = 0.38, so an unseen memory B with prior 0.5 now ranks above it.

**What I built.**
- `retrieval/loop.py`: `run_loop` (writes a `FeedbackLog`), `prior_scores`, `blended_scores`.
- `retrieval/panel.py`: `render(frame_state, ax)`, the ranking and exposure demo panel.
- `retrieval/loop_report.py` and `experiments/rq2/loop.yaml`.
- `retrieval/test_loop.py`.

**How to check it.**

```sh
python -m pytest -q
python -m retrieval.loop_report --config experiments/rq2/loop.yaml
```

**Result on STUB memories and oracle (wiring check, not a finding).** 200 memories, 20 queries, 50 rounds, k = 10, seed 0, cosine prior, **no learner**, so the ranking is fixed apart from swaps.

| | PBM | Cascade |
|---|---|---|
| Clicks in 1,000 sessions | 2,054 | 1,000 |
| Examined rate, rank 1 / 2 / 10 | 1.00 / 0.47 / 0.09 | 1.00 / 0.27 / 0.00 |
| Share of memories ever shown | 0.58 | 0.58 |
| Share of memories ever examined | 0.58 | 0.31 |

The PBM examination rates follow γ (1, 0.5, …, 0.1) within sampling noise. Under Cascade every one of the 1,000 sessions ended in a click, and 73% clicked at rank 1, because the stub oracle is built from the same embeddings as the cosine prior. How feedback changes rankings is tested with a small test-only learner; the real learners come in steps 6 and 7.

**Checked once against Member 4's code** (branch `m4/step-10-rq4`, not saved as a test): passing `functools.partial(inject_self_grading, leniency=0.4, reinforce=1.0, seed=0)` as `grade` works. With a fixed ranking it gives the same clicks as applying their function to the finished log.

**Decisions.** D-026.

**Added later (D-031).** `run_loop(..., rule="additive", weight=1.0)` scores prior + weight × estimate. See the step 7 note.

**Changed (D-032, D-033).** The defaults are now `rule="mixed"` (half the D-026 score, half the additive score), `explore_prob=0.1` and `alpha_scale="query"`. Exploration: in 10% of sessions one random rank shows a memory drawn from below the top k, so every memory can be reached. The results above used `blend`, no exploration and the whole-table α; `experiments/rq2/loop.yaml` pins those settings and reproduces them.

**Limitations.** Swaps stay within the top k (only exploration brings in other memories), and the log does not mark explored rows. The learner re-reads the whole log after each round, so run time grows with the square of the number of rounds. Not run on real memories or on Colab.

**What the next person needs.**
- Member 4 (reviewer): the log follows the Feedback contract and clicks exist only where a memory was examined. Your runner must pass the memory set and a retriever: `run_loop(memset, oracle, retriever, n_rounds=…, k=…, exposure_model=…, eta=…, swap_prob=…, learner=…, grade=…, seed=…)`. It has no `rank_noise`. A learner is called as `learner(log, query_ids, memory_ids)`.
- Member 2 (RQ1): `learner=None` keeps the ranking fixed. Read D-026 before comparing against the oracle, since n0 affects how strong the loop is.
- Member 1: set `panel_ranking: retrieval.panel:render`. It reads `frame_state["round"]`, and optionally `feedback_log` and `query_id`. Without a log it shows stub data.
