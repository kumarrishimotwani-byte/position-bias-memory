# Member 4, step 2: metrics library

**What we are doing:** writing the scoring functions that tell us how good a
memory ranking is and how stuck the retrieval loop has become.

**Why:** every research question is answered with these numbers. Course
ideas: ranking evaluation with graded relevance (NDCG), rank correlation
(Kendall tau), and Zipf's law applied to retrieval frequency.

**What I built:** `evaluation/metrics.py`
- `ndcg_at_k`: DCG of the learner's top-k divided by the DCG of the oracle's
  top-k. A tiny example, with oracle utilities 3, 2, 0, 1:
  - Ranking 13, 12, 10 has gains 1, 0, 3, so DCG = 1 + 0 + 3/2 = 2.5.
  - The ideal DCG is 3 + 2/log2(3) + 1/2 ≈ 4.76, so NDCG ≈ 0.53.
- `kendall_tau`: tau-b = (concordant − discordant pairs), normalised for ties.
- `share_examined`, `gini`, `zipf_exponent`, `retrieval_counts`: the loop
  severity metrics.
- `compute_metrics`: bundles them into a MetricsRecord. It has the same call
  shape as the stub, so it swaps in through `components.yaml`.

**How to check it:** `python -m pytest -q evaluation/test_metrics.py`. The
tests compare against hand-computed values, against scipy for tau-b with ties,
and against a known power law for the Zipf fit.

**Decisions:** D-013 (Proposed). The main choices are gain = utility clipped
at 0, and that unseen memories tie at the bottom for tau. The alternatives
are listed in the entry.

**What the next person needs:**
- Members 2 and 3 can switch the `metrics` role from
  `stubs.metrics:compute_metrics` to `evaluation.metrics:compute_metrics`.
- Pass `log=` to get the loop metrics.
