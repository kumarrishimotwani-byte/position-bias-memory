# Poster panel: world model, oracle utility and RQ1 (Member 2)

## The question
The rover's world model retrieves past drives to predict what happens next. Clicks only
reach memories that were examined, and examination falls off with rank. Does that loop make
the world model worse?

## How utility is measured
u(query, memory) = error with no memory - error with that memory alone, in the model's own
latent space. Positive means it helped, negative means it misled. The simulator gives the
true next state, so this is measured, not judged by a person.

## What the oracle table shows (141 memories, 170 queries, real episodes)
| context | mean latent error |
|---|---|
| no memory | 4.57 |
| random 5 | 4.16 |
| best 5 by utility | 3.50 |
| worst 5 by utility | 5.48 |

Retrieval matters: the best five beat the worst five by 1.98.

## RQ1: 50 rounds of the feedback loop
| ranking | latent error | NDCG@5 |
|---|---|---|
| cosine, fixed | 3.555 | 0.497 |
| the loop | 3.568 | 0.630 |
| loop, clicks erased | 3.615 | 0.514 |
| reference (utility) | 3.172 | 1.000 |

## What we found
The loop makes the **ranking** clearly better: NDCG 0.497 to 0.630, in every run. It leaves
**prediction error** unchanged within noise: per world model -0.072, -0.005, +0.117, a mean
of +0.013 against a spread of 0.096. Erasing the clicks makes error worse, so the feedback
helps and the re-ranking churn hurts.

## What we did not find
No rich-get-richer. Every memory was shown by the last round; Gini of retrieval counts 0.128.

## The catch
Everything depends on how attractiveness is derived from utility. The first mapping left a
click rate of 0.011 and a second machine then got the opposite sign. Per-query scaling gives
0.163 and the picture above. We report both rather than picking one.

## Limitation we state out loud
The model barely distinguishes terrain regimes (useful share 0.364 same regime against 0.340
other), so a loop that damaged regime-specific recall might not show here at all. A
pre-registered fix was tried and rejected by its own rule (D-056).

## Figure
`experiments/rq1/results/stub_rq1_loop.png` - error, NDCG and exposure against round.
