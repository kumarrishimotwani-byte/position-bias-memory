# RQ1: does the loop hurt? (Member 3's loop, stand-in naive learner)

50 rounds, k=5, pbm, eta=1.0, n0=2.0, data seeds [7, 8, 9], loop seeds [0, 1, 2]
mean click rate per impression: 0.0108

## Mean at the last round (round 49), over all runs

| method | latent error | NDCG@k |
|---|---|---|
| cosine | 3.5545 | 0.497 |
| naive | 3.5971 | 0.514 |
| no_clicks | 3.6145 | 0.514 |
| oracle | 3.1724 | 1.000 |

## Naive minus cosine at the last round, per run (positive error = loop hurts)

| data seed | loop seed | error difference | NDCG difference |
|---|---|---|---|
| 7 | 0 | -0.0526 | +0.0063 |
| 7 | 1 | -0.0765 | +0.0138 |
| 7 | 2 | +0.0136 | +0.0025 |
| 8 | 0 | +0.0275 | +0.0021 |
| 8 | 1 | +0.0030 | +0.0034 |
| 8 | 2 | +0.0012 | +0.0032 |
| 9 | 0 | +0.1557 | +0.0477 |
| 9 | 1 | +0.1543 | +0.0392 |
| 9 | 2 | +0.1566 | +0.0342 |

Error is higher with the loop in 7 of 9 runs; mean difference +0.0425.
share examined (naive, last round): 1.000
Gini of retrieval counts (naive, last round): 0.080
naive minus no_clicks error (what the clicks themselves add): -0.0174
