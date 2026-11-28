# RQ1: does the loop hurt? (Member 3's loop, stand-in naive learner)

Round 49. Loop seeds within a data seed share one world model, so the data
seed is the unit of evidence (D-059).

### This machine

| method | latent error | NDCG@k |
|---|---|---|
| cosine | 3.5545 | 0.497 |
| naive | 3.5678 | 0.630 |
| no_clicks | 3.6145 | 0.514 |
| oracle | 3.1724 | 1.000 |

Naive minus cosine error, averaged over the loop seeds of each data seed:

- data seed 7: -0.0720 (loop-seed sd 0.0449)
- data seed 8: -0.0047 (loop-seed sd 0.0160)
- data seed 9: +0.1165 (loop-seed sd 0.0018)

Mean over 3 data seeds: **+0.0133**, spread across data seeds 0.0955. Higher error with the loop in 1 of 3 data seeds.

The spread is larger than the mean, so with 3 world models this does not establish a direction.
