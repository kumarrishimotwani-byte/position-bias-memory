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
| oracle top 5 | 3.50 |
| oracle bottom 5 | 5.48 |

Retrieval matters: the best five beat the worst five by 1.98.

## RQ1: 50 rounds of the feedback loop
| ranking | latent error | NDCG@5 |
|---|---|---|
| cosine, fixed | 3.555 | 0.497 |
| the loop | 3.597 | 0.514 |
| loop, clicks erased | 3.615 | 0.514 |
| oracle | 3.172 | 1.000 |

The loop raised error in 7 of 9 runs, by 0.04 on average, against an oracle gap of 0.38.

## What we did not find
No rich-get-richer: every memory was shown, Gini 0.08. The ranking actually moved closer to
the oracle's order. Erasing the clicks made things slightly worse, so the churn of the
re-ranking rule, not biased feedback, did the damage.

## Limitation we state out loud
The model barely distinguishes terrain regimes (useful share 0.364 same regime against
0.340 other), so every effect here is small. A pre-registered fix was tried and rejected by
its own rule.

## Figure
`experiments/rq1/results/stub_rq1_loop.png` - error, NDCG and exposure against round.
