# Poster panel: retrieval, exposure and RQ2 (Member 3)

## The question
A memory can only earn credit if it is examined, and examination depends on rank. Can
click-model corrections recover which memories are really useful?

## The idea in one example
Memory A is worth 0.45 and sits at rank 1. Memory B is worth 0.60 and sits at rank 2,
which is examined half as often. Click-through rate gives A 0.45 and B 0.30, so B ranks
lower. Dividing by the examination probability (0.30 / 0.5) gives B 0.60 again.

## What runs
Memories are documents, the rover's current state is the query. BM25 over state tokens,
cosine or a hybrid ranks them; the agent examines ranks under a position-based (PBM) or
Cascade model; naive, PBM or Cascade learners re-rank each round. 10% of sessions show a
memory from below the top 10, and 10% swap two ranks, which is how examination
probabilities are estimated.

## RQ2: NDCG@5 after 50 rounds (10 world models x 3 loop seeds; higher is better)
| how the agent browses, starting retriever | no learning | naive | PBM | Cascade | FAR-lite |
|---|---|---|---|---|---|
| PBM, cosine | 0.373 | 0.524 | **0.532** | 0.486 | 0.401 |
| PBM, BM25 | 0.380 | 0.473 | **0.499** | 0.451 | 0.401 |
| Cascade, cosine | 0.373 | 0.483 | 0.484 | **0.513** | 0.401 |
| Cascade, BM25 | 0.380 | 0.453 | 0.468 | **0.482** | 0.401 |
| no bias, cosine | 0.373 | **0.591** | 0.590 | 0.513 | 0.401 |
| no bias, BM25 | 0.380 | **0.548** | **0.548** | 0.482 | 0.401 |

## What we found
- A correction helps mainly when it matches how the agent browses. PBM beat naive in both
  PBM cases and one of two Cascade cases; Cascade beat naive in both Cascade cases and
  lost in both PBM cases.
- Without position bias neither correction helps, as it should be.
- Learning from clicks, even biased ones, beats not learning (by 0.07 to 0.22).

## What we did not find
- A large recovery: no correction closed more than 6% of the gap to a perfect ranking.
- The full ordering: rank agreement with the truth (Kendall tau) stays below 0.05.
- Concentration of exposure: retrieval is more even with learning than without.

## The catch
- With PBM exposure and the cosine start, PBM with estimated probabilities beat PBM with
  the true ones (a comparison added after seeing results), so part of that gain is not
  the correction itself.
- Cascade's gain disappears when all methods read one shared log.
- FAR-lite is not compared like for like: click learners are scored on queries they got
  feedback on.
- The world model barely separates terrain regimes; one seed has only 11 queries that can
  ever be clicked, another 136. Clicks are simulated from the same utility used to score.

## Figures
- `experiments/rq2/results/rq2_real.png`: differences from naive with 95% intervals.
- `paper/member3-retrieval.png`: the loop and the worked example.

## Live demo cues (ranking and exposure panel)
1. Each cell is a rank, labelled with the memory shown there: grey not examined, blue
   examined, orange clicked.
2. Point at a grey cell: that memory could not earn credit this round, however useful.
3. The count under the panel is the number of distinct memories examined so far.
4. Say that the colours are the simulator's view. A learner sees only the clicks.

## Likely questions
- *Why not just use click-through rate?* It treats "never looked at" as "unhelpful".
- *Where do the examination probabilities come from?* From random swaps of two ranks.
- *Why simulate?* Only a simulator gives the true value of every memory to score against.
