# RQ4: which bias is the culprit, exposure or self-grading?

```sh
python -m evaluation.rq4 --config experiments/rq4/stub.yaml   # about 6 s
```

This writes three files to `experiments/rq4/results/`:
- `stub_rq4_metrics.csv`: every method, round, seed and metric.
- `stub_rq4.png`: NDCG@5 against round, one panel per condition.
- `stub_rq4_damage.csv`: damage = metric(no_bias) − metric(condition) at the
  last round, paired by seed. Mean and sd are over 5 seeds.

## Status: workflow check on STUB components, not a result

The memories, oracle and feedback are synthetic stubs, and the feedback stub
uses a **fixed** ranking: there is no re-ranking loop yet. Naive and PBM are
the D-014 stand-ins, and PBM is given the true γ. The numbers below show the
pipeline works and point to mechanisms worth testing. They must not be
quoted as findings until the real components replace the stubs (Member 4
steps 9–10).

## What the stub run shows (round 59, mean over 5 seeds)

| Condition | naive NDCG@5 | PBM NDCG@5 | LUCID NDCG@5 | naive τ (shown) | PBM τ (shown) |
|---|---|---|---|---|---|
| no bias | 0.777 | 0.777 | 0.777 | 0.787 | 0.787 |
| exposure only (η = 1) | 0.640 | 0.686 | 0.649 | 0.327 | 0.446 |
| uniform self-grading (ℓ = 0.4) | 0.770 | 0.770 | 0.770 | 0.727 | 0.727 |
| reinforced self-grading | 0.576 | 0.576 | 0.603 | 0.227 | 0.227 |
| both, uniform | 0.604 | 0.631 | 0.620 | 0.228 | 0.273 |
| both, reinforced | 0.568 | 0.513 | 0.592 | 0.126 | −0.017 |

Mechanisms to test on real data:
1. **Uniform leniency barely moves rankings.** It maps CTR to ℓ + (1−ℓ)·rel,
   which is order-preserving. Self-grading hurts when it is uneven: when it
   favours familiar memories, or when it interacts with exposure.
2. **A grader that favours familiar memories does more damage than exposure
   bias alone** (NDCG damage 0.201 vs 0.137).
3. **PBM fixes exposure bias but amplifies self-grading noise.** Under both
   biases it falls below naive, because dividing by small γ boosts inflated
   clicks at low ranks.
4. **The LUCID verifier is the only method that helps against self-grading**
   (0.576 → 0.603).
5. **Cascade is misspecified on PBM-generated logs:** it discards every click
   after the first, which is why it trails here. Judge it on Cascade logs.
6. **Kendall τ over all memories** stays near 0.15 everywhere, because most
   memories are never shown and tie. Use `custom:kendall_tau_shown` (D-019).

## Real run (after integration)

1. Copy `stub.yaml` to `real.yaml`.
2. Point the roles at the real components. Use `overrides:` for Member 3's
   learners (`learner_naive`, `learner_pbm`), and components.yaml for
   memories, oracle and the feedback loop.
3. Rerun. Outputs lose the `stub_` prefix only when no stub is used.
