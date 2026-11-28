# RQ4: which bias is the culprit, exposure or self-grading?

```sh
python -m evaluation.rq4 --config experiments/rq4/stub.yaml   # about 6 s
```

This writes three files to `experiments/rq4/results/`:
- `stub_rq4_metrics.csv`: every method, round, seed and metric.
- `stub_rq4.png`: NDCG@5 against round, one panel per condition.
- `stub_rq4_damage.csv`: damage = metric(no_bias) − metric(condition) at the
  last round, paired by seed. Mean and sd are over 5 seeds.

## Status: open-loop REPLAY on stub components, not a result

What this run actually is:
- **Replay, not a closed loop.** The feedback stub builds the whole log
  from a **fixed** ranking first, and the self-grading injector corrupts
  the grades afterwards. Corrupted clicks therefore never affect later
  rankings, so the rich-get-richer loop that RQ4 asks about is absent.
- **PBM is a best case.** The stand-in PBM learner gets the simulator's
  *true* examination probabilities γ; a real learner must estimate them.
- **The verifier is not independent.** LUCID's check is a noisy test of
  the *oracle* utility, so it shares ground truth with the metric.
- The memories, oracle and feedback are synthetic stubs; naive and PBM are
  the D-014 stand-ins.

The numbers below show that the pipeline works and point to mechanisms
worth testing. They must not be quoted as findings.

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
3. **PBM and reinforced self-grading.** PBM fixes exposure bias, but under
   reinforced combined bias it falls below naive (0.513 vs 0.568), likely
   because dividing by small γ boosts inflated clicks at low ranks. Under
   *uniform* combined bias PBM stays above naive (0.631 vs 0.604).
4. **The LUCID verifier is the only method that helps against self-grading**
   (0.576 → 0.603), with the caveat above that its check uses the oracle.
5. **Cascade is misspecified on PBM-generated logs:** it discards every click
   after the first, which is why it trails here. Judge it on Cascade logs.
6. **Kendall τ over all memories** stays near 0.15 everywhere, because most
   memories are never shown and tie. Use `custom:kendall_tau_shown` (D-019).

## Real run: what must be wired first

Remapping components alone is **not** enough for the closed-loop RQ4.
It also needs:

1. **Round-level injection inside the loop (Member 3, step 5).** Call
   `evaluation.bias_injection.inject_self_grading` on each round's
   impressions *before* the ranker updates, so corrupted grades change the
   next ranking.
2. **An estimated-propensity PBM learner (Member 3, step 7)**, with γ
   estimated from randomised swaps, set as `learner_pbm`. The runner gives
   the true γ only to the reference stand-in.
3. **An independent verifier (Member 2)**: `verify(query_id, memory_id)`
   built from the world model's prediction error with and without the
   memory, replacing `oracle_verifier`.
4. **Real memories, oracle and feedback** in components.yaml (Members 2 and 3).

Then copy `stub.yaml` to `real.yaml` and rerun. Outputs and damage rows are
labelled `real` only when every record behind them is real.
