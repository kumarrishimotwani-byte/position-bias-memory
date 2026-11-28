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
| familiarity-biased self-grading | 0.744 | 0.744 | 0.746 | 0.621 | 0.621 |
| both, uniform | 0.604 | 0.631 | 0.620 | 0.228 | 0.273 |
| both, familiarity-biased | 0.597 | 0.595 | 0.615 | 0.199 | 0.171 |

> **Corrected 2026-11-28 (D-029).** An earlier version of this table used a
> self-grading boost that grew with the log's length and saturated to "every
> examined memory is helpful". The familiarity-biased rows and the claims
> drawn from them (familiarity-biased grading hurting more than exposure bias;
> PBM falling below naive) are withdrawn. The rows above use the bounded form.

Mechanisms to test on real data:
1. **Uniform leniency barely moves rankings** (NDCG damage
   0.007). It maps CTR to
   ℓ + (1−ℓ)·rel, which is order-preserving.
2. **Familiarity-biased grading hurts more than uniform grading, but far less
   than exposure bias** in this replay (NDCG damage
   0.033 vs
   0.137).
3. **PBM (true γ) recovers part of the exposure damage**
   (0.686 vs 0.640). Under
   familiarity-biased combined bias, PBM and naive are equal
   (0.595 vs 0.597): no
   evidence that PBM amplifies grading noise.
4. **The LUCID verifier gives small gains under combined bias**
   (0.615 vs 0.597), with
   the caveat that its check uses the oracle.
5. **Cascade is misspecified on PBM-generated logs:** it discards every click
   after the first. Judge it on Cascade logs.
6. **Kendall τ over all memories** is dominated by ties among never-shown
   memories. Use `custom:kendall_tau_shown` (D-019).

## Closed loop (Member 4 step 9): STUB data, not a result

```sh
python -m evaluation.rq4 --config experiments/rq4/stub_closed_loop.yaml   # about 1 min
```

Each method now runs **inside Member 3's feedback loop** (`retrieval.loop:run_loop`):
it ranks, collects examination and clicks, has this round's clicks corrupted by
the self-grader, re-estimates, and the next round's ranking uses the new
estimate. This removes the replay limitation above. `naive_fixed` is the naive
estimate from the same loop with **no** learner (the retriever ranking never
updates), so comparing it with `naive` isolates the effect of the loop.

NDCG@5 at round 59, mean over 5 seeds (`stub_rq4_closed_loop_damage.csv` has the sd):

| Condition | naive (in loop) | PBM (in loop) | Cascade (in loop) | LUCID (in loop) | naive, ranking never updated |
|---|---|---|---|---|---|
| no bias | 0.943 | 0.943 | 0.841 | 0.943 | 0.943 |
| exposure only (η = 1) | 0.753 | 0.823 | 0.765 | 0.753 | 0.879 |
| uniform self-grading (ℓ = 0.4) | 0.891 | 0.891 | 0.828 | 0.886 | 0.933 |
| familiarity-biased self-grading | 0.869 | 0.869 | 0.823 | 0.870 | 0.911 |
| both, uniform | 0.614 | 0.743 | 0.758 | 0.664 | 0.864 |
| both, familiarity-biased | 0.585 | 0.708 | 0.781 | 0.641 | 0.861 |

What the closed loop shows on stub data:
1. **Exposure bias is the bigger culprit.** NDCG damage to naive is
   0.190 from exposure bias, 0.052 from uniform grading, and
   0.074 from familiarity-biased grading.
2. **The loop amplifies the damage.** The same biases cost naive learning
   0.190 (exposure) and 0.329 (both) when it re-ranks every round,
   but only 0.064 and 0.079 when the ranking never changes.
3. **The two biases compound.** Together they cost 0.329, more than
   0.190 + 0.052.
4. **Corrections help in the loop.** PBM (true γ) reaches 0.743 against naive's 0.614 under both biases.
   LUCID reaches 0.664. Cascade is the most robust under combined bias
   (0.758 / 0.781). A plausible reason, *untested*: Cascade
   ignores clicks after the first one in a session, which is where lenient grading adds fake clicks.

Caveats specific to this stub run:
- **The stub prior is close to the oracle.** The cosine retriever and the
  stub oracle use the same embeddings, so "never update the ranking" is
  unrealistically strong here, and every learner looks worse than
  `naive_fixed`.
- **The re-ranking rule shapes the loop.** Member 3's rule (D-026) is a
  shrunk mean: shown-but-unclicked memories fall below unseen ones, so ranks
  2–10 churn. Whether the loop entrenches or churns depends on it (see the
  review of #13).
- **The remaining stand-ins are unchanged:** PBM gets the true γ, the verifier
  uses the oracle, and the learners are the D-014 stand-ins.

## Real run: what must be wired first

Remapping components alone is **not** enough for the closed-loop RQ4.
It also needs:

1. ~~Round-level injection inside the loop~~ **Done in step 9**:
   `stub_closed_loop.yaml` runs every method inside Member 3's `run_loop`,
   with `inject_self_grading` as its `grade`.
2. **An estimated-propensity PBM learner (Member 3, step 7)**, with γ
   estimated from randomised swaps, set as `learner_pbm`. The runner gives
   the true γ only to the reference stand-in.
3. **An independent verifier (Member 2)**: `verify(query_id, memory_id)`
   built from the world model's prediction error with and without the
   memory, replacing `oracle_verifier`.
4. **Real memories and oracle (Member 2).** Member 2's step 8 notes say the
   real oracle table is not ready to use yet: results differ between
   machines, and regimes barely change usefulness. The loop is already real
   (Member 3).

Then copy `stub_closed_loop.yaml` to `real.yaml` and rerun. Outputs and damage rows are
labelled `real` only when every record behind them is real.
