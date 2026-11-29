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

> **Corrected 2026-11-28 (D-070).** An earlier version of this table used a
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

Each method runs **inside Member 3's feedback loop** (`retrieval.loop:run_loop`):
it ranks, collects examination and clicks, has this round's clicks corrupted by
the self-grader, re-estimates, and the next round's ranking uses the new
estimate. Loop settings are pinned in the config (rule `blend`, no exploration,
`alpha_scale: table`; D-072).

**What is scored (D-073).** `ndcg@k` and `kendall_tau*` score each method's
**deployed policy**: the ordering the loop shows next, `ranking_scores(prior,
estimate, rule, ...)`, before exploration and swaps. `naive_fixed` is the loop
with no learner, so its deployed policy is the **frozen** retriever ranking. The
learner's raw estimate, a post-hoc inference from the log, is kept separately
as `custom:estimate_*` in the metrics CSV.

Deployed-policy NDCG@5 at round 59, mean over 5 seeds
(`stub_rq4_closed_loop_damage.csv` has the sd):

| Condition | naive | PBM (true γ) | Cascade † | LUCID ‡ | frozen ranking (`naive_fixed`) |
|---|---|---|---|---|---|
| no bias | 0.945 | 0.945 | 0.797 | 0.946 | 0.859 |
| exposure only (η = 1) | 0.725 | 0.826 | 0.689 | 0.725 | 0.859 |
| uniform self-grading (ℓ = 0.4) | 0.912 | 0.912 | 0.826 | 0.909 | 0.859 |
| familiarity-biased self-grading | 0.892 | 0.892 | 0.848 | 0.892 | 0.859 |
| both, uniform | 0.647 | 0.751 | 0.722 | 0.682 | 0.859 |
| both, familiarity-biased | 0.620 | 0.718 | 0.759 | 0.663 | 0.859 |

† Every condition here uses **PBM-generated sessions**, so for Cascade this is a
misspecification stress case, not a test of Cascade on Cascade-like behaviour.
‡ LUCID's verifier checks the oracle, so it is an oracle-assisted stand-in.

What the closed loop shows on stub data:
1. **Without bias, learning from feedback helps.** The adaptive naive policy
   reaches 0.945, against 0.859 for the frozen ranking.
2. **Exposure bias turns the loop harmful.** With position bias the adaptive
   naive policy falls to 0.725, below the frozen ranking. With both biases it
   falls to 0.647.
3. **Exposure bias is the bigger culprit.** It costs the naive policy 0.221,
   against 0.034 for uniform grading and 0.053 for
   familiarity-biased grading. Together they cost 0.298, more than the sum
   (0.254).
4. **PBM (true γ) recovers much of the exposure damage** (0.826; 0.751
   under both biases) but stays below the frozen ranking. LUCID helps under
   combined bias (0.682 vs 0.647).

Caveats specific to this stub run:
- **The stub prior is already good.** The cosine retriever and the stub oracle
  use the same embeddings, so the frozen ranking is a strong baseline.
- **The ranking rule matters.** These numbers are for the `blend` rule (D-026);
  Member 3's newer rules and exploration are not tested here.
- **Stand-ins remain:** PBM gets the true γ (Member 3's estimated-γ learner can
  be set as `learner_pbm`), LUCID uses the oracle, and memories and oracle are
  stubs.
- **Earlier claims are withdrawn.** A previous version of this section scored
  the learners' raw estimates and claimed the loop "amplifies damage 3–4×".
  Those were post-hoc inferences, not deployed rankings. The raw-estimate
  numbers are still in the metrics CSV as `custom:estimate_ndcg@k` (for
  example, naive 0.614 vs frozen-log naive 0.864 under both biases).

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
4. **Real memories and oracle (Member 2).** The checksummed fixed-corpus
   oracle table is on main (`experiments/rq1/results/oracle_utility.npz`,
   D-058), with stated limits: it does not reproduce exactly across machines,
   and regimes barely change usefulness. It is a ground truth for scoring,
   not an independent LUCID verifier (item 3 is still needed). The loop is
   already real (Member 3).

Then copy `stub_closed_loop.yaml` to `real.yaml` and rerun. Outputs and damage rows are
labelled `real` only when every record behind them is real.
