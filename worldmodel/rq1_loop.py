"""Step 9: RQ1, does the loop hurt? Member 3's feedback loop (D-026) with Member 4's
stand-in naive learner (D-014), on Member 1's episodes and Member 2's oracle.

  cosine : the loop with no learner, so the ranking stays at the cosine prior
  naive  : the same loop; each round the naive click-through estimate re-ranks
  oracle : memories ranked by measured utility (upper bound)
  no_clicks : control, the same loop with every click erased, so only the pushing
              down of shown memories remains

Needs retrieval/ from Member 3's branch. Labelled stub while the learner is a stand-in.
"""
from __future__ import annotations

import dataclasses
import inspect

import numpy as np

from contracts import MetricsRecord, save_records
from contracts.feedback import COLUMNS
from evaluation.metrics import gini, ndcg_at_k, retrieval_counts, share_examined
from evaluation.reference_learners import naive_learner
from retrieval.loop import blended_scores, prior_scores, run_loop
from retrieval.retrievers import CosineRetriever
from worldmodel.error import prediction_error
from worldmodel.memory import build, cli_config
from worldmodel.oracle import make_oracle, output_path


def run_one(bundle, oracle, seed: int) -> tuple[list[MetricsRecord], dict]:
    c, memset = bundle.cfg["rq1_loop"], bundle.memset
    k, ids, queries = c["k"], memset.memory_ids(), memset.queries
    def erase_clicks(log):
        return dataclasses.replace(log, click=np.zeros_like(log.click))

    # Member 3's #21 added a mixed ranking rule, exploration and a per-query
    # attractiveness scale. experiments/rq1/worldmodel.yaml pins them explicitly, and
    # anything their run_loop does not take is dropped, so a later default cannot
    # change this experiment silently (review of PR #24).
    pinned = dict(bundle.cfg.get("loop_settings", {}))
    accepted = inspect.signature(run_loop).parameters
    pinned = {k: v for k, v in pinned.items() if k in accepted}

    def loop(grade=None):
        estimates = []

        def learner(log, query_ids, memory_ids):
            estimates.append(naive_learner(log, query_ids, memory_ids))
            return estimates[-1]

        log = run_loop(memset, oracle, CosineRetriever(), learner=learner, grade=grade,
                       seed=seed, k=k, n_rounds=c["n_rounds"], eta=c["eta"],
                       exposure_model=c["exposure_model"], swap_prob=c["swap_prob"],
                       n0=c["n0"], **pinned)
        return log, estimates

    log, estimates = loop()
    _, control = loop(erase_clicks)
    retriever = CosineRetriever()
    retriever.fit(memset)
    prior = prior_scores(retriever, memset)

    errors = {}  # the model ignores order inside the top k, so cache by the set

    def score(order_of) -> dict:
        err, ndcg = [], []
        for i, q in enumerate(queries):
            ranked = order_of(i)
            key = (i, tuple(sorted(ranked[:k].tolist())))
            if key not in errors:
                errors[key] = prediction_error(q, ranked, k)
            err.append(errors[key])
            ndcg.append(ndcg_at_k(ranked, oracle.row(q.query_id), ids, k))
        return {"prediction_error": float(np.mean(err)), "ndcg@k": float(np.nanmean(ndcg))}

    def by_score(scores):
        return lambda i: ids[np.lexsort((ids, -scores[i]))]

    fixed = {"cosine": score(by_score(prior)),
             "oracle": score(lambda i: oracle.ideal_ranking(queries[i].query_id))}
    records = []
    for r in range(c["n_rounds"]):
        if r % c["eval_every"] and r != c["n_rounds"] - 1:
            continue
        estimate = estimates[r - 1] if r else None  # what the loop ranked with in round r
        naive = score(by_score(blended_scores(prior, estimate, c["n0"])))
        seen = log.round <= r
        upto = dataclasses.replace(log, **{n: getattr(log, n)[seen] for n in COLUMNS})
        naive["share_examined"] = share_examined(upto, len(ids))
        naive["gini_retrieval"] = gini(retrieval_counts(upto, ids))
        no_clicks = score(by_score(blended_scores(prior, control[r - 1] if r else None, c["n0"])))
        for method, values in {"naive": naive, "no_clicks": no_clicks, **fixed}.items():
            records.append(MetricsRecord(method, r, k, dict(values), "rq1:m3_loop_standin_naive",
                                         bundle.seed * 100 + seed, "stub"))
    facts = {"click_rate": float(log.click.mean())}
    return records, facts


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    cfg = cli_config()
    c = cfg["rq1_loop"]
    records, runs, click_rates = [], [], []
    for data_seed in c["data_seeds"]:
        bundle = build(cfg, seed=data_seed)
        oracle = make_oracle(bundle.memset, data_seed)
        for seed in c["loop_seeds"]:
            new, facts = run_one(bundle, oracle, seed)
            records += new
            runs.append((data_seed, seed, new))
            click_rates.append(facts["click_rate"])
            print(f"data seed {data_seed}, loop seed {seed} done", flush=True)
    save_records(records, output_path(cfg, "stub", "rq1_loop_metrics.csv"))

    rounds = sorted({r.round for r in records})

    def curve(rows, method, metric):
        return np.array([np.mean([r.values[metric] for r in rows
                                  if r.method == method and r.round == x]) for x in rounds])

    last = rounds[-1]
    lines = ["# RQ1: does the loop hurt? (Member 3's loop, stand-in naive learner)", "",
             f"{c['n_rounds']} rounds, k={c['k']}, {c['exposure_model']}, eta={c['eta']}, "
             f"n0={c['n0']}, data seeds {c['data_seeds']}, loop seeds {c['loop_seeds']}",
             f"mean click rate per impression: {np.mean(click_rates):.4f}", "",
             f"## Mean at the last round (round {last}), over all runs", "",
             "| method | latent error | NDCG@k |", "|---|---|---|"]
    for method in ("cosine", "naive", "no_clicks", "oracle"):
        lines.append(f"| {method} | {curve(records, method, 'prediction_error')[-1]:.4f} "
                     f"| {curve(records, method, 'ndcg@k')[-1]:.3f} |")
    lines += ["", "## Naive minus cosine at the last round, per run (positive error = loop hurts)",
              "", "| data seed | loop seed | error difference | NDCG difference |",
              "|---|---|---|---|"]
    diffs = []
    for data_seed, seed, rows in runs:
        d = [curve(rows, "naive", m)[-1] - curve(rows, "cosine", m)[-1]
             for m in ("prediction_error", "ndcg@k")]
        diffs.append(d)
        lines.append(f"| {data_seed} | {seed} | {d[0]:+.4f} | {d[1]:+.4f} |")
    worse = sum(d[0] > 0 for d in diffs)
    lines += ["", f"Error is higher with the loop in {worse} of {len(diffs)} runs; "
                  f"mean difference {np.mean([d[0] for d in diffs]):+.4f}.",
              f"share examined (naive, last round): {curve(records, 'naive', 'share_examined')[-1]:.3f}",
              f"Gini of retrieval counts (naive, last round): "
              f"{curve(records, 'naive', 'gini_retrieval')[-1]:.3f}"]
    control_diff = (curve(records, "naive", "prediction_error")[-1]
                    - curve(records, "no_clicks", "prediction_error")[-1])
    lines += [f"naive minus no_clicks error (what the clicks themselves add): {control_diff:+.4f}"]
    report = "\n".join(lines) + "\n"
    with open(output_path(cfg, "stub", "rq1_loop.md"), "w") as f:
        f.write(report)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for method in ("cosine", "naive", "no_clicks", "oracle"):
        axes[0].plot(rounds, curve(records, method, "prediction_error"), label=method)
        axes[1].plot(rounds, curve(records, method, "ndcg@k"), label=method)
    for metric in ("share_examined", "gini_retrieval"):
        axes[2].plot(rounds, curve(records, "naive", metric), label=metric)
    for ax, label in zip(axes, ("latent prediction error", "NDCG@k", "naive loop")):
        ax.set_xlabel("round")
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    fig.suptitle("RQ1: feedback loop with a stand-in naive learner (mean over runs)")
    fig.savefig(output_path(cfg, "stub", "rq1_loop.png"), dpi=150)
    print(report)


if __name__ == "__main__":
    main()
