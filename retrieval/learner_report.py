"""Member 3, steps 6-7: check the naive and PBM learners inside the loop.

    python -m retrieval.learner_report --config experiments/rq2/learners.yaml

For each exposure model, three runs share their random numbers: a fixed
ranking, the naive learner in the loop and the PBM learner in the loop.
Reported per run:
  alpha_of_top_k      mean true attractiveness of what is shown, last 10 rounds
  kept_between_rounds share of a query's top k still there one round later,
                      last 10 rounds (high = the ranking has locked in)
  ever_examined       share of memories examined at least once
With `final_ranking: true`, also the top k of the ranking after all the
feedback, without exploration or swaps:
  final_alpha         its mean true attractiveness
  final_new           share of it that was not in the first (prior) top k
Reported for estimates, both learners on the SAME fixed-ranking log:
  error               mean |estimate - alpha| over cells shown at least 10 times
  above_1             share of those estimates larger than 1
and gamma_hat from each PBM-learner run. These are checks of this subsystem;
ranking quality (NDCG, Kendall tau) is measured by evaluation/ (Member 4).
Output is prefixed `stub_` when stub data is used.
"""
from __future__ import annotations

import argparse
import json
import os
from functools import partial

import numpy as np
import yaml

from contracts import FeedbackLog, load_component
from retrieval.exposure import attractiveness, pbm_gamma
from retrieval.learners import estimate_gamma, naive_learner, pbm_learner
from retrieval.loop import prior_scores, ranking_scores, run_loop

LAST = 10        # rounds used for the end-of-run measures
MIN_SHOWN = 10   # impressions before an estimate is scored


def describe_run(log: FeedbackLog, alpha: np.ndarray, q_row: dict, m_col: dict,
                 n_memories: int) -> dict:
    rounds = int(log.round.max()) + 1
    tail = log.round >= rounds - LAST
    shown_alpha = alpha[[q_row[int(q)] for q in log.query_id[tail]],
                        [m_col[int(m)] for m in log.memory_id[tail]]]
    top: dict = {}
    for r, q, m in zip(log.round[tail], log.query_id[tail], log.memory_id[tail]):
        top.setdefault((int(q), int(r)), set()).add(int(m))
    kept = [len(s & top[(q, r + 1)]) / len(s) for (q, r), s in top.items() if (q, r + 1) in top]
    return {
        "alpha_of_top_k": float(shown_alpha.mean()),
        "kept_between_rounds": float(np.mean(kept)) if kept else float("nan"),
        "ever_examined": len(np.unique(log.memory_id[log.examined])) / n_memories,
    }


def final_ranking(cfg: dict, memset, log: FeedbackLog, learner, on_grid: np.ndarray) -> dict:
    """The top k after all feedback, compared with the top k of the prior."""
    loop, k = cfg["loop"], cfg["loop"]["k"]
    retriever = load_component(cfg["retriever"])()
    retriever.fit(memset)
    prior = prior_scores(retriever, memset)
    estimate = None if learner is None else learner(log, memset.query_ids(), memset.memory_ids())
    rule = {key: loop[key] for key in ("rule", "n0", "weight", "mix") if key in loop}
    ids = memset.memory_ids()
    alphas, new = [], []
    for qi, scores in enumerate(ranking_scores(prior, estimate, **rule)):
        top = np.lexsort((ids, -scores))[:k]
        first = np.lexsort((ids, -prior[qi]))[:k]
        alphas.append(on_grid[qi, top].mean())
        new.append(len(set(top.tolist()) - set(first.tolist())) / len(top))
    return {"final_alpha": float(np.mean(alphas)), "final_new": float(np.mean(new))}


def run_seed(cfg: dict, roles: dict, model: str, seed: int) -> tuple[dict, bool]:
    memset = load_component(roles["memories"])(seed=seed, **cfg.get("memories", {}))
    oracle = load_component(roles["oracle"])(memset, seed=seed)
    ids = memset.query_ids(), memset.memory_ids()
    q_row = {int(q): i for i, q in enumerate(oracle.query_ids)}
    m_col = {int(m): j for j, m in enumerate(oracle.memory_ids)}
    alpha = attractiveness(oracle, cfg["loop"].get("alpha_scale", "query"),
                           cfg["loop"].get("min_best", 0.0))
    on_grid = alpha[np.ix_([q_row[int(q)] for q in ids[0]], [m_col[int(m)] for m in ids[1]])]

    pbm = partial(pbm_learner, **cfg["pbm"])
    learners = {"fixed": None, "naive": naive_learner, "pbm": pbm}
    logs = {name: run_loop(memset, oracle, load_component(cfg["retriever"])(),
                           exposure_model=model, learner=learner, seed=seed, **cfg["loop"])
            for name, learner in learners.items()}
    row = {f"{name}:{k}": v for name, log in logs.items()
           for k, v in describe_run(log, alpha, q_row, m_col, len(memset.memories)).items()}

    if cfg.get("final_ranking"):
        for name, learner in learners.items():
            values = final_ranking(cfg, memset, logs[name], learner, on_grid)
            row.update({f"{name}:{k}": v for k, v in values.items()})

    for name, learner in (("naive", naive_learner), ("pbm", pbm)):
        est = learner(logs["fixed"], *ids)
        often = est.counts >= MIN_SHOWN
        row[f"{name}:error"] = float(np.mean(np.abs(est.values - on_grid)[often]))
        row[f"{name}:above_1"] = float(np.mean(est.values[often] > 1))

    true_gamma = pbm_gamma(cfg["loop"]["k"], cfg["loop"]["eta"])
    gamma = estimate_gamma(logs["pbm"], **cfg["pbm"])
    row["gamma_hat:mean_abs_error"] = float(np.mean(np.abs(gamma - true_gamma[:len(gamma)])[1:]))
    row.update({f"gamma_hat:rank_{i + 1}": float(g) for i, g in enumerate(gamma)})
    row["gamma_hat:swapped_sessions"] = int(logs["pbm"].swapped.sum() // 2)
    return row, any(log.source == "stub" for log in logs.values())


def run(config_path: str, out_dir: str | None = None) -> tuple[dict, str]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["components"]) as f:
        roles = yaml.safe_load(f)
    summary = {"config": os.path.basename(config_path), "seeds": cfg["seeds"],
               "true_gamma": pbm_gamma(cfg["loop"]["k"], cfg["loop"]["eta"]).tolist(),
               "models": {}}
    stub = False
    for model in cfg["exposure_models"]:
        results = [run_seed(cfg, roles, model, s) for s in cfg["seeds"]]
        stub = stub or any(s for _, s in results)
        rows = [r for r, _ in results]
        summary["models"][model] = {
            key: {"mean": float(np.mean([r[key] for r in rows])),
                  "sd": float(np.std([r[key] for r in rows], ddof=1)) if len(rows) > 1 else 0.0}
            for key in rows[0]}
    summary = {"source": "stub" if stub else "real", **summary}
    out_dir = out_dir or cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, ("stub_" if stub else "") + cfg["name"] + "_check.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    return summary, path


def main() -> None:
    ap = argparse.ArgumentParser(description="Naive and PBM learner check.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    summary, path = run(args.config, args.out_dir)
    for model, rows in summary["models"].items():
        print(f"\n[{summary['source']}] {model}")
        for key, v in rows.items():
            print(f"  {key:30s} {v['mean']:9.3f}  sd {v['sd']:.3f}")
    print(path)


if __name__ == "__main__":
    main()
