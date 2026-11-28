"""Step 9: RQ1, does the loop hurt?

The feedback loop and naive learner here are a MOCK until Member 3's steps 5 and 6
exist, so every output is labelled stub.
"""
from __future__ import annotations

import numpy as np

from contracts import FeedbackLog, MetricsRecord, save_records
from evaluation.metrics import gini, ndcg_at_k, retrieval_counts, share_examined
from stubs.synthetic_feedback import pbm_gamma
from worldmodel.error import prediction_error
from worldmodel.memory import build, cli_config, phases_of
from worldmodel.oracle import output_path, utility_matrix


class MockLoop:
    """PBM exposure; value = clicks / times shown; score = cosine + value_weight * value."""

    def __init__(self, memory_ids, cfg: dict, seed: int):
        self.c, self.threshold = cfg["rq1"], cfg["oracle"]["useful_threshold"]
        self.ids = np.asarray(memory_ids)
        self.rng = np.random.default_rng([seed, 28])
        self.clicks = np.zeros(len(self.ids))
        self.shown = np.zeros(len(self.ids))
        self.rows = []  # (round, query_id, rank, memory_id, examined, click, swapped)

    def rank(self, similarity, available) -> np.ndarray:
        """Column indices of the memories, best first."""
        index = np.flatnonzero(available)
        cand = index[np.argsort(-similarity[index], kind="stable")][:self.c["candidates"]]
        value = self.clicks[cand] / np.maximum(self.shown[cand], 1)
        return cand[np.argsort(-(similarity[cand] + self.c["value_weight"] * value), kind="stable")]

    def feedback(self, round_: int, query_id: int, ranking, utility_row) -> None:
        top = ranking[:self.c["k"]]
        examined = self.rng.random(len(top)) < pbm_gamma(len(top), self.c["eta"])
        click = examined & (utility_row[top] > self.threshold)
        self.shown[top] += 1
        self.clicks[top] += click
        self.rows += [(round_, query_id, r + 1, self.ids[j], examined[r], click[r], False)
                      for r, j in enumerate(top)]

    def log(self) -> FeedbackLog:
        cols = list(zip(*self.rows))
        types = (np.int64, np.int64, np.int64, np.int64, bool, np.int8, bool)
        log = FeedbackLog(*[np.array(c, dtype=t) for c, t in zip(cols, types)],
                          exposure_model="pbm", retriever="mock_naive_loop", source="stub")
        log.validate()
        return log


def run_seed(bundle, eval_util, feed_util, seed: int) -> list[MetricsRecord]:
    c = bundle.cfg["rq1"]
    k = c["k"]
    memories, queries = bundle.memset.memories, bundle.memset.queries
    ids = bundle.memset.memory_ids()
    M = bundle.memset.memory_embeddings()
    phase_of, regimes = phases_of(bundle.episodes)
    mem_phase = np.array([phase_of[m.episode_id] for m in memories])
    rng = np.random.default_rng([seed, 29])
    loop = MockLoop(ids, bundle.cfg, seed)
    records, round_ = [], 0
    for phase in range(len(regimes)):  # time moves forward; memories accumulate
        available = mem_phase <= phase
        feed = [i for i, q in enumerate(bundle.far_queries) if phase_of[q.episode_id] == phase]
        test = [i for i, q in enumerate(queries) if phase_of[q.episode_id] == phase]
        if not available.any() or not feed or not test:
            raise ValueError(f"phase {phase} lacks memories or queries; use more episodes")
        for _ in range(c["rounds_per_phase"]):
            for i in rng.choice(feed, min(c["queries_per_round"], len(feed)), replace=False):
                q = bundle.far_queries[i]
                loop.feedback(round_, q.query_id, loop.rank(M @ q.embedding, available),
                              feed_util[i])
            log = loop.log()
            loop_values = {
                "share_examined": share_examined(log, len(ids)),
                "gini_retrieval": gini(retrieval_counts(log, ids)),
            }
            scores = {name: {"prediction_error": [], "ndcg@k": []}
                      for name in ("naive", "cosine", "oracle")}
            index = np.flatnonzero(available)
            for i in test:
                q = queries[i]
                sim = M @ q.embedding
                orders = {"naive": loop.rank(sim, available),
                          "cosine": index[np.argsort(-sim[index], kind="stable")],
                          "oracle": index[np.argsort(-eval_util[i, index], kind="stable")]}
                for name, order in orders.items():
                    scores[name]["prediction_error"].append(prediction_error(q, ids[order], k))
                    # ideal ranking is taken over the memories that exist so far
                    scores[name]["ndcg@k"].append(
                        ndcg_at_k(ids[order], eval_util[i, index], ids[index], k))
            for name, s in scores.items():
                values = {"prediction_error": float(np.mean(s["prediction_error"]))}
                if np.isfinite(s["ndcg@k"]).any():
                    values["ndcg@k"] = float(np.nanmean(s["ndcg@k"]))
                if name == "naive":
                    values.update(loop_values)
                records.append(MetricsRecord(name, round_, k, values, "rq1:mock_loop", seed, "stub"))
            round_ += 1
    return records


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    cfg = cli_config()
    b = build(cfg)
    eval_util = utility_matrix(b, b.memset.queries)
    feed_util = utility_matrix(b, b.far_queries)
    records = [r for s in cfg["rq1"]["seeds"] for r in run_seed(b, eval_util, feed_util, s)]
    save_records(records, output_path(cfg, "stub", "rq1_mockloop_metrics.csv"))

    def curve(method, metric):
        by_round = {}
        for r in records:
            if r.method == method and metric in r.values:
                by_round.setdefault(r.round, []).append(r.values[metric])
        rounds = sorted(by_round)
        return np.array(rounds), np.array([np.mean(by_round[x]) for x in rounds])

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for name in ("naive", "cosine", "oracle"):
        axes[0].plot(*curve(name, "prediction_error"), label=name)
    axes[0].set_ylabel("latent prediction error")
    x, oracle_err = curve("oracle", "prediction_error")
    for name in ("naive", "cosine"):
        axes[1].plot(x, curve(name, "prediction_error")[1] - oracle_err, label=f"{name} - oracle")
    axes[1].set_ylabel("gap to oracle")
    for metric in ("share_examined", "gini_retrieval"):
        axes[2].plot(*curve("naive", metric), label=metric)
    for ax in axes:
        ax.set_xlabel("round")
        ax.legend(fontsize=8)
    fig.suptitle("RQ1 with a MOCK feedback loop (STUB, not a project result)")
    path = output_path(cfg, "stub", "rq1_mockloop.png")
    fig.savefig(path, dpi=150)

    print("MOCK loop, mean over all rounds and seeds:")
    for name in ("naive", "cosine", "oracle"):
        print(f"  {name:7s} error={curve(name, 'prediction_error')[1].mean():.4f} "
              f"ndcg={curve(name, 'ndcg@k')[1].mean():.3f}")
    gap = curve("naive", "prediction_error")[1] - curve("cosine", "prediction_error")[1]
    half = len(gap) // 2
    print(f"  naive - cosine error: first half {gap[:half].mean():+.4f}, "
          f"second half {gap[half:].mean():+.4f}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
