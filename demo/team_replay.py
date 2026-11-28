"""Assemble one coherent poster replay from the team's actual components."""
from __future__ import annotations

from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from contracts import Episode, FeedbackLog, MemorySet, MetricsRecord, OracleUtility
from demo.shell import FrameData, Panel


PREVIEW_NOTE = (
    "Integration preview with a provisional oracle. The ranking and prediction show the same "
    "memories. NDCG and Gini summarize the selected drive's queries in the feedback replay."
)


def _replay_frames(
    episode: Episode, log: FeedbackLog, oracle: OracleUtility, k: int,
) -> FrameData:
    from evaluation.metrics import gini, ndcg_at_k

    rankings = []
    rounds = []
    counts = Counter()
    for rnd in range(episode.length):
        current = log.round == rnd
        counts.update(log.memory_id[current])
        scores = []
        for query_id in oracle.query_ids:
            rows = np.flatnonzero(current & (log.query_id == query_id))
            ids = log.memory_id[rows[np.argsort(log.rank[rows])]]
            if query_id == oracle.query_ids[rnd]:
                rankings.append(ids)
            score = ndcg_at_k(ids, oracle.row(query_id), oracle.memory_ids, k)
            if np.isfinite(score):
                scores.append(score)
        values = {"gini_retrieval": gini([counts[m] for m in oracle.memory_ids])}
        if scores:
            values["ndcg@k"] = float(np.mean(scores))
        rounds.append(MetricsRecord("naive", rnd, k, values, "poster:integration_preview",
                                    oracle.seed, log.source))

    def frame_data(step):
        # The terminal frame retains the latest logged retrieval. Prediction stops there.
        rnd = min(step, episode.length - 1)
        query_id = int(oracle.query_ids[rnd])
        return {
            "round": rnd, "query_id": query_id,
            "feedback_log": log, "metrics": rounds, "retrieved_ids": rankings[rnd],
        }

    return frame_data


def build_team_replay(
    episodes: list[Episode], episode_id: int | None = None, config_path: str | Path | None = None,
) -> tuple[Episode, dict[str, Panel], FrameData]:
    """Return the held-out drive, real panel callbacks and aligned frame data."""
    if not episodes or any(episode.source != "real" for episode in episodes):
        raise ValueError("The team preview requires a dataset of real simulator episodes")

    from evaluation.panel import render as render_metrics
    from retrieval.learners import naive_learner
    from retrieval.loop import run_loop
    from retrieval.panel import render as render_ranking
    from retrieval.retrievers import CosineRetriever
    from worldmodel.memory import build, load_config, make_queries
    from worldmodel.oracle import make_oracle
    from worldmodel.panel import render as render_prediction

    cfg = load_config(config_path)
    bundle = build(cfg, episodes=episodes)
    eligible = [episode for episode in bundle.splits["query"] if episode.length]
    chosen = next((episode for episode in eligible if episode_id in (None, episode.episode_id)), None)
    if chosen is None:
        options = ", ".join(str(episode.episode_id) for episode in eligible)
        raise ValueError(f"Choose a drive from the world model's held-out query split: {options}")

    queries = make_queries([chosen], bundle.embedder, chosen.length, bundle.seed)
    memories = bundle.memset.memories
    k = cfg["eval"]["k"]
    if not 1 <= k <= len(memories):
        raise ValueError("The world-model eval.k must be positive and fit the replay memory store")
    subset = MemorySet(memories, queries, bundle.memset.embed_dim, bundle.memset.source)
    subset.bundle = bundle  # Member 2's oracle resolves the trained predictor from this bundle.
    oracle = make_oracle(subset, seed=bundle.seed)
    log = run_loop(subset, oracle, CosineRetriever(), seed=bundle.seed,
                   n_rounds=chosen.length, k=k, learner=naive_learner,
                   rule="blend", explore_prob=0.0, alpha_scale="table")

    panels = {
        "panel_prediction": partial(render_prediction, bundle=bundle),
        "panel_ranking": render_ranking,
        "panel_metrics": render_metrics,
    }
    return chosen, panels, _replay_frames(chosen, log, oracle, k)
