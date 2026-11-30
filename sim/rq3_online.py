"""Chronological memory release for RQ3, using the team model and feedback loop."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
import torch

from contracts import MemorySet, OracleUtility
from evaluation.policy import deployed_policy, prior_for, ranking_settings
from retrieval.learners import naive_learner
from retrieval.loop import run_loop
from retrieval.retrievers import CosineRetriever
from sim.episodes import SimulationConfig, generate_episodes
from worldmodel.error import prediction_error
from worldmodel.memory import build, cut_memories, load_config, make_queries
from worldmodel.oracle import make_oracle
from worldmodel.predictor import get_model


@dataclass
class Batch:
    memories: MemorySet
    oracle: OracleUtility
    prior: np.ndarray
    errors: list[Callable[[tuple[int, ...]], float]]
    oracle_check_delta: float


def prediction_scorer(query):
    @cache
    def score(ids):
        return prediction_error(query, ids, len(ids))

    return score


class ChronologicalBackend:
    def __init__(self, *, simulation_config, model_config, training_seed,
                 batch_episodes, queries_per_episode, cpu_threads, loop_settings):
        torch.set_num_threads(cpu_threads)
        sim = SimulationConfig.from_json(simulation_config)
        cfg = load_config(model_config)
        self.training = build(cfg, generate_episodes(replace(sim, seed=training_seed)),
                              seed=training_seed)
        get_model(self.training)
        self.batch_episodes = batch_episodes
        self.queries_per_episode = queries_per_episode
        self.loop = dict(loop_settings, min_best=cfg["oracle"]["useful_threshold"])
        self.ranking = ranking_settings(run_loop, self.loop)
        self.episodes = None
        self.episode_seed = None
        self.batches = []

    def prepare(self, episodes, seed):
        if (not episodes or self.batch_episodes < 1 or self.queries_per_episode < 1
                or any(ep.source != "real" for ep in episodes)
                or any(a.episode_id >= b.episode_id for a, b in zip(episodes, episodes[1:]))):
            raise ValueError("RQ3 needs real, chronologically ordered episodes and positive batch sizes")
        if any(ep.terrain_seed == self.training.seed for ep in episodes):
            raise ValueError("evaluation terrain must be separate from training terrain")

        embedder = self.training.embedder
        cfg = self.training.cfg["memory"]
        all_memories = cut_memories(episodes, embedder, cfg["window"], cfg["stride"])
        batches = []
        for start in range(self.batch_episodes, len(episodes), self.batch_episodes):
            current = episodes[start:start + self.batch_episodes]
            available = [m for m in all_memories if m.episode_id < current[0].episode_id]
            queries = make_queries(current, embedder, self.queries_per_episode, seed)
            if not available or not queries:
                raise ValueError(f"No eligible memories or queries in batch starting at {start}")
            memories = MemorySet(available, queries, cfg["embed_dim"], "real")
            bundle = replace(self.training, memset=memories)
            memories.bundle = bundle
            for query in queries:
                query.bundle = bundle
            oracle = make_oracle(memories)
            prior = prior_for(CosineRetriever(), memories)
            errors = [prediction_scorer(q) for q in queries]
            # Compare the batched oracle against independent empty and singleton scores.
            max_delta = 0.0
            for row in (0, len(queries) - 1):
                ids = oracle.memory_ids[[0, len(available) // 2, -1]]
                error = errors[row]
                singleton = np.array([error((int(mid),)) for mid in ids])
                utility = oracle.utility[row, [0, len(available) // 2, -1]]
                # Compare errors before subtraction to account for float32 cancellation.
                np.testing.assert_allclose(utility + singleton, error(()), atol=1e-4, rtol=1e-5)
                max_delta = max(max_delta, float(np.max(np.abs(utility + singleton - error(())))))
            batches.append(Batch(memories, oracle, prior, errors, max_delta))
        if not batches:
            raise ValueError("RQ3 needs an evaluation batch after the memory warm-up")
        self.episodes, self.episode_seed, self.batches = episodes, seed, batches

    def __call__(self, case, episodes):
        if episodes is not self.episodes or case.seed != self.episode_seed:
            self.prepare(episodes, case.seed)
        naive, oracle, empty, random = [], [], [], []
        useful_queries = 0
        for index, batch in enumerate(self.batches):
            memory_ids, query_ids = batch.oracle.memory_ids, batch.oracle.query_ids
            # The ranker gets feedback from this query batch only.
            log = run_loop(batch.memories, batch.oracle, CosineRetriever(),
                           n_rounds=case.rounds, k=case.k, eta=case.examination_decay,
                           seed=case.seed + index, learner=naive_learner, **self.loop)
            estimate = naive_learner(log, query_ids, memory_ids)
            policy = deployed_policy("naive", batch.prior, estimate, self.ranking,
                                     query_ids, memory_ids, case.rounds - 1, log.source)
            for qid, error in zip(query_ids, batch.errors, strict=True):
                rng = np.random.default_rng([case.seed, index, int(qid)])
                naive.append(error(tuple(map(int, policy.ranking_for(qid, case.k)))))
                oracle.append(error(tuple(map(int, batch.oracle.ideal_ranking(qid, case.k)))))
                empty.append(error(()))
                random.append(error(tuple(map(int, rng.permutation(memory_ids)[:case.k]))))
            useful_queries += int((batch.oracle.utility.max(axis=1) > self.loop["min_best"]).sum())
        diagnostics = {
            "custom:queries": len(oracle),
            "custom:useful_query_fraction": useful_queries / len(oracle),
            "custom:empty_error": float(np.mean(empty)),
            "custom:random_error": float(np.mean(random)),
            "custom:oracle_check_delta": max(batch.oracle_check_delta for batch in self.batches),
        }
        return [case.record(method, {"prediction_error": float(np.mean(errors)), **diagnostics},
                            source="real") for method, errors in (("naive", naive), ("oracle", oracle))]
