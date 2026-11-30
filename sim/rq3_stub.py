"""RQ3 plumbing check using the shared stubs and simulator rollout scorer."""

import numpy as np

from contracts import EstimatedUtility, Ranking
from sim.scorer import score
from stubs.prediction_error import prediction_error
from stubs.synthetic_feedback import make_synthetic_feedback
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle


def run_case(case, episodes):
    """Run synthetic feedback once and compare raw CTR with synthetic utility."""
    memories = make_synthetic_memories(
        n_memories=64, n_queries=12, n_regimes=len(case.regimes), seed=case.seed
    )
    oracle = make_synthetic_oracle(memories, seed=case.seed)
    log = make_synthetic_feedback(
        oracle, n_rounds=case.rounds, k=case.k, eta=case.examination_decay,
        swap_prob=0.1 if case.k > 1 else 0.0, seed=case.seed
    )
    log.validate()
    counts = np.zeros_like(oracle.utility, dtype=np.int64)
    clicks = np.zeros_like(counts)
    # The skeleton stub emits contiguous query and memory IDs.
    indices = (log.query_id, log.memory_id)
    np.add.at(counts, indices, 1)
    np.add.at(clicks, indices, log.click)
    ctr = np.full_like(oracle.utility, np.nan)
    np.divide(clicks, counts, where=counts > 0, out=ctr)
    estimates = {"naive": ctr, "oracle": oracle.utility}
    scorer_check = float(np.mean([
        item["goal_reached"] and item["hazard_hits"] == 0
        for item in map(score, episodes)
    ]))
    records = []
    for method, values in estimates.items():
        estimate = EstimatedUtility(
            method, oracle.query_ids, oracle.memory_ids, values, counts, source="stub"
        )
        errors = []
        for query in memories.queries:
            ids = estimate.ranking_for(query.query_id, case.k)
            scores = np.nan_to_num(values[query.query_id, ids], nan=-1.0)
            ranking = Ranking(query.query_id, ids, scores, method)
            ranking.validate()
            errors.append(prediction_error(query, ranking, case.k, oracle))
        records.append(case.record(method, {
            "prediction_error": float(np.mean(errors)),
            "share_examined": len(np.unique(log.memory_id[log.examined])) / len(oracle.memory_ids),
            "custom:open_loop_rollout_success": scorer_check,
        }, source="stub"))
    return records
