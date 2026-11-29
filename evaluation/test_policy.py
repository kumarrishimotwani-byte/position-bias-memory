"""Member 4: the scored policy must break ties the way the loop shows them (D-073)."""
import numpy as np

from contracts import OracleUtility
from evaluation.metrics import compute_metrics
from evaluation.policy import deployed_policy
from retrieval.loop import _rank_indices

RANKING = {"rule": "mixed", "n0": 2.0, "weight": 1.0, "mix": 0.5}


def tied_policy(memory_ids):
    prior = np.zeros((1, len(memory_ids)))  # every memory tied
    return deployed_policy("frozen", prior, None, RANKING, np.array([0]),
                           np.asarray(memory_ids), round_=0, source="stub")


def test_ties_rank_by_ascending_memory_id_like_the_loop():
    # Reviewer's case: memory IDs [30, 10] in column order, equal scores.
    policy = tied_policy([30, 10])
    assert policy.ranking_for(0, 1).tolist() == [10]
    loop_order = np.array([30, 10])[_rank_indices(np.array([30, 10]), policy.values[0])]
    assert policy.ranking_for(0).tolist() == loop_order.tolist() == [10, 30]


def test_tied_ndcg_scores_the_memory_the_loop_shows():
    # Only memory 10 is useful. The loop shows 10 first, so NDCG@1 must be 1, not 0.
    policy = tied_policy([30, 10])
    oracle = OracleUtility(np.array([0]), np.array([30, 10]), np.array([[0.0, 1.0]], dtype=np.float32),
                           source="stub")
    rec = compute_metrics(policy, oracle, k=1)
    assert rec.values["ndcg@k"] == 1.0
