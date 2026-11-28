"""STUB for Member 3's feedback loop: synthetic click logs.

How it works, each round, for each query:
  1. Rank memories with a FIXED noisy ranking (oracle utility + noise), so the
     same memories tend to sit at the top. (The real loop re-ranks from
     feedback; this stub does not learn.)
  2. Optionally swap two random ranks (randomised swaps, for estimating gamma).
  3. Decide which ranks are examined:
       PBM:     rank i is examined with probability gamma_i = 1 / i**eta
       Cascade: examine top-down, stop after the first click
  4. An examined memory is clicked with probability equal to its
     relevance (oracle utility rescaled to [0, 1]).
"""
from __future__ import annotations

import numpy as np

from contracts import FeedbackLog, OracleUtility


def pbm_gamma(k: int, eta: float = 1.0) -> np.ndarray:
    """Examination probability for ranks 1..k under the Position-Based Model."""
    return 1.0 / np.arange(1, k + 1) ** eta


def make_synthetic_feedback(oracle: OracleUtility, n_rounds: int = 50, k: int = 10,
                            exposure_model: str = "pbm", eta: float = 1.0,
                            rank_noise: float = 0.3, swap_prob: float = 0.1,
                            seed: int = 0) -> FeedbackLog:
    rng = np.random.default_rng([seed, 6])  # salted: independent of other stubs
    u = oracle.utility
    rel = np.clip((u - u.min()) / (u.max() - u.min() + 1e-12), 0, 1)  # click prob if examined
    gamma = pbm_gamma(k, eta)
    # Fixed noisy ranking per query: a biased but stable production ranker.
    noisy = u + rank_noise * rng.normal(size=u.shape)
    top = np.argsort(-noisy, axis=1)[:, :k]  # memory column indices

    cols = {c: [] for c in ("round", "query_id", "rank", "memory_id", "examined", "click", "swapped")}
    for r in range(n_rounds):
        for qi, qid in enumerate(oracle.query_ids):
            order = top[qi].copy()
            swapped = np.zeros(k, dtype=bool)
            if k >= 2 and rng.random() < swap_prob:  # a swap needs two ranks
                a, b = rng.choice(k, size=2, replace=False)
                order[[a, b]] = order[[b, a]]
                swapped[[a, b]] = True
            examined = np.zeros(k, dtype=bool)
            click = np.zeros(k, dtype=np.int8)
            if exposure_model == "pbm":
                examined = rng.random(k) < gamma
                click = (examined & (rng.random(k) < rel[qi, order])).astype(np.int8)
            elif exposure_model == "cascade":
                for i in range(k):
                    examined[i] = True
                    if rng.random() < rel[qi, order[i]]:
                        click[i] = 1
                        break
            else:
                raise ValueError("exposure_model must be 'pbm' or 'cascade'")
            cols["round"] += [r] * k
            cols["query_id"] += [int(qid)] * k
            cols["rank"] += list(range(1, k + 1))
            cols["memory_id"] += oracle.memory_ids[order].tolist()
            cols["examined"] += examined.tolist()
            cols["click"] += click.tolist()
            cols["swapped"] += swapped.tolist()

    dtypes = {"round": np.int64, "query_id": np.int64, "rank": np.int64, "memory_id": np.int64,
              "examined": bool, "click": np.int8, "swapped": bool}
    return FeedbackLog(**{c: np.array(v, dtype=dtypes[c]) for c, v in cols.items()},
                       exposure_model=exposure_model, retriever="noisy_oracle_stub",
                       source="stub")
