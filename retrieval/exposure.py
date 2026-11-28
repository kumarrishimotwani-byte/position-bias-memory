"""Member 3, step 4: which ranks get examined, and which get clicked (D-025).

Examination hypothesis:  click = examined AND attractive.

  PBM      rank i is examined with probability gamma_i = 1 / i**eta,
           independently of the other ranks.
  Cascade  read from the top and stop at the first click:
           E(1) = 1,  E(i+1) = E(i) * (1 - C(i))

alpha, the probability that an EXAMINED memory is clicked, comes from the
oracle:  alpha = max(0, utility) / (largest utility for that query)   (D-033)
A memory that does not lower the prediction error is never clicked.

This is the simulated environment. Learners must not read alpha or gamma.
"""
from __future__ import annotations

import numpy as np

from contracts import OracleUtility

EXPOSURE_MODELS = ("pbm", "cascade")
ALPHA_SCALES = ("query", "table")


def attractiveness(oracle: OracleUtility, scale: str = "query",
                   min_best: float = 0.0) -> np.ndarray:
    """alpha for every (query, memory), on the oracle's grid, in [0, 1].

    scale "query": divide by the largest utility of the same query, so every
    query with a useful memory can be clicked. A query whose best utility is not
    above min_best gets alpha = 0 everywhere. If that holds for every query, as
    can happen on a small slice of data, all of alpha is 0: memories are still
    examined and nothing is clicked (D-034).
    scale "table": divide by the largest utility of the whole table (the first
    formula, D-025). One very large value then makes all other clicks rare.
    """
    if scale not in ALPHA_SCALES:
        raise ValueError(f"scale must be one of {ALPHA_SCALES}")
    if not 0 <= min_best < np.inf:
        raise ValueError("min_best must be finite and non-negative")
    utility = np.asarray(oracle.utility, dtype=float)
    best = (utility.max(axis=1, keepdims=True) if scale == "query"
            else np.full((len(utility), 1), utility.max()))
    return np.divide(np.clip(utility, 0, None), best, out=np.zeros_like(utility),
                     where=best > min_best)


def pbm_gamma(k: int, eta: float = 1.0) -> np.ndarray:
    """Examination probability of ranks 1..k. eta = 0 means no position bias."""
    if not 0 <= eta < np.inf:
        raise ValueError("eta must be finite and non-negative")
    return 1.0 / np.arange(1, k + 1, dtype=float) ** eta


def examination_probability(alpha: np.ndarray, model: str, eta: float = 1.0) -> np.ndarray:
    """P(rank i is examined), for memories with attractiveness alpha in rank order."""
    _check(model)
    alpha = np.asarray(alpha, dtype=float)
    if model == "pbm":
        return pbm_gamma(len(alpha), eta)
    # Cascade: examined only if nothing above it was clicked.
    return np.concatenate([[1.0], np.cumprod(1 - alpha[:-1])])[:len(alpha)]


def simulate_session(alpha: np.ndarray, model: str, rng: np.random.Generator,
                     eta: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """One user-style session over one ranking. Returns (examined, click).

    The same number of random draws is used for both models and for every
    ranking, so runs that share a seed are compared on the same randomness.
    eta is ignored by the Cascade model.
    """
    _check(model)
    alpha = np.asarray(alpha, dtype=float)
    look, like = rng.random(len(alpha)), rng.random(len(alpha))
    attracted = like < alpha
    if model == "pbm":
        examined = look < pbm_gamma(len(alpha), eta)
    else:
        clicks_above = np.concatenate([[0], np.cumsum(attracted)[:-1]])[:len(alpha)]
        examined = clicks_above == 0
    return examined, (examined & attracted).astype(np.int8)


def _check(model: str) -> None:
    if model not in EXPOSURE_MODELS:
        raise ValueError(f"exposure_model must be one of {EXPOSURE_MODELS}")
