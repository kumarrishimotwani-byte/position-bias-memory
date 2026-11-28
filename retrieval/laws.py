"""Member 3, step 1: Zipf's law and Heaps' law on a token stream.

    Zipf:   frequency of the rank-r token   f(r) = C / r**s
    Heaps:  vocabulary after n tokens       V(n) = K * n**beta

Both are straight lines on log-log axes, so each is fitted by least squares on
the logs. A high R^2 alone does not show that a law holds; look at the plot.
(evaluation/ measures a different Zipf exponent: that of retrieval counts.)
"""
from __future__ import annotations

from collections import Counter

import numpy as np


def _loglog_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Fit log y = a + b log x. Returns (b, exp(a), R^2); R^2 is nan if y is flat."""
    lx, ly = np.log(x), np.log(y)
    b, a = np.polyfit(lx, ly, 1)
    total = float(np.sum((ly - ly.mean()) ** 2))
    resid = float(np.sum((ly - (a + b * lx)) ** 2))
    r2 = 1 - resid / total if total > 1e-12 else float("nan")
    return float(b), float(np.exp(a)), r2


def rank_frequencies(tokens: list[str]) -> np.ndarray:
    """Token frequencies, most frequent first (index 0 is rank 1)."""
    return np.array(sorted(Counter(tokens).values(), reverse=True), dtype=float)


def zipf_fit(tokens: list[str]) -> dict:
    freqs = rank_frequencies(tokens)
    if len(freqs) < 2:
        raise ValueError("Zipf fit needs at least two distinct tokens")
    slope, c, r2 = _loglog_fit(np.arange(1, len(freqs) + 1), freqs)
    return {"s": -slope, "C": c, "r2": r2}


def vocabulary_growth(tokens: list[str]) -> np.ndarray:
    """V(n) for n = 1 .. len(tokens), reading the stream in order."""
    seen: set[str] = set()
    out = np.empty(len(tokens))
    for i, t in enumerate(tokens):
        seen.add(t)
        out[i] = len(seen)
    return out


def heaps_fit(tokens: list[str], n_points: int = 50) -> dict:
    """Fit at log-spaced values of n, so the long tail does not dominate."""
    if len(tokens) < 2:
        raise ValueError("Heaps fit needs at least two tokens")
    v = vocabulary_growth(tokens)
    n = np.unique(np.geomspace(1, len(tokens), n_points).round().astype(int))
    beta, k, r2 = _loglog_fit(n, v[n - 1])
    return {"beta": beta, "K": k, "r2": r2}
