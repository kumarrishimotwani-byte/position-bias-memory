"""Member 3, step 3 (stretch): personalised PageRank over a memory graph (D-023).

    r = d * (P^T r + s * v) + (1 - d) * v

r   score of each memory (sums to 1)
P   follow-a-link probabilities: 1 / out-degree for each outgoing edge
d   damping: probability of following a link instead of jumping
v   personalisation: where a jump lands (memories that match the query)
s   total score sitting on sinks (no outgoing edge), sent back through v

    retrieval.pagerank:PageRankRetriever
"""
from __future__ import annotations

import numpy as np

from contracts import MemorySet, Query
from retrieval.retrievers import _ScoringRetriever, _unit


def personalised_pagerank(links: list[list[int]], v: np.ndarray, d: float = 0.85,
                          tol: float = 1e-12, max_iter: int = 1000) -> np.ndarray:
    """Power iteration. links[i] lists the nodes that node i points to."""
    n = len(links)
    if not 0 <= d < 1:
        raise ValueError("damping d must lie in [0, 1)")
    v = np.asarray(v, dtype=float)
    if v.shape != (n,) or np.any(v < 0) or v.sum() <= 0:
        raise ValueError("v needs one non-negative weight per node, not all zero")
    v = v / v.sum()
    out_degree = np.array([len(x) for x in links])
    source = np.repeat(np.arange(n), out_degree)
    target = np.fromiter((j for x in links for j in x), dtype=np.int64, count=out_degree.sum())
    sink = out_degree == 0

    r = v.copy()
    for _ in range(max_iter):
        followed = np.bincount(target, weights=r[source] / out_degree[source], minlength=n)
        new = d * (followed + r[sink].sum() * v) + (1 - d) * v
        change = np.abs(new - r).sum()
        r = new
        if change < tol:
            return r
    raise RuntimeError(f"PageRank did not converge in {max_iter} iterations")


def _top_positive(similarity: np.ndarray, ids: np.ndarray, n: int) -> np.ndarray:
    """Positions of the n largest positive similarities; ties to the smaller id."""
    order = np.lexsort((ids, -similarity))[:n]
    return order[similarity[order] > 0]


class PageRankRetriever(_ScoringRetriever):
    name = "pagerank"

    def __init__(self, n_neighbours: int = 10, n_seeds: int = 10, damping: float = 0.85):
        if n_neighbours < 1 or n_seeds < 1 or not 0 <= damping < 1:
            raise ValueError("need n_neighbours >= 1, n_seeds >= 1 and 0 <= damping < 1")
        self.n_neighbours, self.n_seeds, self.damping = n_neighbours, n_seeds, damping

    def _index(self, memories: MemorySet) -> None:
        self.matrix = _unit(memories.memory_embeddings())
        similarity = self.matrix @ self.matrix.T
        np.fill_diagonal(similarity, -np.inf)  # no self-links
        self.links = [_top_positive(row, self.memory_ids, self.n_neighbours).tolist()
                      for row in similarity]

    def personalisation(self, query: Query) -> np.ndarray:
        similarity = self.matrix @ _unit(query.embedding)
        seeds = _top_positive(similarity, self.memory_ids, self.n_seeds)
        if not len(seeds):  # nothing resembles the query: ordinary PageRank
            return np.full(len(similarity), 1 / len(similarity))
        v = np.zeros(len(similarity))
        v[seeds] = similarity[seeds]
        return v / v.sum()

    def score_all(self, query: Query) -> np.ndarray:
        return personalised_pagerank(self.links, self.personalisation(query), self.damping)
