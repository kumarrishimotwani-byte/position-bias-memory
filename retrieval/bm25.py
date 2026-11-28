"""Member 3, step 2: an inverted index with BM25 scoring (D-022).

    score(q, d) = sum over query terms t of
                  IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

    IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

N documents, df of them contain t, tf = count of t in d, |d| = length of d.
This is the probabilistic IDF ratio with 1 added inside the log, so it is never
negative. Without the 1, a term in more than half the documents lowers a score,
and with our small vocabulary most terms are that common (D-022).
"""
from __future__ import annotations

from collections import Counter

import numpy as np


class InvertedIndex:
    """term -> postings [(document position, term frequency), ...]."""

    def __init__(self, documents: list[list[str]]):
        if not documents:
            raise ValueError("cannot index an empty collection")
        self.n_docs = len(documents)
        self.lengths = np.array([len(d) for d in documents], dtype=float)
        if not self.lengths.sum():
            raise ValueError("every document is empty")
        self.avg_length = float(self.lengths.mean())
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for pos, doc in enumerate(documents):
            for term, tf in Counter(doc).items():
                self.postings.setdefault(term, []).append((pos, tf))

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    def idf(self, term: str) -> float:
        df = self.df(term)
        return float(np.log1p((self.n_docs - df + 0.5) / (df + 0.5)))

    def bm25(self, query_terms: list[str], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
        """BM25 score of every document. Each distinct query term counts once.

        Only the postings of the query terms are visited; a document that
        contains none of them keeps a score of 0.
        """
        scores = np.zeros(self.n_docs)
        for term in dict.fromkeys(query_terms):  # distinct, in a fixed order
            if term not in self.postings:
                continue
            idf = self.idf(term)
            for pos, tf in self.postings[term]:
                norm = k1 * (1 - b + b * self.lengths[pos] / self.avg_length)
                scores[pos] += idf * tf * (k1 + 1) / (tf + norm)
        return scores
