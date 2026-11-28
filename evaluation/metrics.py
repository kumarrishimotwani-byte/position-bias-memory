"""Member 4, step 2: the metrics library.

Two families of metrics:

Ranking quality, scored against the oracle utility (our relevance judgments):
  ndcg_at_k    are the truly useful memories near the top?
  kendall_tau  does the learner order memories the way the oracle does?

Loop severity, computed from the feedback log (how stuck the agent is):
  share_examined  fraction of all memories ever examined
  gini            inequality of retrieval counts (0 = equal, ~1 = one memory gets everything)
  zipf_exponent   slope s in  frequency(rank r) ~ r^(-s); larger = more lopsided

compute_metrics() bundles them into one MetricsRecord (contracts/metrics.py).
"""
from __future__ import annotations

import numpy as np

from contracts import EstimatedUtility, FeedbackLog, MetricsRecord, OracleUtility


# ---------------------------------------------------------------- ranking quality
def dcg(gains: np.ndarray) -> float:
    """Discounted cumulative gain: sum_i gain_i / log2(i + 1), ranks i = 1, 2, ..."""
    gains = np.asarray(gains, dtype=float)
    return float(np.sum(gains / np.log2(np.arange(2, len(gains) + 2))))


def ndcg_at_k(ranked_ids: np.ndarray, oracle_row: np.ndarray, memory_ids: np.ndarray,
              k: int) -> float:
    """NDCG@k of one ranking for one query.

    Gain of a memory = its oracle utility clipped at 0 (a memory that hurts the
    prediction counts as irrelevant, not as negative relevance). Returns NaN when
    no memory has positive utility for this query (NDCG is undefined there).
    """
    gains_all = np.clip(np.asarray(oracle_row, dtype=float), 0, None)
    ideal = dcg(np.sort(gains_all)[::-1][:k])
    if ideal <= 0:
        return float("nan")
    pos = {int(m): i for i, m in enumerate(memory_ids)}
    got = [gains_all[pos[int(m)]] for m in np.asarray(ranked_ids)[:k]]
    return dcg(np.array(got)) / ideal


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall tau-b between two score vectors over the same items.

    For every pair of items: concordant if x and y order them the same way,
    discordant if opposite. tau-b = (C - D) / sqrt((n0 - Tx)(n0 - Ty)), where
    n0 = number of pairs and Tx, Ty = pairs tied in x or y. Returns NaN if
    either vector is constant.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    s = 0.0  # running sum of sign products = C - D
    tx = ty = 0
    for start in range(0, n, 512):  # chunked, so memory stays O(512 * n)
        stop = min(start + 512, n)
        dx = np.sign(x[start:stop, None] - x[None, :])
        dy = np.sign(y[start:stop, None] - y[None, :])
        upper = np.arange(start, stop)[:, None] < np.arange(n)[None, :]  # count each pair once
        s += float(np.sum(dx * dy * upper))
        tx += int(np.sum((dx == 0) & upper))
        ty += int(np.sum((dy == 0) & upper))
    n0 = n * (n - 1) // 2
    denom = np.sqrt(float(n0 - tx) * float(n0 - ty))
    return float(s / denom) if denom > 0 else float("nan")


def _estimate_scores(estimate: EstimatedUtility, qi: int) -> np.ndarray:
    """Estimated values for one query; memories with no evidence tie at the bottom."""
    v = estimate.values[qi].astype(float)
    return np.where(np.isnan(v), -np.inf, v)


def mean_ndcg(estimate: EstimatedUtility, oracle: OracleUtility, k: int) -> float:
    _check_aligned(estimate, oracle)
    scores = [ndcg_at_k(estimate.ranking_for(int(q), k), oracle.utility[i], oracle.memory_ids, k)
              for i, q in enumerate(oracle.query_ids)]
    scores = [s for s in scores if not np.isnan(s)]
    return float(np.mean(scores)) if scores else float("nan")


def mean_kendall_tau(estimate: EstimatedUtility, oracle: OracleUtility) -> float:
    _check_aligned(estimate, oracle)
    taus = []
    for i in range(len(oracle.query_ids)):
        s = _estimate_scores(estimate, i)
        floor = s[np.isfinite(s)].min() - 1 if np.isfinite(s).any() else 0.0
        s = np.where(np.isfinite(s), s, floor)  # unseen memories tie below every seen one
        taus.append(kendall_tau(s, oracle.utility[i]))
    taus = [t for t in taus if not np.isnan(t)]
    return float(np.mean(taus)) if taus else float("nan")


def _check_aligned(estimate: EstimatedUtility, oracle: OracleUtility) -> None:
    if not (np.array_equal(estimate.query_ids, oracle.query_ids)
            and np.array_equal(estimate.memory_ids, oracle.memory_ids)):
        raise ValueError("estimate and oracle must use the same query and memory id order")


def mean_kendall_tau_shown(estimate: EstimatedUtility, oracle: OracleUtility,
                           log: FeedbackLog) -> float:
    """Kendall tau-b per query over only the memories shown for that query.

    The all-memory tau is dominated by ties among never-shown memories when the
    log only ever shows a top-k (RQ4 workflow check, D-019); this variant
    measures ordering quality where the learner actually has evidence.
    """
    _check_aligned(estimate, oracle)
    mpos = {int(m): j for j, m in enumerate(oracle.memory_ids)}
    taus = []
    for i, q in enumerate(oracle.query_ids):
        cols = sorted({mpos[int(m)] for m in log.memory_id[log.query_id == q]})
        if len(cols) < 2:
            continue
        s = _estimate_scores(estimate, i)[cols]
        floor = s[np.isfinite(s)].min() - 1 if np.isfinite(s).any() else 0.0
        taus.append(kendall_tau(np.where(np.isfinite(s), s, floor), oracle.utility[i, cols]))
    taus = [t for t in taus if not np.isnan(t)]
    return float(np.mean(taus)) if taus else float("nan")


# ---------------------------------------------------------------- loop severity
def retrieval_counts(log: FeedbackLog, memory_ids: np.ndarray) -> np.ndarray:
    """How many times each memory was shown (retrieved into the top-k); zeros included."""
    pos = {int(m): i for i, m in enumerate(memory_ids)}
    counts = np.zeros(len(memory_ids), dtype=np.int64)
    np.add.at(counts, [pos[int(m)] for m in log.memory_id], 1)
    return counts


def share_examined(log: FeedbackLog, n_memories: int) -> float:
    """Fraction of all memories examined at least once.

    Uses the log's hidden `examined` column. That is allowed here: this is an
    evaluation metric computed with simulator truth, not a learner.
    """
    return float(len(np.unique(log.memory_id[log.examined])) / n_memories)


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of non-negative counts.

    With counts sorted ascending x_(1) <= ... <= x_(n):
        G = 2 * sum_i i * x_(i) / (n * sum_i x_i) - (n + 1) / n
    0 when every memory is retrieved equally; (n-1)/n when one memory gets all.
    """
    x = np.sort(np.asarray(counts, dtype=float))
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * total) - (n + 1) / n)


def zipf_exponent(counts: np.ndarray) -> float:
    """Least-squares fit of log(frequency) = c - s * log(rank) over memories with
    count > 0; returns s. NaN if fewer than two distinct positive counts."""
    f = np.sort(np.asarray(counts, dtype=float))[::-1]
    f = f[f > 0]
    if len(np.unique(f)) < 2:
        return float("nan")
    ranks = np.arange(1, len(f) + 1)
    slope = np.polyfit(np.log(ranks), np.log(f), 1)[0]
    return float(-slope)


def log_upto_round(log: FeedbackLog, r: int) -> FeedbackLog:
    """The part of the log from rounds 0..r (inclusive)."""
    keep = log.round <= r
    cols = ("round", "query_id", "rank", "memory_id", "examined", "click", "swapped")
    return FeedbackLog(**{c: getattr(log, c)[keep] for c in cols},
                       exposure_model=log.exposure_model, retriever=log.retriever,
                       source=log.source)


# ---------------------------------------------------------------- bundle
def compute_metrics(estimate: EstimatedUtility, oracle: OracleUtility, k: int = 10,
                    seed: int = 0, log: FeedbackLog | None = None,
                    config: str = "") -> MetricsRecord:
    """All metrics for one method after one round. Loop metrics need the log.

    If estimate.round >= 0 the loop metrics use only rounds <= estimate.round,
    so a checkpoint is never scored with feedback from later rounds.

    Same call shape as stubs.metrics.compute_metrics, so it swaps in through
    experiments/components.yaml. The record is labelled "stub" if any input is.
    """
    values = {"ndcg@k": mean_ndcg(estimate, oracle, k),
              "kendall_tau": mean_kendall_tau(estimate, oracle)}
    sources = {estimate.source, oracle.source}
    if log is not None:
        if estimate.round >= 0:  # a checkpoint estimate is scored on the log up to that round
            log = log_upto_round(log, estimate.round)
        counts = retrieval_counts(log, oracle.memory_ids)
        values["share_examined"] = share_examined(log, len(oracle.memory_ids))
        values["gini_retrieval"] = gini(counts)
        values["zipf_exponent"] = zipf_exponent(counts)
        values["custom:kendall_tau_shown"] = mean_kendall_tau_shown(estimate, oracle, log)
        sources.add(log.source)
    values = {name: v for name, v in values.items() if not np.isnan(v)}
    return MetricsRecord(method=estimate.method, round=estimate.round, k=k, values=values,
                         config=config, seed=seed,
                         source="stub" if "stub" in sources else "real")
