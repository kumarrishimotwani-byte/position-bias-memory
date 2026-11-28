"""Member 3, step 1: turn numeric rover steps into discrete terms (D-021).

The text analogy:

    character  ->  one feature symbol of a step, e.g. "s2=0.5" (state column 2)
    word       ->  one time step (its state symbols, then its action symbols)
    document   ->  one memory (a window of steps)
    query      ->  the current step (state and action)

1. Quantiser: each number becomes a symbol. A column with few distinct values
   is treated as categorical; any other column is cut into quantile bins.
2. BPE: repeatedly merge the most frequent adjacent pair of symbols. Merges
   stay inside a step, so a one-step query is tokenised exactly like any step
   stored in a memory.
3. Terms: a step emits its base symbols AND every merged piece built on the way,
   so a query can still match a memory that shares only part of a step.

Only Query.state and Query.action are read. Query.target_next_state is the
answer being predicted and must never influence retrieval.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from contracts import Memory, MemorySet, Query

JOIN = "+"  # "s2=1" merged with "s3=1" is written "s2=1+s3=1"


class Quantiser:
    """Maps each column of a (n, dim) array to symbols such as "s0=b2"."""

    def __init__(self, prefix: str, n_bins: int = 4, max_categories: int = 16):
        if n_bins < 2 or max_categories < 1:
            raise ValueError("need n_bins >= 2 and max_categories >= 1")
        self.prefix = prefix
        self.n_bins = n_bins
        self.max_categories = max_categories
        self.columns: list[tuple[str, np.ndarray]] | None = None  # (kind, values or edges)

    def fit(self, rows: np.ndarray) -> "Quantiser":
        rows = _finite(rows)
        self.columns = []
        for col in rows.T:
            values = np.unique(col)
            if len(values) <= self.max_categories:
                self.columns.append(("category", values))
            else:
                cuts = np.linspace(0, 1, self.n_bins + 1)[1:-1]
                self.columns.append(("bin", np.unique(np.quantile(col, cuts))))
        return self

    def symbols(self, row: np.ndarray) -> list[str]:
        if self.columns is None:
            raise RuntimeError("fit the quantiser first")
        row = _finite(row)
        if row.shape != (len(self.columns),):
            raise ValueError(f"expected {len(self.columns)} values, got shape {row.shape}")
        out = []
        for i, (v, (kind, ref)) in enumerate(zip(row, self.columns)):
            if kind == "bin":
                label = f"b{int(np.searchsorted(ref, v, side='right'))}"
            else:
                # A category never seen in any memory gets "?", which matches no memory.
                label = f"{v:g}" if v in ref else "?"
            out.append(f"{self.prefix}{i}={label}")
        return out


def _finite(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("states and actions must be finite")
    return a


def _merge_pair(word: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Replace each non-overlapping occurrence of `pair`, left to right."""
    out, i = [], 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            out.append(word[i] + JOIN + word[i + 1])
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def learn_bpe(words: Counter, num_merges: int, min_pair_count: int = 2) -> list[tuple[str, str]]:
    """Learn merges from word counts {tuple of symbols: frequency}.

    Each round merges the most frequent adjacent pair. Ties go to the pair that
    sorts first, so the result does not depend on the order of the input. Stops
    early when no pair occurs at least `min_pair_count` times.
    """
    words = Counter(words)
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pairs: Counter = Counter()
        for word, freq in words.items():
            for pair in zip(word, word[1:]):
                pairs[pair] += freq
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        if pairs[best] < min_pair_count:
            break
        merges.append(best)
        merged: Counter = Counter()
        for word, freq in words.items():
            merged[_merge_pair(word, best)] += freq
        words = merged
    return merges


def apply_bpe(word: tuple[str, ...], merges: list[tuple[str, str]]):
    """Apply the merges in learned order.

    Returns (final segmentation, merged pieces created along the way).
    """
    pieces: list[str] = []
    for pair in merges:
        new = _merge_pair(word, pair)
        if len(new) != len(word):
            pieces += [pair[0] + JOIN + pair[1]] * (len(word) - len(new))
            word = new
    return word, pieces


class StateTokenizer:
    """Fit on the memories, then tokenise memories and queries the same way."""

    def __init__(self, n_bins: int = 4, max_categories: int = 16, num_merges: int = 100,
                 min_pair_count: int = 2):
        self.num_merges = num_merges
        self.min_pair_count = min_pair_count
        self.state_quantiser = Quantiser("s", n_bins, max_categories)
        self.action_quantiser = Quantiser("a", n_bins, max_categories)
        self.merges: list[tuple[str, str]] | None = None

    def fit(self, memset: MemorySet) -> "StateTokenizer":
        """Learn bins and merges from the memories only (the document collection)."""
        if not memset.memories:
            raise ValueError("cannot fit a tokenizer on an empty memory set")
        self.state_quantiser.fit(np.concatenate([m.window_states for m in memset.memories]))
        self.action_quantiser.fit(np.concatenate([m.window_actions for m in memset.memories]))
        words: Counter = Counter()
        for m in memset.memories:
            words.update(self._memory_words(m))
        self.merges = learn_bpe(words, self.num_merges, self.min_pair_count)
        return self

    # words: base symbols, before any merge
    def _word(self, state, action=None) -> tuple[str, ...]:
        word = self.state_quantiser.symbols(state)
        if action is not None:
            word += self.action_quantiser.symbols(action)
        return tuple(word)

    def _memory_words(self, memory: Memory) -> list[tuple[str, ...]]:
        """One word per state. The final state of a window has no action."""
        actions = memory.window_actions
        return [self._word(s, actions[t] if t < len(actions) else None)
                for t, s in enumerate(memory.window_states)]

    def _apply(self, word):
        if self.merges is None:
            raise RuntimeError("fit the tokenizer first")
        return apply_bpe(word, self.merges)

    # tokens: the BPE segmentation (used for the Zipf and Heaps checks)
    def memory_tokens(self, memory: Memory) -> list[str]:
        return [t for w in self._memory_words(memory) for t in self._apply(w)[0]]

    # terms: base symbols plus every merged piece (used for indexing and search)
    def step_terms(self, state, action=None) -> list[str]:
        word = self._word(state, action)
        return list(word) + self._apply(word)[1]

    def memory_terms(self, memory: Memory) -> list[str]:
        return [t for w in self._memory_words(memory) for t in list(w) + self._apply(w)[1]]

    def query_terms(self, query: Query) -> list[str]:
        return self.step_terms(query.state, query.action)
