"""Contract 5: Feedback log.

Producer: Member 3 (retrieval/ loop).  Consumer: Member 4 (evaluation/).

One row per impression: in round r, for query q, memory m was shown at rank i.
This is our "click log".

  click     1 if the memory was examined AND judged helpful, else 0.
            An unexamined memory always has click = 0, exactly like a search
            result nobody looked at. Learners see ONLY clicks.
  examined  the simulator's hidden truth: was rank i actually examined?
            Real click logs never contain this. It is kept only for tests and
            analysis; naive/PBM/Cascade learners must NOT read it.
  swapped   True if this impression came from a randomised rank swap
            (used to estimate the examination probabilities gamma_i).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COLUMNS = ("round", "query_id", "rank", "memory_id", "examined", "click", "swapped")


@dataclass
class FeedbackLog:
    round: np.ndarray      # (N,) int, starts at 0
    query_id: np.ndarray   # (N,) int
    rank: np.ndarray       # (N,) int, 1-based position in the ranking
    memory_id: np.ndarray  # (N,) int
    examined: np.ndarray   # (N,) bool, hidden truth (see module doc)
    click: np.ndarray      # (N,) int8, 0 or 1
    swapped: np.ndarray    # (N,) bool
    exposure_model: str = "pbm"   # "pbm" or "cascade"
    retriever: str = "unknown"
    source: str = "real"          # "real" or "stub"

    def __len__(self) -> int:
        return int(len(self.round))

    def validate(self) -> None:
        n = len(self)
        for c in COLUMNS:
            if getattr(self, c).shape != (n,):
                raise ValueError(f"column {c} must have shape ({n},)")
        if np.any(self.rank < 1):
            raise ValueError("rank is 1-based")
        if not np.all(np.isin(self.click, (0, 1))):
            raise ValueError("click must be 0 or 1")
        if np.any((self.click == 1) & ~self.examined):
            raise ValueError("a click can only happen on an examined memory")
        if self.exposure_model not in ("pbm", "cascade"):
            raise ValueError("exposure_model must be 'pbm' or 'cascade'")
        if self.source not in ("real", "stub"):
            raise ValueError("source must be 'real' or 'stub'")

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame({c: getattr(self, c) for c in COLUMNS})

    def save(self, path: str) -> None:
        self.validate()
        np.savez_compressed(path, **{c: getattr(self, c) for c in COLUMNS},
                            exposure_model=self.exposure_model, retriever=self.retriever,
                            source=self.source)

    @classmethod
    def load(cls, path: str) -> "FeedbackLog":
        d = np.load(path)
        return cls(**{c: d[c] for c in COLUMNS}, exposure_model=str(d["exposure_model"]),
                   retriever=str(d["retriever"]), source=str(d["source"]))
