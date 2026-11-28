"""Contract 7: Metrics.

Producer: Member 4 (evaluation/).  Consumers: everyone (results, plots, demo).

One MetricsRecord = the scores of one method after one round of one run.
Records are written to CSV under experiments/<rq>/ by the experiment runner.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field

# Standard metric names. Anything else must start with "custom:".
METRIC_NAMES = (
    "ndcg@k",          # ranking quality vs the oracle, in [0, 1]
    "kendall_tau",     # rank agreement with the oracle, in [-1, 1]
    "share_examined",  # fraction of memories ever examined, in [0, 1]
    "gini_retrieval",  # inequality of retrieval counts, in [0, 1]
    "zipf_exponent",   # slope of retrieval frequency vs rank (log-log)
    "prediction_error",  # downstream latent prediction error (lower is better)
    "task_success",      # downstream rover task success rate, in [0, 1]
)
RANGES = {"ndcg@k": (0, 1), "kendall_tau": (-1, 1), "share_examined": (0, 1),
          "gini_retrieval": (0, 1), "task_success": (0, 1)}


@dataclass
class MetricsRecord:
    method: str
    round: int
    k: int
    values: dict = field(default_factory=dict)  # metric name -> float
    config: str = ""        # config file that produced it
    seed: int = 0
    source: str = "real"    # "real" or "stub"

    def validate(self) -> None:
        for name, v in self.values.items():
            if name not in METRIC_NAMES and not name.startswith("custom:"):
                raise ValueError(f"unknown metric {name!r}; use a standard name or 'custom:...'")
            if name in RANGES:
                lo, hi = RANGES[name]
                if not (lo - 1e-9 <= v <= hi + 1e-9):
                    raise ValueError(f"{name}={v} outside [{lo}, {hi}]")
        if self.source not in ("real", "stub"):
            raise ValueError("source must be 'real' or 'stub'")


def save_records(records: list[MetricsRecord], path: str) -> None:
    names = sorted({n for r in records for n in r.values})
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "round", "k", "config", "seed", "source", *names])
        for r in records:
            r.validate()
            w.writerow([r.method, r.round, r.k, r.config, r.seed, r.source,
                        *[r.values.get(n, "") for n in names]])


def load_records(path: str) -> list[MetricsRecord]:
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            base = {k: row.pop(k) for k in ("method", "round", "k", "config", "seed", "source")}
            out.append(MetricsRecord(method=base["method"], round=int(base["round"]),
                                     k=int(base["k"]), config=base["config"],
                                     seed=int(base["seed"]), source=base["source"],
                                     values={n: float(v) for n, v in row.items() if v != ""}))
    return out
