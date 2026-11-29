"""The saved RQ2 table shown in the demo's Results tab. Read from the result file, never typed in."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "experiments/rq2/results/rq2_real_summary.csv"
METHODS = ("fixed", "naive", "pbm", "cascade", "far_lite")


def load_results(path: Path = SUMMARY) -> list[dict]:
    """NDCG@5 per browsing model and starting retriever (mixed rule, own loop).

    Each method has its mean and the saved verdict against naive.
    """
    import csv

    rows: dict[tuple, dict] = {}
    with open(path, encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if (r["source"], r["rule"], r["comparison"], r["metric"]) != ("real", "mixed", "own_loop", "ndcg@k") \
                    or r["method"] not in METHODS:
                continue
            row = rows.setdefault((r["exposure"], r["prior"]),
                                  {"exposure": r["exposure"], "prior": r["prior"],
                                   "seeds": int(r["seeds"]), "values": {}})
            row["values"][r["method"]] = {"mean": float(r["mean"]), "verdict": r["verdict"]}
    return list(rows.values())
