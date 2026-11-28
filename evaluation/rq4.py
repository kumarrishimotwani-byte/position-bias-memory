"""Member 4, step 10: RQ4 (which bias is the culprit?).

    python -m evaluation.rq4 --config experiments/rq4/stub.yaml

Runs the 2 x 2 design through the runner and adds a summary table:
for each method and metric, the damage relative to the no-bias condition
at the last checkpoint, mean and sd over seeds (paired by seed):

    damage(condition) = metric(no_bias) - metric(condition)   (> 0 = worse)
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

from evaluation.runner import load_config, run

METRICS = ("ndcg@k", "kendall_tau", "custom:kendall_tau_shown")


def damage_table(records, baseline="no_bias"):
    last = max(r.round for r in records)
    val = defaultdict(dict)  # (cond, method, metric) -> {seed: value}
    src = defaultdict(set)   # (cond, method, metric) -> sources of the records used
    for r in records:
        if r.round == last:
            cond = r.config.split(":", 1)[1]
            for m in METRICS:
                if m in r.values:
                    val[(cond, r.method, m)][r.seed] = r.values[m]
                    src[(cond, r.method, m)].add(r.source)
    rows = []
    for (cond, method, metric), by_seed in sorted(val.items()):
        base = val.get((baseline, method, metric), {})
        seeds = sorted(set(by_seed) & set(base))
        d = np.array([base[s] - by_seed[s] for s in seeds])
        v = np.array([by_seed[s] for s in seeds])
        rows.append({"condition": cond, "method": method, "metric": metric, "round": last,
                     "value_mean": v.mean(), "value_sd": v.std(ddof=1) if len(v) > 1 else 0.0,
                     "damage_mean": d.mean(), "damage_sd": d.std(ddof=1) if len(d) > 1 else 0.0,
                     "seeds": len(seeds),
                     # a paired row is "real" only if BOTH sides came only from real records
                     "source": "real" if src[(cond, method, metric)]
                     | src[(baseline, method, metric)] == {"real"} else "stub"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    records, paths = run(args.config, args.out_dir)
    cfg = load_config(args.config)
    out_dir = os.path.dirname(paths[0])
    rows = damage_table(records)
    stub = any(r.source == "stub" for r in records) or any(r["source"] == "stub" for r in rows)
    path = os.path.join(out_dir, ("stub_" if stub else "") + cfg["name"] + "_damage.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(paths + [path]))


if __name__ == "__main__":
    main()
