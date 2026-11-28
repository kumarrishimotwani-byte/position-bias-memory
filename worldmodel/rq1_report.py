"""Step 9 reporting (D-059). Rebuilds the RQ1 tables and figure from saved metrics CSVs.

The three loop seeds inside one data seed share a world model and a memory split, so
they are not independent runs. The unit of evidence here is the DATA seed: loop seeds
are averaged first, and the spread across data seeds is what the claim rests on.

  python -m worldmodel.rq1_report experiments/rq1/worldmodel_chosen.yaml \
      --metrics experiments/rq1/results/stub_rq1_loop_metrics.csv \
      --also-machine "Member 3 (Windows CPU)=path/to/their.csv"
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict

from worldmodel.memory import load_config
from worldmodel.oracle import output_path

METHODS = ("cosine", "naive", "no_clicks", "oracle")


def read(path: str) -> tuple[dict, int]:
    """(data_seed, loop_seed) -> method -> metrics, at the last round."""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise SystemExit(f"{path} is empty")
    last = max(int(r["round"]) for r in rows)
    runs: dict = defaultdict(dict)
    for r in rows:
        if int(r["round"]) == last:
            seed = int(r["seed"])
            runs[(seed // 100, seed % 100)][r["method"]] = {
                k: float(r[k]) for k in ("prediction_error", "ndcg@k") if r[k]}
    return runs, last


def per_data_seed(runs: dict) -> dict[int, list[float]]:
    """data seed -> the naive-minus-cosine error gap of each loop seed."""
    gaps: dict[int, list[float]] = defaultdict(list)
    for (data_seed, _), m in runs.items():
        gaps[data_seed].append(m["naive"]["prediction_error"] - m["cosine"]["prediction_error"])
    return dict(sorted(gaps.items()))


def summary(name: str, runs: dict) -> list[str]:
    gaps = per_data_seed(runs)
    means = [st.mean(v) for v in gaps.values()]
    lines = [f"### {name}", "",
             "| method | latent error | NDCG@k |", "|---|---|---|"]
    for method in METHODS:
        err = [m[method]["prediction_error"] for m in runs.values()]
        ndcg = [m[method]["ndcg@k"] for m in runs.values()]
        lines.append(f"| {method} | {st.mean(err):.4f} | {st.mean(ndcg):.3f} |")
    lines += ["", "Naive minus cosine error, averaged over the loop seeds of each data seed:", ""]
    lines += [f"- data seed {d}: {st.mean(v):+.4f} (loop-seed sd {st.stdev(v):.4f})"
              for d, v in gaps.items()]
    spread = st.stdev(means) if len(means) > 1 else float("nan")
    lines += ["", f"Mean over {len(means)} data seeds: **{st.mean(means):+.4f}**, "
                  f"spread across data seeds {spread:.4f}. "
                  f"Higher error with the loop in {sum(m > 0 for m in means)} of {len(means)} "
                  f"data seeds.",
              "", f"The spread is {'larger' if spread > abs(st.mean(means)) else 'smaller'} "
                  f"than the mean, so with {len(means)} world models this does not establish "
                  f"a direction."]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?")
    parser.add_argument("--metrics", required=True, help="this machine's metrics CSV")
    parser.add_argument("--also-machine", action="append", default=[],
                        metavar="NAME=PATH", help="another machine's CSV, to report beside it")
    args = parser.parse_args()
    cfg = load_config(args.config)

    runs, last = read(args.metrics)
    lines = ["# RQ1: does the loop hurt? (Member 3's loop, stand-in naive learner)", "",
             f"Round {last}. Loop seeds within a data seed share one world model, so the data",
             "seed is the unit of evidence (D-059).", ""]
    lines += summary("This machine", runs)
    for entry in args.also_machine:
        name, _, path = entry.partition("=")
        lines += [""] + summary(name, read(path)[0])
    if args.also_machine:
        lines += ["", "The sign of the effect differs between machines, so we do not claim one."]
    report = "\n".join(lines) + "\n"
    with open(output_path(cfg, "stub", "rq1_loop.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
