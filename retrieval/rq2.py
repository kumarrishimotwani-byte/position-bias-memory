"""Member 3, step 10: RQ2, can position-bias corrections recover memory utility?

    python -m retrieval.rq2 --config experiments/rq2/rq2_stub.yaml
    python -m retrieval.rq2 --config experiments/rq2/rq2_real.yaml --workers 10

The design, including the rule for calling a method helpful, is D-036 for the
rehearsal and D-037 for the real run.

Seeds: with `seeds`, one seed drives both the data and the loop. With
`data_seeds` and `loop_seeds`, loop seeds are averaged within each data seed
first and differences are paired over data seeds; the metrics CSV keeps every
run, with seed = 100 * data seed + loop seed.

Two comparisons, each in every (exposure, prior, rule, seed) cell:
  own_loop  each learner drives its own feedback loop; scored is the ranking it
            would show after the last round (no exploration or swaps)
  same_log  every learner estimates from the one log of the no-learning run;
            scored are its estimates alone. This does not depend on the
            ranking rule, so it is computed under the first rule only.
Differences are paired by seed and taken against naive.

Writes <name>_metrics.csv (Metrics contract), <name>_summary.csv and
<name>.png, prefixed stub_ if anything used is a stub.
"""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial

import numpy as np
import yaml

from contracts import (EstimatedUtility, MetricsRecord, OracleUtility, load_component,
                       save_records)
from evaluation.metrics import mean_ndcg
from retrieval.exposure import attractiveness, pbm_gamma
from retrieval.learners import pbm_estimate
from retrieval.loop import PolicyEstimate, prior_scores, ranking_scores

NDCG = "ndcg@k"
CLICKABLE = "custom:ndcg_clickable"  # NDCG over the queries that can be clicked (D-037)
SECONDARY = (NDCG, "kendall_tau", "share_examined", "gini_retrieval", CLICKABLE)
BASELINE = "naive"


# --- statistics ----------------------------------------------------------------

def t_critical(df: int, level: float = 0.95) -> float:
    """Two-sided Student t critical value, by integrating the density."""
    if df < 1:
        raise ValueError("need at least one degree of freedom")
    # t = sqrt(df) * tan(theta) turns the density into cos(theta) ** (df - 1)
    theta = np.linspace(0, np.pi / 2, 200001)
    density = np.cos(theta) ** (df - 1)
    area = np.concatenate([[0], np.cumsum((density[1:] + density[:-1]) / 2)])
    return float(np.sqrt(df) * np.tan(np.interp(level, area / area[-1], theta)))


def paired_summary(method: np.ndarray, baseline: np.ndarray) -> dict:
    """Mean difference with its 95% t interval and the verdict of D-036."""
    d = np.asarray(method, float) - np.asarray(baseline, float)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return {"seeds": len(d), "diff": float("nan"), "low": float("nan"),
                "high": float("nan"), "wins": int((d > 0).sum()), "verdict": "unclear"}
    mean = float(d.mean())
    half = t_critical(len(d) - 1) * float(d.std(ddof=1)) / np.sqrt(len(d))
    low, high = mean - half, mean + half
    verdict = "helps" if low > 0 else "hurts" if high < 0 else "unclear"
    return {"seeds": len(d), "diff": mean, "low": float(low), "high": float(high),
            "wins": int((d > 0).sum()), "verdict": verdict}


# --- one cell --------------------------------------------------------------------

def learners_for(cfg: dict, roles: dict, exposure: dict) -> dict:
    out = {"fixed": None,
           "naive": load_component(roles["learner_naive"]),
           "pbm": partial(load_component(roles["learner_pbm"]), **cfg["pbm"]),
           "cascade": load_component(roles["learner_cascade"])}
    if exposure["exposure_model"] == "pbm":  # a true gamma exists only under PBM
        gamma = pbm_gamma(cfg["loop"]["k"], exposure["eta"])

        def pbm_true_gamma(log, query_ids, memory_ids):
            return pbm_estimate(log, query_ids, memory_ids, gamma)

        out["pbm_true_gamma"] = pbm_true_gamma
    return out


def clickable_ndcg(estimate: EstimatedUtility, oracle: OracleUtility, rows: np.ndarray,
                   k: int) -> float:
    """NDCG@k over the given query rows only."""
    some = replace(estimate, query_ids=estimate.query_ids[rows],
                   values=estimate.values[rows], counts=estimate.counts[rows])
    table = OracleUtility(oracle.query_ids[rows], oracle.memory_ids, oracle.utility[rows],
                          oracle.definition, oracle.seed, oracle.source)
    return mean_ndcg(some, table, k)


def run_cell(cfg: dict, roles: dict, exposure: str, prior_name: str, seed: int,
             loop_seed: int | None = None):
    """All rules and methods for one (exposure, prior, data seed, loop seed).

    Returns (records, control gap or None).
    """
    metrics = load_component(roles["metrics"])
    memset = load_component(roles["memories"])(seed=seed, **cfg.get("memories", {}))
    oracle = load_component(roles["oracle"])(memset, seed=seed)
    ids = memset.query_ids(), memset.memory_ids()
    if not (np.array_equal(ids[0], oracle.query_ids)
            and np.array_equal(ids[1], oracle.memory_ids)):
        raise ValueError("the oracle table and memory set must share one grid")
    loop_seed = seed if loop_seed is None else loop_seed
    clickable = np.flatnonzero(attractiveness(
        oracle, cfg["loop"].get("alpha_scale", "query"),
        cfg["loop"].get("min_best", 0.0)).max(axis=1) > 0)
    settings = cfg["exposure"][exposure]
    learners = learners_for(cfg, roles, settings)
    make_prior = lambda: load_component(cfg["priors"][prior_name])()
    loop = dict(cfg["loop"], **settings)
    k = cfg["metrics_k"]
    retriever = make_prior()
    retriever.fit(memset)
    prior = prior_scores(retriever, memset)
    records, control = [], None

    def score(comparison, rule, method, values, source, log=None):
        estimate_type = PolicyEstimate if log is not None else EstimatedUtility
        estimate = estimate_type(method, *ids, values, np.ones(values.shape, np.int64),
                                 source=source)
        record = metrics(estimate, oracle, k=k, seed=seed, log=log,
                         config=f"{exposure}|{prior_name}|{rule}|{comparison}")
        if cfg.get("clickable_measure") and len(clickable):
            value = clickable_ndcg(estimate, oracle, clickable, k)
            if not np.isnan(value):
                record.values[CLICKABLE] = value
        records.append(record)

    def feedback(learner, rule):
        return load_component(roles["feedback"])(
            memset, oracle, make_prior(), learner=learner, rule=rule, seed=loop_seed, **loop)

    for rule_index, rule in enumerate(cfg["rules"]):
        score_rule = {key: loop[key] for key in ("n0", "weight", "mix")}
        fixed_log = None
        for name, learner in learners.items():
            log = feedback(learner, rule)
            estimate = None if learner is None else learner(log, *ids)
            if learner is None:
                fixed_log = log
            shown = ranking_scores(prior, estimate, rule=rule, **score_rule)
            score("own_loop", rule, name, shown, log.source, log)
        score("own_loop", rule, "oracle", oracle.utility.astype(float), oracle.source)

        if rule_index == 0:  # the no-learning log is the same under every rule
            estimates = {name: learner(fixed_log, *ids) for name, learner in learners.items()
                         if learner is not None}
            for name, estimate in estimates.items():
                score("same_log", rule, name, estimate.values, estimate.source
                      if name != "cascade" else fixed_log.source)
            if settings["exposure_model"] == "pbm" and settings["eta"] == 0:
                a, b = estimates["naive"].values, estimates["pbm_true_gamma"].values
                if not np.array_equal(np.isnan(a), np.isnan(b)):
                    raise RuntimeError("control failed: PBM and naive cover different memories")
                control = float(np.nanmax(np.abs(a - b)))
                if control > 1e-12:
                    raise RuntimeError(f"control failed: PBM differs from naive by {control}")

    if cfg.get("far_lite"):
        far = load_component(cfg["far_lite"])()
        far.fit(memset)
        score("own_loop", cfg["rules"][0], "far_lite", prior_scores(far, memset), memset.source)
    return records, control


# --- many seeds ------------------------------------------------------------------

def seed_pairs(cfg: dict) -> list[tuple[int, int]]:
    """(data seed, loop seed) for every run."""
    if "data_seeds" in cfg:
        return [(d, s) for d in cfg["data_seeds"] for s in cfg["loop_seeds"]]
    return [(s, s) for s in cfg["seeds"]]


def _job(job):
    return run_cell(*job)


def average_loop_seeds(records: list[MetricsRecord]) -> list[MetricsRecord]:
    """One record per (cell, method, data seed), from records of every loop seed."""
    groups: dict = {}
    for r in records:
        groups.setdefault((r.config, r.method, r.seed // 100), []).append(r)
    out = []
    for (config, method, data_seed), rs in groups.items():
        names = set.intersection(*(set(r.values) for r in rs))
        values = {n: float(np.mean([r.values[n] for r in rs])) for n in sorted(names)}
        out.append(MetricsRecord(method, rs[0].round, rs[0].k, values, config, data_seed,
                                 rs[0].source))
    return out


# --- summary and figure ----------------------------------------------------------

def summarise(records: list[MetricsRecord], rules: list[str]) -> list[dict]:
    """One row per (cell, method, metric): mean, and the paired difference from naive."""
    table: dict = {}
    for r in records:
        for metric in SECONDARY:
            if metric in r.values:
                table.setdefault((r.config, metric), {}).setdefault(r.method, {})[r.seed] = \
                    r.values[metric]
    rows = []
    for (config, metric), methods in table.items():
        exposure, prior, rule, comparison = config.split("|")
        # FAR-lite is a fixed ranking, scored once; compare it within the first rule
        base = methods.get(BASELINE, {})
        for method, by_seed in methods.items():
            shared = sorted(set(by_seed) & set(base))
            stats = paired_summary(np.array([by_seed[s] for s in shared]),
                                   np.array([base[s] for s in shared]))
            if method == BASELINE:
                stats.update(verdict="baseline")
            elif method == "oracle":
                stats.update(verdict="reference")
            elif metric not in (NDCG, CLICKABLE):
                stats.update(verdict="")  # the verdict rule applies to NDCG only
            rows.append({"exposure": exposure, "prior": prior, "rule": rule,
                         "comparison": comparison, "method": method, "metric": metric,
                         "mean": float(np.mean(list(by_seed.values()))), **stats})
    return rows


STYLES = (("fixed", "no learning", "#6b6a66", "s"), ("pbm", "PBM", "#2a78d6", "o"),
          ("cascade", "Cascade", "#eb6834", "D"),
          ("pbm_true_gamma", "PBM, true γ (diagnostic)", "#1baf7a", "^"),
          ("far_lite", "FAR-lite", "#eda100", "v"))


CORRECTIONS = ("pbm", "cascade", "pbm_true_gamma")
BASELINES = ("fixed", "far_lite")


def plot(path: str, rows: list[dict], cfg: dict, stub: bool,
         groups: tuple = (("corrections", CORRECTIONS), ("baselines", BASELINES)),
         title: bool = True) -> None:
    """Paired differences from naive: one row of panels per group of methods.

    Panels in a row share their x axis, so priors can be compared by eye, and the
    small corrections are not squeezed by the much larger baseline differences.
    """
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rule = cfg["rules"][0]
    priors, exposures = list(cfg["priors"]), list(cfg["exposure"])
    pick = {(r["exposure"], r["prior"], r["method"]): r for r in rows
            if r["rule"] == rule and r["comparison"] == "own_loop" and r["metric"] == NDCG}
    fig, axes = plt.subplots(len(groups), len(priors), squeeze=False, sharex="row", sharey="row",
                             layout="constrained",
                             figsize=(3.6 * len(priors), (0.62 * len(exposures) + 0.75) * len(groups)
                                      + (0.9 if title else 0.35)))
    shown: dict = {}
    for line, (group, methods) in zip(axes, groups):
        styles = [st for st in STYLES if st[0] in methods]
        for ax, prior in zip(line, priors):
            ax.axvline(0, color="#262624", linewidth=0.9)
            for row, exposure in enumerate(exposures):
                for slot, (method, label, colour, marker) in enumerate(styles):
                    r = pick.get((exposure, prior, method))
                    if r is None:
                        continue
                    y = row + (slot - (len(styles) - 1) / 2) * 0.22
                    mark = ax.errorbar(r["diff"], y, fmt=marker, color=colour, markersize=5,
                                       xerr=[[r["diff"] - r["low"]], [r["high"] - r["diff"]]],
                                       capsize=2, linewidth=1.4)
                    shown.setdefault(label, mark)
            ax.set_title(f"{group}, starting retriever: {prior}", fontsize=8.5)
            ax.set_xlabel("NDCG@5 minus naive (95% interval)", fontsize=8)
            ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(left=False, labelsize=7.5)
        line[0].set_yticks(range(len(exposures)),
                           [e.replace("_", " ") + " exposure" for e in exposures])
        line[0].set_ylim(len(exposures) - 0.5, -0.5)
    fig.legend(shown.values(), shown.keys(), loc="outside lower center", ncol=len(shown),
               fontsize=7.5, frameon=False)
    if title:
        note = (" [STUB DATA: pipeline rehearsal, not a result]" if stub
                else "\n" + cfg.get("figure_note", ""))
        fig.suptitle(f"RQ2, own loop, {rule} rule: right of the line beats naive" + note,
                     fontsize=9)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def load_summary(path: str) -> list[dict]:
    """Summary rows as written by run(), with the plotted columns as numbers."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in ("mean", "diff", "low", "high"):
            r[key] = float(r[key])
    return rows


def replot(config_path: str, out_dir: str | None = None,
           paper_figure: str | None = None) -> list[str]:
    """Redraw the figures from a saved summary, without running anything again."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    out_dir = out_dir or cfg["output_dir"]
    summary = os.path.join(out_dir, cfg["name"] + "_summary.csv")
    stub = not os.path.exists(summary)
    if stub:
        summary = os.path.join(out_dir, "stub_" + cfg["name"] + "_summary.csv")
    rows = load_summary(summary)
    paths = [summary.replace("_summary.csv", ".png")]
    plot(paths[0], rows, cfg, stub)
    if paper_figure:  # corrections only; the baselines are in the paper's table
        plot(paper_figure, rows, cfg, stub, groups=(("corrections", CORRECTIONS),), title=False)
        paths.append(paper_figure)
    return paths


def run(config_path: str, out_dir: str | None = None, progress: bool = False,
        workers: int = 1):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["components"]) as f:
        roles = yaml.safe_load(f)
    jobs = [(cfg, roles, exposure, prior, data_seed, loop_seed)
            for exposure in cfg["exposure"] for prior in cfg["priors"]
            for data_seed, loop_seed in seed_pairs(cfg)]
    records, controls = [], []

    def collect(results):
        for done, (job, (new, control)) in enumerate(zip(jobs, results), 1):
            if "data_seeds" in cfg:
                for r in new:
                    r.seed = 100 * job[4] + job[5]
            records.extend(new)
            if control is not None:
                controls.append(control)
            if progress and done % 10 == 0:
                print(f"done {done} of {len(jobs)} cells", flush=True)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(_job, jobs))  # results come back in job order
    else:
        collect(map(_job, jobs))
    stub = any(r.source == "stub" for r in records)
    units = average_loop_seeds(records) if "data_seeds" in cfg else records
    rows = summarise(units, cfg["rules"])
    out_dir = out_dir or cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, ("stub_" if stub else "") + cfg["name"])
    paths = [prefix + "_metrics.csv", prefix + "_summary.csv", prefix + ".png"]
    save_records(records, paths[0])
    with open(paths[1], "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", *rows[0]])
        writer.writeheader()
        writer.writerows({"source": "stub" if stub else "real", **r} for r in rows)
    plot(paths[2], rows, cfg, stub)
    return rows, controls, paths


def report(rows: list[dict], controls: list[float], cfg_rules: list[str],
           metric: str = NDCG) -> str:
    lines = []
    label = "NDCG@5" if metric == NDCG else metric
    for comparison, rule in [("own_loop", r) for r in cfg_rules] + [("same_log", cfg_rules[0])]:
        title = f"{comparison}, {rule} rule" if comparison == "own_loop" else comparison
        lines.append(f"\n== {title}: {label} (difference from naive, 95% interval, seeds won)")
        for r in rows:
            if (r["comparison"], r["rule"], r["metric"]) == (comparison, rule, metric):
                diff = ("" if r["verdict"] == "baseline" else
                        f"{r['diff']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] "
                        f"{r['wins']:2d}/{r['seeds']}  {r['verdict']}")
                lines.append(f"  {r['exposure']:8s} {r['prior']:7s} {r['method']:15s} "
                             f"{r['mean']:.3f}  {diff}")
    if controls:
        lines.append(f"\ncontrol (no bias, PBM true gamma = naive): passed in {len(controls)} "
                     f"runs, max difference {max(controls):.1e}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="RQ2 comparison from a config.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--replot", action="store_true",
                    help="redraw the figures from the saved summary; run nothing")
    ap.add_argument("--paper-figure", help="with --replot, also draw the corrections-only figure")
    args = ap.parse_args()
    if args.replot:
        print("\n".join(replot(args.config, args.out_dir, args.paper_figure)))
        return
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    rows, controls, paths = run(args.config, args.out_dir, progress=True, workers=args.workers)
    print(report(rows, controls, cfg["rules"]))
    if cfg.get("clickable_measure"):
        print(report(rows, [], cfg["rules"], CLICKABLE))
    if not cfg.get("far_lite"):
        print("FAR-lite: not available (far_lite is null)")
    print("\n".join(paths))


if __name__ == "__main__":
    main()
