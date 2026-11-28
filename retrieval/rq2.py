"""Member 3, step 10: RQ2, can position-bias corrections recover memory utility?

    python -m retrieval.rq2 --config experiments/rq2/rq2_stub.yaml

The design, including the rule for calling a method helpful, is D-036.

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
from functools import partial

import numpy as np
import yaml

from contracts import EstimatedUtility, MetricsRecord, load_component, save_records
from retrieval.exposure import pbm_gamma
from retrieval.learners import pbm_estimate
from retrieval.loop import prior_scores, ranking_scores

NDCG = "ndcg@k"
SECONDARY = (NDCG, "kendall_tau", "share_examined", "gini_retrieval")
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


def run_cell(cfg: dict, roles: dict, exposure: str, prior_name: str, seed: int):
    """All rules and methods for one (exposure, prior, seed).

    Returns (records, control gap or None).
    """
    metrics = load_component(roles["metrics"])
    memset = load_component(roles["memories"])(seed=seed, **cfg.get("memories", {}))
    oracle = load_component(roles["oracle"])(memset, seed=seed)
    ids = memset.query_ids(), memset.memory_ids()
    if not (np.array_equal(ids[0], oracle.query_ids)
            and np.array_equal(ids[1], oracle.memory_ids)):
        raise ValueError("the oracle table and memory set must share one grid")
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
        estimate = EstimatedUtility(method, *ids, values, np.ones(values.shape, np.int64),
                                    source=source)
        record = metrics(estimate, oracle, k=k, seed=seed, log=log,
                         config=f"{exposure}|{prior_name}|{rule}|{comparison}")
        records.append(record)

    def feedback(learner, rule):
        return load_component(roles["feedback"])(
            memset, oracle, make_prior(), learner=learner, rule=rule, seed=seed, **loop)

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
            elif metric != NDCG:
                stats.update(verdict="")  # the verdict rule applies to NDCG only
            rows.append({"exposure": exposure, "prior": prior, "rule": rule,
                         "comparison": comparison, "method": method, "metric": metric,
                         "mean": float(np.mean(list(by_seed.values()))), **stats})
    return rows


STYLES = (("fixed", "no learning", "#6b6a66", "s"), ("pbm", "PBM", "#2a78d6", "o"),
          ("cascade", "Cascade", "#eb6834", "D"),
          ("pbm_true_gamma", "PBM, true γ (diagnostic)", "#1baf7a", "^"),
          ("far_lite", "FAR-lite", "#eda100", "v"))


def plot(path: str, rows: list[dict], cfg: dict, stub: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rule = cfg["rules"][0]
    priors, exposures = list(cfg["priors"]), list(cfg["exposure"])
    pick = {(r["exposure"], r["prior"], r["method"]): r for r in rows
            if r["rule"] == rule and r["comparison"] == "own_loop" and r["metric"] == NDCG}
    fig, axes = plt.subplots(1, len(priors), squeeze=False, sharey=True, layout="constrained",
                             figsize=(4.6 * len(priors), 1.35 * len(exposures) + 1.6))
    shown = set()
    for ax, prior in zip(axes[0], priors):
        ax.axvline(0, color="#262624", linewidth=0.9)
        for row, exposure in enumerate(exposures):
            for slot, (method, label, colour, marker) in enumerate(STYLES):
                r = pick.get((exposure, prior, method))
                if r is None:
                    continue
                y = row + (slot - 1.5) * 0.17
                ax.errorbar(r["diff"], y, xerr=[[r["diff"] - r["low"]], [r["high"] - r["diff"]]],
                            fmt=marker, color=colour, markersize=5, capsize=2, linewidth=1.4,
                            label=None if method in shown else label)
                shown.add(method)
        ax.set_title(f"starting retriever: {prior}", fontsize=10)
        ax.set_xlabel("NDCG@5 minus naive (95% interval)", fontsize=9)
        ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(left=False, labelsize=8)
    axes[0][0].set_yticks(range(len(exposures)),
                          [e.replace("_", " ") + " exposure" for e in exposures])
    axes[0][0].invert_yaxis()
    fig.legend(loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    note = " [STUB DATA: pipeline rehearsal, not a result]" if stub else ""
    fig.suptitle(f"RQ2, own loop, {rule} rule: right of the line beats naive" + note, fontsize=10)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(config_path: str, out_dir: str | None = None, progress: bool = False):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["components"]) as f:
        roles = yaml.safe_load(f)
    records, controls = [], []
    for exposure in cfg["exposure"]:
        for prior in cfg["priors"]:
            for seed in cfg["seeds"]:
                new, control = run_cell(cfg, roles, exposure, prior, seed)
                records += new
                if control is not None:
                    controls.append(control)
            if progress:
                print(f"done: {exposure} exposure, {prior} prior", flush=True)
    stub = any(r.source == "stub" for r in records)
    rows = summarise(records, cfg["rules"])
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


def report(rows: list[dict], controls: list[float], cfg_rules: list[str]) -> str:
    lines = []
    for comparison, rule in [("own_loop", r) for r in cfg_rules] + [("same_log", cfg_rules[0])]:
        title = f"{comparison}, {rule} rule" if comparison == "own_loop" else comparison
        lines.append(f"\n== {title}: NDCG@5 (difference from naive, 95% interval, seeds won)")
        for r in rows:
            if (r["comparison"], r["rule"], r["metric"]) == (comparison, rule, NDCG):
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
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    rows, controls, paths = run(args.config, args.out_dir, progress=True)
    print(report(rows, controls, cfg["rules"]))
    if not cfg.get("far_lite"):
        print("FAR-lite: not available (far_lite is null)")
    print("\n".join(paths))


if __name__ == "__main__":
    main()
