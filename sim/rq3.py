"""Run the RQ3 sensitivity grid with a configured experiment backend."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

import yaml

from contracts import MetricsRecord, load_component
from sim.episodes import SimulationConfig, generate_episodes


@dataclass(frozen=True)
class SweepCase:
    scenario: str
    regimes: tuple[str, ...]
    regime_block_size: int
    k: int
    examination_decay: float
    seed: int
    rounds: int

    def record(self, method: str, values: dict, *, source: str) -> MetricsRecord:
        return MetricsRecord(method, self.rounds - 1, self.k, values, self.scenario,
                             self.seed, source)


def run_sweep(config: dict, simulator: SimulationConfig, backend, source: str):
    """Repeat paired cutoff/decay comparisons on the same episodes per scenario and seed."""
    if source not in {"real", "stub"}:
        raise ValueError("source must be 'real' or 'stub'")
    cutoffs = config["cutoffs"]
    decays = config["examination_decays"]
    seeds = config["seeds"]
    rounds = config["rounds"]
    scenarios = config["scenarios"]
    if not all((cutoffs, decays, seeds, scenarios)) or rounds < 1:
        raise ValueError("provide at least one cutoff, decay, seed, scenario and round")
    if any(k < 1 for k in cutoffs) or any(not isfinite(decay) or decay < 0 for decay in decays):
        raise ValueError("cutoffs must be positive and examination decays nonnegative")
    if any(len(set(axis)) != len(axis) for axis in (cutoffs, decays, seeds)):
        raise ValueError("cutoffs, decays, and seeds must each be unique")

    rows = []
    for (scenario, settings), seed in product(scenarios.items(), seeds):
        regimes = tuple(settings["regimes"])
        block_size = settings["regime_block_size"]
        sim = replace(simulator, seed=seed, regimes=regimes, regime_block_size=block_size)
        episodes = list(generate_episodes(sim))
        for k, decay in product(cutoffs, decays):
            case = SweepCase(scenario, regimes, block_size, k, decay, seed, rounds)
            records = list(backend(case, episodes))
            methods = {record.method for record in records}
            if methods != {"naive", "oracle"} or len(records) != 2:
                raise ValueError("backend must return one final record each for naive and oracle")
            for record in records:
                record.validate()
                if (record.source, record.seed, record.k, record.round) != (source, seed, k, rounds - 1):
                    raise ValueError("backend record provenance does not match the sweep case")
                error = record.values.get("prediction_error")
                if error is None or not isfinite(error) or error < 0:
                    raise ValueError("backend must supply a finite, nonnegative prediction_error")
                rows.append({
                    "scenario": scenario, "regime_block_size": block_size,
                    "examination_decay": decay, "k": k, "seed": seed,
                    "round": record.round, "method": record.method,
                    "source": source, **record.values,
                })
    return rows


def paired_gaps(rows: list[dict]) -> list[dict]:
    """Average the naive-minus-oracle prediction-error difference over paired seeds."""
    runs = {}
    for row in rows:
        key = (row["scenario"], row["k"], row["examination_decay"], row["seed"])
        runs.setdefault(key, {})[row["method"]] = row["prediction_error"]
    groups = {}
    for key, scores in runs.items():
        groups.setdefault(key[:3], []).append(scores["naive"] - scores["oracle"])
    return [
        {
            "scenario": scenario, "k": k, "examination_decay": decay,
            "mean_gap": mean(gaps), "sd_gap": stdev(gaps) if len(gaps) > 1 else "",
            "seeds": len(gaps), "source": rows[0]["source"],
        }
        for (scenario, k, decay), gaps in sorted(groups.items())
    ]


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot(path: Path, gaps: list[dict], scenario_names, stub: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    names = list(scenario_names)
    fig, axes = plt.subplots(1, len(names), squeeze=False, sharey=True,
                             figsize=(4 * len(names), 3.9), layout="constrained")
    for name, ax in zip(names, axes[0]):
        case_gaps = [row for row in gaps if row["scenario"] == name]
        for k in sorted({row["k"] for row in case_gaps}):
            points = sorted((row for row in case_gaps if row["k"] == k),
                            key=lambda row: row["examination_decay"])
            ax.errorbar([row["examination_decay"] for row in points],
                        [row["mean_gap"] for row in points],
                        yerr=[row["sd_gap"] or 0 for row in points],
                        marker="o", capsize=3, label=f"k = {k}")
        ax.axhline(0, color="#64748b", linewidth=0.8, linestyle=":")
        ax.set_title(name.replace("_", " ").capitalize())
        ax.set_xlabel("Examination decay (eta)")
        ax.set_xticks(sorted({row["examination_decay"] for row in case_gaps}))
        ax.grid(axis="y", alpha=0.2)
    axes[0][0].set_ylabel("Prediction error gap\n(naive minus oracle)")
    axes[0][-1].legend(title="Retrieval cutoff", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("RQ3 workflow check (STUB OUTPUT)" if stub else "RQ3 sensitivity to position bias")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source = config["source"]
    backend_spec = config.get("backend")
    if not backend_spec:
        parser.error("set backend to the integrated experiment adapter before running")
    if source == "real" and backend_spec.split(":", 1)[0].startswith(("stubs.", "sim.rq3_stub")):
        parser.error("a stub adapter cannot produce a real RQ3 run")
    simulator = SimulationConfig.from_json(config["simulation_config"])
    backend = load_component(backend_spec)
    if "backend_options" in config:
        backend = backend(**config["backend_options"])
    rows = run_sweep(config, simulator, backend, source)
    gaps = paired_gaps(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "stub_" if source == "stub" else ""
    _write_csv(args.output_dir / f"{prefix}rq3_runs.csv", rows)
    _write_csv(args.output_dir / f"{prefix}rq3_summary.csv", gaps)
    _plot(args.output_dir / f"{prefix}rq3_sensitivity.png", gaps, config["scenarios"], source == "stub")


if __name__ == "__main__":
    main()
