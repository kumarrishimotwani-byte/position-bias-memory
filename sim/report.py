"""Describe rover trajectories and how often different positions are visited."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from contracts.episode import Episode
from sim.terrain import REGIME_NAMES


def write_report(episodes: list[Episode], output_dir: Path) -> dict:
    """Write per-regime counts, individual lengths, and two visitation views."""
    if not episodes:
        raise ValueError("the dataset must contain at least one episode")
    visits: Counter[tuple[float, float]] = Counter()
    regimes: Counter[int] = Counter()
    sources: set[str] = set()
    lengths, length_rows, growth_rows = [], [], []
    visit_count = 0
    for episode in episodes:
        episode.validate()
        if episode.states.shape[1] < 2:
            raise ValueError("the report needs x and y as the first two state columns")
        regime_id = episode.regime_id
        regimes[regime_id] += 1
        sources.add(episode.source)
        lengths.append(episode.length)
        length_rows.append((
            episode.episode_id, regime_id, episode.length,
            episode.goal_reached, int(np.count_nonzero(episode.hazard_hits)), episode.source,
        ))
        visits.update((float(x), float(y)) for x, y in episode.states[:, :2])
        visit_count += len(episode.states)
        growth_rows.append((episode.episode_id, visit_count, len(visits)))

    regime_rows = [
        (regime_id, REGIME_NAMES[regime_id] if 0 <= regime_id < len(REGIME_NAMES) else "unknown", count)
        for regime_id, count in sorted(regimes.items())
    ]
    ranked = sorted(visits.items(), key=lambda item: (-item[1], item[0]))
    rank_rows = [(rank, x, y, count) for rank, ((x, y), count) in enumerate(ranked, 1)]
    summary = {
        "dataset_source": "rover simulator" if sources == {"real"} else "contains stub data",
        "episodes": len(episodes),
        "episodes_per_regime": [
            {"regime_id": regime_id, "regime": name, "episodes": count}
            for regime_id, name, count in regime_rows
        ],
        "episode_steps": {"min": min(lengths), "mean": mean(lengths),
                          "median": median(lengths), "max": max(lengths)},
        "moves": sum(lengths),
        "goal_reached": sum(row[3] for row in length_rows),
        "hazard_hits": sum(row[4] for row in length_rows),
        "state_observations_including_initial_positions": visit_count,
        "unique_positions": len(visits),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "episodes_per_regime.csv": (("regime_id", "regime", "episode_count"), regime_rows),
        "episode_lengths.csv": (
            ("episode_id", "regime_id", "steps", "goal_reached", "hazard_hits", "source"),
            length_rows,
        ),
        "state_visit_ranks.csv": (("rank", "x", "y", "visits"), rank_rows),
        "unique_position_growth.csv": (("episode_id", "total_observations", "unique_positions"), growth_rows),
    }
    for name, (headers, rows) in tables.items():
        with (output_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    _plot(rank_rows, growth_rows, summary["dataset_source"], output_dir / "state_visit_frequency.png")
    return summary


def _plot(rank_rows: list[tuple], growth_rows: list[tuple], source: str, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(figure)
    rank_ax, growth_ax = figure.subplots(1, 2)
    ranks, _, _, frequencies = zip(*rank_rows)
    _, observations, unique_positions = zip(*growth_rows)
    figure.suptitle(f"Rover state visitation | {source}")
    rank_ax.loglog(ranks, frequencies, color="#14556e", linewidth=1.8, marker=".", markersize=3)
    rank_ax.set(xlabel="Position rank by visit count", ylabel="Visits",
                title="Frequency by rank")
    growth_ax.plot(observations, unique_positions, color="#9b4b32", linewidth=2.2,
                   marker=".", markersize=3)
    growth_ax.set(xlabel="Cumulative observations", ylabel="Distinct grid positions",
                  title="Unique-position growth")
    for axis in (rank_ax, growth_ax):
        axis.grid(alpha=0.25)
    figure.savefig(path, dpi=170)
