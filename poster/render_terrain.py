"""Draw one simulator terrain and its three regime hazard masks."""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from contracts.episode import Episode, load_episodes
from sim.episodes import SimulationConfig, episode_endpoints
from sim.terrain import REGIME_NAMES, generate_terrain, hazard_cells


TILE_COLORS = {
    "plain": "#F2E6D6",
    "rock": "#39414B",
    "slope": "#8EAAA6",
    "sand": "#E2AE65",
}
REGIME_LABELS = {
    "clear": "Clear",
    "dust_storm": "Dust storm",
    "winter": "Winter",
}
INK = "#192A34"
HAZARD = "#B71F42"
ROUTE = "#155AB6"


def render(config: SimulationConfig, episodes: list[Episode], output: Path) -> None:
    if any(episode.source != "real" for episode in episodes):
        raise ValueError("A simulator poster figure needs simulator-generated episodes.")
    example = next((episode for episode in episodes if episode.goal_reached), None)
    if example is None:
        raise ValueError("The episode archive needs a goal-reaching drive for the route panel.")

    if config.seed != example.terrain_seed:
        raise ValueError("The episode terrain seed does not match the supplied simulator configuration.")
    terrain = generate_terrain(example.terrain_seed, config.width, config.height)
    start, goal = episode_endpoints(terrain, example.episode_id, example.terrain_seed)
    if tuple(example.states[0, :2]) != start or tuple(example.states[-1, :2]) != goal:
        raise ValueError("The drive endpoints do not match the supplied simulator configuration.")
    tile_ids = {tile: index for index, tile in enumerate(TILE_COLORS)}
    grid = np.array([[tile_ids[tile] for tile in row] for row in terrain])
    palette = ListedColormap(list(TILE_COLORS.values()))
    bounds = BoundaryNorm(np.arange(len(TILE_COLORS) + 1) - 0.5, palette.N)

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.3), facecolor="white")
    fig.subplots_adjust(left=0.034, right=0.966, top=0.66, bottom=0.16, wspace=0.16)
    fig.text(0.034, 0.92, "One terrain, three hazard regimes", color=INK, fontsize=22,
             fontweight="bold")
    route_regime = REGIME_LABELS[REGIME_NAMES[example.regime_id]].lower()
    subtitle = f"Simulated rover world   |   Terrain seed {example.terrain_seed}   |   Route regime: {route_regime}"
    fig.text(0.034, 0.82, subtitle,
             color="#435661", fontsize=12)

    for ax in axes:
        ax.pcolormesh(np.arange(config.width + 1) - .5, np.arange(config.height + 1) - .5,
                      grid, cmap=palette, norm=bounds, edgecolors="#FFFFFFB0", linewidth=0.35)
        ax.set_xlim(-0.5, config.width - 0.5)
        ax.set_ylim(config.height - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_axis_off()

    route_ax = axes[0]
    route_ax.set_title("Rover route", loc="left", color=INK, fontsize=15,
                       fontweight="bold", pad=7)
    route_ax.plot(example.states[:, 0], example.states[:, 1], color="white", linewidth=3.7)
    route_ax.plot(example.states[:, 0], example.states[:, 1], color=ROUTE, linewidth=2.0)
    route_ax.scatter(*start, s=38, color="white", edgecolor=ROUTE, linewidth=1.4, zorder=3)
    route_ax.scatter(*goal, s=105, marker="*", color=ROUTE, edgecolor="white",
                     linewidth=0.8, zorder=3)

    for regime, (ax, name) in enumerate(zip(axes[1:], REGIME_NAMES, strict=True)):
        ax.set_title(REGIME_LABELS[name], loc="left", color=INK, fontsize=15,
                     fontweight="bold", pad=7)
        cells = sorted(hazard_cells(terrain, regime))
        if cells:
            x, y = zip(*cells)
            ax.scatter(x, y, s=16, color=HAZARD, edgecolor="white", linewidth=0.55)

    legend = [Patch(facecolor=color, label=tile.capitalize()) for tile, color in TILE_COLORS.items()]
    legend += [
        Line2D([], [], marker="o", linestyle="none", color=HAZARD, label="Active hazard"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
               markeredgecolor=ROUTE, label="Start"),
        Line2D([], [], marker="*", linestyle="none", color=ROUTE, label="Goal", markersize=10),
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.035),
               frameon=False, ncol=len(legend), fontsize=11, labelcolor=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--episodes", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(SimulationConfig.from_json(args.config), load_episodes(str(args.episodes)), args.output)


if __name__ == "__main__":
    main()
