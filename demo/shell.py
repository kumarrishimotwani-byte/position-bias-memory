"""A rover view and three interchangeable Matplotlib panels for the poster."""
from __future__ import annotations

from base64 import b64encode
from collections.abc import Callable, Mapping
from html import escape
from io import BytesIO
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import yaml

from contracts import Episode, load_component

if TYPE_CHECKING:
    from sim.episodes import SimulationConfig


Panel = Callable[[dict[str, Any], Axes], None]
FrameData = Callable[[int], Mapping[str, Any]]
PANEL_ROLES = ("panel_prediction", "panel_ranking", "panel_metrics")
DEFAULT_COMPONENTS = Path(__file__).resolve().parents[1] / "experiments" / "components.yaml"
LAND_COLORS = {"plain": "#F2DCBA", "rock": "#6D4D46", "slope": "#CA8256", "sand": "#E7B064"}
INK = "#263242"
HAZARD = "#A92335"
ROUTE_COLOR = "#135B77"


def load_panels(config: str | Path = DEFAULT_COMPONENTS) -> dict[str, Panel]:
    """Load trusted Python renderers from the existing component-role YAML."""
    definitions = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    if not isinstance(definitions, dict):
        raise ValueError("Component configuration must map roles to module:callable strings")

    panels = {}
    for role in PANEL_ROLES:
        reference = definitions.get(role)
        if not isinstance(reference, str):
            raise ValueError(f"Missing or invalid {role} in {config}")
        module, separator, attribute = reference.partition(":")
        if not module or not separator or not attribute:
            raise ValueError(f"{role} must use module:callable syntax")
        renderer = load_component(reference)
        if not callable(renderer):
            raise TypeError(f"{reference} is not callable")
        panels[role] = renderer
    return panels


class _Poster:
    def __init__(
        self, episode: Episode, sim_config: SimulationConfig | None,
        panels: Mapping[str, Panel] | None, frame_data: FrameData | None,
    ):
        episode.validate()
        self.episode = episode
        self.xy = episode.states[:, :2]
        if self.xy.shape[1] != 2 or not np.isfinite(self.xy).all():
            raise ValueError("The poster needs two finite position coordinates per rover state")
        self.frame_data = frame_data
        self.panels = load_panels() if panels is None else dict(panels)
        for role in PANEL_ROLES:
            if not callable(self.panels.get(role)):
                raise TypeError(f"{role} must be a callable accepting frame_state and ax")
        self.terrain, self.hazards, self.goal = None, (), None
        self.regime = f"Regime {episode.regime_id}"
        if episode.source == "real":
            if sim_config is None:
                raise ValueError("A real episode needs the simulator configuration used to create it")
            from sim.episodes import episode_endpoints
            from sim.terrain import REGIME_NAMES, generate_terrain, hazard_cells

            terrain = generate_terrain(episode.terrain_seed, sim_config.width, sim_config.height)
            hazards = hazard_cells(terrain, episode.regime_id)
            start, self.goal = episode_endpoints(terrain, episode.episode_id, episode.terrain_seed)
            self._check_reconstruction(start, terrain, hazards)
            self.hazards = sorted(hazards)
            self.regime = REGIME_NAMES[episode.regime_id].replace("_", " ").title()
            indices = {name: index for index, name in enumerate(LAND_COLORS)}
            self.terrain = [[indices[cell] for cell in row] for row in terrain]

        self.figure = Figure(figsize=(12.4, 7.7), facecolor="#E9EDF1")
        FigureCanvasAgg(self.figure)
        grid = self.figure.add_gridspec(
            3, 2, width_ratios=[1.35, 1], left=0.06, right=0.96,
            bottom=0.10, top=0.90, wspace=0.26, hspace=0.82,
        )
        self.rover_axis = self.figure.add_subplot(grid[:, 0])
        self.panel_axes = [self.figure.add_subplot(grid[index, 1]) for index in range(3)]
        self.summary = self.figure.text(0.06, 0.985, "", va="top", color=INK, fontsize=12, weight="bold")
        self.source_label = self._source_label()

    def _check_reconstruction(self, start, terrain, hazards) -> None:
        points = [tuple(point) for point in self.xy.astype(int)]
        if not np.array_equal(self.xy, points) or any(
            not (0 <= x < len(terrain[0]) and 0 <= y < len(terrain)) or terrain[y][x] == "rock"
            for x, y in points
        ):
            raise ValueError("Episode positions do not match the reconstructed terrain")
        if start != points[0] or (points[-1] == self.goal) != self.episode.goal_reached:
            raise ValueError("Episode endpoints do not match the reconstructed terrain")
        if not np.array_equal(self.episode.hazard_hits, [point in hazards for point in points[1:]]):
            raise ValueError("Episode hazard flags do not match the reconstructed terrain")

    def _source_label(self) -> str:
        if self.episode.source == "stub":
            return "STUB EPISODE"
        if any(getattr(panel, "__module__", "").startswith("stubs.") for panel in self.panels.values()):
            return "STUB PANELS"
        return "SIMULATOR EPISODE"

    def draw(self, step: int) -> None:
        episode = self.episode
        hazard_count = int(np.count_nonzero(episode.hazard_hits[:step]))
        terminal = step == episode.length
        status = "Driving"
        if terminal:
            status = "Goal reached" if episode.goal_reached else "Goal missed"
        self.summary.set_text(
            f"{self.regime}   •   Step {step}/{episode.length}   •   "
            f"{hazard_count} hazard hits   •   {status}"
        )
        # Copy the outer mapping so a renderer cannot overwrite context for another slot.
        frame = {} if self.frame_data is None else dict(self.frame_data(step))
        frame.setdefault("round", step)
        frame.update(
            episode=episode, step=step, regime_id=episode.regime_id, regime=self.regime,
            state=episode.states[step], next_state=None if terminal else episode.states[step + 1],
            action=None if terminal else episode.actions[step], trajectory_xy=self.xy[:step + 1],
            goal_xy=self.goal, hazard_hits=hazard_count, goal_reached=terminal and episode.goal_reached,
        )
        self._draw_rover(step)
        for role, axis in zip(PANEL_ROLES, self.panel_axes):
            axis.clear()
            self.panels[role](dict(frame), axis)
            axis.set_facecolor("#FFFFFF")
            axis.tick_params(labelsize=8, colors=INK)
            axis.title.set_fontsize(10)
            axis.title.set_color(INK)
            axis.xaxis.label.set_size(8)
            axis.yaxis.label.set_size(8)
            for spine in axis.spines.values():
                spine.set_color("#A7B2BC")

    def _draw_rover(self, step: int) -> None:
        ax = self.rover_axis
        ax.clear()
        ax.set_title("Rover route", loc="left", fontsize=13, weight="bold", color=INK, pad=10)
        ax.set_aspect("equal", adjustable="box")
        legend = []
        if self.terrain is None:
            ax.set_facecolor("#FFFFFF")
            ax.grid(color="#DDE5ED", zorder=0)
            for axis, coordinates in zip((ax.set_xlim, ax.set_ylim), self.xy.T):
                axis(float(coordinates.min()) - 1, float(coordinates.max()) + 1)
            ax.set_xlabel("Toy rover coordinates (stub)", color=INK)
        else:
            ax.imshow(self.terrain, cmap=ListedColormap(list(LAND_COLORS.values())),
                      vmin=-0.5, vmax=len(LAND_COLORS) - 0.5, interpolation="nearest")
            ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
            legend.extend(Patch(color=color, label=name.title()) for name, color in LAND_COLORS.items())
            if self.hazards:
                x, y = np.asarray(self.hazards).T
                ax.scatter(x, y, marker="x", c=HAZARD, linewidths=1.2, s=24, zorder=2)
            legend.append(Line2D([], [], color=HAZARD, marker="x", linestyle="", label="Hazard"))
            ax.scatter(*self.goal, marker="*", s=160, color="#FFDD67",
                       edgecolor=INK, linewidth=0.9, zorder=4, label="Goal")

        ax.plot(*self.xy[:step + 1].T, color=ROUTE_COLOR, linewidth=2.5, zorder=3, label="Path")
        ax.scatter(*self.xy[0], marker="s", s=38, color="#FFFFFF", edgecolor=ROUTE_COLOR,
                   linewidth=1.1, zorder=4, label="Start")
        ax.scatter(*self.xy[step], s=58, color=ROUTE_COLOR, edgecolor="#FFFFFF",
                   linewidth=1.1, zorder=5, label="Rover")
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=legend + handles, loc="upper center", bbox_to_anchor=(0.5, -0.04),
                  ncol=3, fontsize=8, frameon=False, borderaxespad=0)


def _frame_steps(length: int, maximum: int) -> list[int]:
    if maximum < 2:
        raise ValueError("max_frames must be at least 2")
    return np.linspace(0, length, min(maximum, length + 1), dtype=int).tolist()


def make_animation(
    episode: Episode, *, sim_config: SimulationConfig | None = None, panels: Mapping[str, Panel] | None = None,
    frame_data: FrameData | None = None, max_frames: int = 70, interval: int = 270,
) -> FuncAnimation:
    """Build a Matplotlib animation for users who already have a notebook display."""
    poster = _Poster(episode, sim_config, panels, frame_data)
    return FuncAnimation(poster.figure, poster.draw, frames=_frame_steps(episode.length, max_frames),
                         interval=interval, repeat=False)


def render_demo(
    episode: Episode, *, sim_config: SimulationConfig | None = None, panels: Mapping[str, Panel] | None = None,
    frame_data: FrameData | None = None, max_frames: int = 70, interval: int = 270, replay_note: str = "",
) -> str:
    """Return a standalone HTML demo. In Colab, display with IPython.display.HTML."""
    if interval < 1:
        raise ValueError("interval must be a positive number of milliseconds")
    poster = _Poster(episode, sim_config, panels, frame_data)
    timeline = _frame_steps(episode.length, max_frames)
    frames = []
    for step in timeline:
        poster.draw(step)
        with BytesIO() as buffer:
            poster.figure.savefig(buffer, format="png", dpi=84)
            frames.append("data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii"))
    poster.figure.clear()
    template = Path(__file__).with_name("player.html").read_text(encoding="utf-8")
    return template.format(
        frames=json.dumps(frames), first_frame=frames[0], last_frame=len(frames) - 1,
        timeline=json.dumps(timeline), steps=episode.length, interval=int(interval),
        episode_id=escape(str(episode.episode_id)), source=escape(poster.source_label),
        replay_note=escape(replay_note),
    )


def write_demo(episode: Episode, output: str | Path, **options) -> Path:
    """Write a self-contained HTML player, usable off the network."""
    html = render_demo(episode, **options)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
