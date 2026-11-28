"""Export an episode replay for the poster."""
from __future__ import annotations

import argparse
from pathlib import Path

from contracts import load_episodes, load_records
from demo.shell import DEFAULT_COMPONENTS, load_panels, write_demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, help="Episode contract .npz file. Default: toy stub episode.")
    parser.add_argument("--episode-id", type=int, help="Episode ID to replay. Default: first episode.")
    parser.add_argument("--sim-config", type=Path, help="Simulator config used to create real episodes.")
    parser.add_argument("--components", type=Path, help="Component roles YAML for standard replay.")
    parser.add_argument("--metrics-csv", type=Path,
                        help="MetricsRecord CSV for one experiment condition, passed to configured panels.")
    parser.add_argument("--team-replay", action="store_true",
                        help="Use all three team panels on one provisional, aligned feedback run.")
    parser.add_argument("--worldmodel-config", type=Path,
                        help="World-model configuration for the team replay.")
    parser.add_argument("--output", type=Path, required=True, help="Output HTML file.")
    args = parser.parse_args()

    if args.team_replay and (args.episodes is None or args.sim_config is None):
        parser.error("--team-replay requires --episodes and --sim-config")
    if args.team_replay and (args.components is not None or args.metrics_csv is not None):
        parser.error("--team-replay generates its own aligned data for the three team panels")
    if args.worldmodel_config is not None and not args.team_replay:
        parser.error("--worldmodel-config requires --team-replay")

    if args.episodes is None:
        from stubs.toy_episodes import make_toy_episodes

        episodes = make_toy_episodes(n_episodes=1, length=18, seed=469)
    else:
        episodes = load_episodes(args.episodes)
    frame_data = None
    replay_note = ""
    if args.team_replay:
        from demo.team_replay import PREVIEW_NOTE, build_team_replay

        try:
            episode, panels, frame_data = build_team_replay(episodes, args.episode_id, args.worldmodel_config)
        except (ModuleNotFoundError, ValueError) as error:
            parser.error(f"Team replay unavailable: {error}")
        replay_note = PREVIEW_NOTE
    else:
        episode = next((item for item in episodes if args.episode_id in (None, item.episode_id)), None)
        panels = load_panels(args.components or DEFAULT_COMPONENTS)
    if episode is None:
        parser.error(f"No episode matches episode ID {args.episode_id}")

    sim_config = None
    if episode.source == "real":
        if args.sim_config is None:
            parser.error("Real episodes require --sim-config")
        from sim.episodes import SimulationConfig

        sim_config = SimulationConfig.from_json(args.sim_config)
    if args.metrics_csv is not None:
        records = load_records(str(args.metrics_csv))
        if not records:
            parser.error("--metrics-csv must contain at least one metrics record")
        if len({record.config for record in records}) != 1:
            parser.error("--metrics-csv must describe a single experiment condition")

        def frame_data(_step):
            return {"metrics": records}

    output = write_demo(episode, args.output, sim_config=sim_config,
                        panels=panels, frame_data=frame_data, replay_note=replay_note)
    print(output)


if __name__ == "__main__":
    main()
