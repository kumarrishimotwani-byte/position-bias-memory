"""Generate a rover dataset from the command line."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

from contracts.episode import save_episodes
from sim.episodes import DEFAULT_CONFIG, SimulationConfig, generate_episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="generate an Episode-contract .npz")
    generate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    generate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    episodes = generate_episodes(SimulationConfig.from_json(args.config))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".npz", delete=False) as stream:
        temporary_output = Path(stream.name)
    try:
        save_episodes(episodes, str(temporary_output))
        temporary_output.replace(args.output)
    finally:
        temporary_output.unlink(missing_ok=True)
    print(f"Wrote {len(episodes)} rover episodes to {args.output}")


if __name__ == "__main__":
    main()
