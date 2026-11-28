"""Step 8 (and my review of Member 1's step 3): check an episode file."""
from __future__ import annotations

import numpy as np

from worldmodel.memory import build, cli_config, read_episodes


def check_episodes(episodes, window: int) -> tuple[list[str], list[str]]:
    """Returns (problems that block integration, facts worth knowing)."""
    problems, notes = [], []
    if not episodes:
        return ["no episodes"], notes
    for e in episodes:
        try:
            e.validate()
        except ValueError as err:
            problems.append(f"episode {e.episode_id}: {err}")
        if not (np.isfinite(e.states).all() and np.isfinite(e.actions).all()):
            problems.append(f"episode {e.episode_id}: NaN or infinite values")
        if e.regime_id < 0:
            problems.append(f"episode {e.episode_id}: missing regime id")
    if len({e.episode_id for e in episodes}) != len(episodes):
        problems.append("episode ids are not unique")
    if len({(e.states.shape[1], e.actions.shape[1]) for e in episodes}) != 1:
        problems.append("state or action size differs between episodes")
    if len({e.regime_id for e in episodes}) < 2:
        problems.append("fewer than 2 regimes")
    lengths = np.array([e.length for e in episodes])
    notes.append(f"{len(episodes)} episodes, {lengths.sum()} steps, length min/median/max "
                 f"{lengths.min()}/{int(np.median(lengths))}/{lengths.max()}")
    notes.append(f"{(lengths < window).sum()} episodes are shorter than the window of {window} "
                 "and give no memory")
    notes.append(f"regimes {sorted({e.regime_id for e in episodes})}, "
                 f"sources {sorted({e.source for e in episodes})}")
    return problems, notes


def main() -> None:
    cfg = cli_config()
    episodes = read_episodes(cfg)
    problems, notes = check_episodes(episodes, cfg["memory"]["window"])
    print("\n".join(notes))
    if problems:
        raise SystemExit("FAILED:\n  " + "\n  ".join(problems[:20]))
    b = build(cfg, episodes)
    print(f"OK: memories={len(b.memset.memories)} queries={len(b.memset.queries)}")


if __name__ == "__main__":
    main()
