"""Measure observable regime signal in one simulator Episode archive."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from contracts import Episode, load_episodes


def audit_regime_signal(episodes: list[Episode]) -> dict[str, int]:
    """Count identical model inputs with differing next-step hazards across regimes."""
    if not episodes:
        raise ValueError("audit requires at least one simulator episode")

    outcomes = defaultdict(Counter)
    for episode in episodes:
        episode.validate()
        if episode.source != "real":
            raise ValueError("audit requires simulator episodes")
        for state, action, hit in zip(episode.states[:-1], episode.actions, episode.hazard_hits,
                                      strict=True):
            key = (episode.terrain_seed, tuple(state), tuple(action))
            outcomes[key][(episode.regime_id, bool(hit))] += 1

    covered = ambiguous = ambiguous_observations = 0
    for counts in outcomes.values():
        safe_regimes = {regime for regime, hit in counts if not hit}
        hazardous_regimes = {regime for regime, hit in counts if hit}
        covered += len(safe_regimes | hazardous_regimes) > 1
        if any(safe != hazardous for safe in safe_regimes for hazardous in hazardous_regimes):
            ambiguous += 1
            ambiguous_observations += counts.total()

    return {
        "transitions": sum(episode.length for episode in episodes),
        "distinct_inputs": len(outcomes),
        "inputs_seen_in_multiple_regimes": covered,
        "inputs_with_cross_regime_hazard_changes": ambiguous,
        "transitions_on_those_inputs": ambiguous_observations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True, help="Simulator Episode NPZ file")
    args = parser.parse_args()
    print(json.dumps(audit_regime_signal(load_episodes(args.episodes)), indent=2))


if __name__ == "__main__":
    main()
