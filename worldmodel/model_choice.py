"""D-056: should the world model get a hazard-flag target? Decided on the
far_train (validation) queries only; the evaluation queries are never read.

Rule, fixed before the first run: adopt only if the "same regime minus other
regime" gap in the share of useful memories (older phases only) is above zero in
ALL data seeds AND its mean is above the current model's mean.
"""
from __future__ import annotations

import copy

import numpy as np
import yaml

from worldmodel.memory import build, cli_config, phases_of
from worldmodel.oracle import output_path, utility_matrix

SEEDS = (7, 8, 9)
HAZARD_WEIGHT = 1.0
CHOSEN_CONFIG = "experiments/rq1/worldmodel_chosen.yaml"


def regime_gap(bundle) -> tuple[float, float]:
    """Share of useful memories among older phases: (same regime, other regime)."""
    useful = utility_matrix(bundle, bundle.far_queries) > bundle.cfg["oracle"]["useful_threshold"]
    phase_of, regimes = phases_of(bundle.episodes)
    qp = np.array([phase_of[q.episode_id] for q in bundle.far_queries])
    mp = np.array([phase_of[m.episode_id] for m in bundle.memset.memories])
    same, other = [], []
    for i in range(len(regimes)):
        for j in range(i):
            rows, cols = qp == i, mp == j
            if rows.any() and cols.any():
                (same if regimes[i] == regimes[j] else other).append(useful[rows][:, cols].mean())
    return float(np.mean(same)), float(np.mean(other))


def decide(current: list[float], candidate: list[float]) -> bool:
    return all(g > 0 for g in candidate) and float(np.mean(candidate)) > float(np.mean(current))


def main() -> None:
    cfg = cli_config()
    variants = {"current": cfg, "hazard": copy.deepcopy(cfg)}
    variants["hazard"]["predictor"]["hazard_weight"] = HAZARD_WEIGHT
    gaps = {}
    lines = ["# World model choice (D-056), validation queries only", "",
             "| model | data seed | useful: same regime | useful: other regime | gap |",
             "|---|---|---|---|---|"]
    for name, variant in variants.items():
        gaps[name] = []
        for seed in SEEDS:
            same, other = regime_gap(build(variant, seed=seed))
            gaps[name].append(same - other)
            lines.append(f"| {name} | {seed} | {same:.3f} | {other:.3f} | {same - other:+.3f} |")
            print(lines[-1], flush=True)
    adopt = decide(gaps["current"], gaps["hazard"])
    lines += ["", f"mean gap: current {np.mean(gaps['current']):+.3f}, "
                  f"hazard {np.mean(gaps['hazard']):+.3f}",
              f"**Decision: {'ADOPT the hazard target' if adopt else 'KEEP the current model'}**"]
    with open(output_path(cfg, "real", "model_choice.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    chosen = variants["hazard" if adopt else "current"]
    with open(CHOSEN_CONFIG, "w") as f:
        f.write("# Written by worldmodel.model_choice (D-056). Do not edit by hand.\n")
        yaml.safe_dump(chosen, f, sort_keys=False)
    print("\n".join(lines[-2:]))
    print(f"wrote {CHOSEN_CONFIG}")


if __name__ == "__main__":
    main()
