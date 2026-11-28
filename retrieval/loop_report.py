"""Member 3, steps 4-5: run the feedback loop from a config and check it.

    python -m retrieval.loop_report --config experiments/rq2/loop.yaml

For each exposure model it reports how often each rank was examined (under PBM
this should match gamma), clicks, swaps and how many memories were ever
examined. Writes <name>_check.json and a picture of the demo panel at the last
round, prefixed `stub_` when stub data is used.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import yaml

from contracts import FeedbackLog, load_component
from retrieval.exposure import pbm_gamma
from retrieval.loop import run_loop


def build_logs(cfg: dict) -> tuple[dict[str, FeedbackLog], int]:
    """One log per exposure model, and the number of memories."""
    with open(cfg["components"]) as f:
        roles = yaml.safe_load(f)
    seed = cfg["seed"]
    memset = load_component(roles["memories"])(seed=seed, **cfg.get("memories", {}))
    oracle = load_component(roles["oracle"])(memset, seed=seed)
    learner = load_component(cfg["learner"]) if cfg.get("learner") else None
    logs = {}
    for model in cfg["exposure_models"]:
        retriever = load_component(cfg["retriever"])()
        logs[model] = run_loop(memset, oracle, retriever, exposure_model=model,
                               learner=learner, seed=seed, **cfg["loop"])
    return logs, len(memset.memories)


def describe(log: FeedbackLog, n_memories: int) -> dict:
    ranks = np.arange(1, log.rank.max() + 1)
    sessions = len(set(zip(log.round.tolist(), log.query_id.tolist())))
    return {
        "impressions": len(log),
        "sessions": sessions,
        "clicks": int(log.click.sum()),
        "share_of_sessions_swapped": float(log.swapped.sum() / 2 / sessions),
        "examined_rate_by_rank": [float(log.examined[log.rank == i].mean()) for i in ranks],
        "click_rate_by_rank": [float(log.click[log.rank == i].mean()) for i in ranks],
        "share_of_memories_ever_shown": len(np.unique(log.memory_id)) / n_memories,
        "share_of_memories_ever_examined":
            len(np.unique(log.memory_id[log.examined])) / n_memories,
    }


def run(config_path: str, out_dir: str | None = None) -> tuple[dict, list[str]]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    logs, n_memories = build_logs(cfg)
    stub = any(log.source == "stub" for log in logs.values())
    summary = {
        "source": "stub" if stub else "real",
        "config": os.path.basename(config_path),
        "seed": cfg["seed"],
        "learner": cfg.get("learner"),
        "pbm_gamma": pbm_gamma(cfg["loop"]["k"], cfg["loop"]["eta"]).tolist(),
        "models": {m: describe(log, n_memories) for m, log in logs.items()},
    }
    out_dir = out_dir or cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, ("stub_" if stub else "") + cfg["name"])
    paths = [prefix + "_check.json", prefix + "_panel.png"]
    with open(paths[0], "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    _panel_picture(paths[1], logs)
    return summary, paths


def _panel_picture(path: str, logs: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    from retrieval.panel import render

    fig, axes = plt.subplots(len(logs), 1, squeeze=False, layout="constrained",
                             figsize=(8, 2.4 * len(logs)))
    for ax, (model, log) in zip(axes[:, 0], logs.items()):
        render({"feedback_log": log, "round": int(log.round.max())}, ax)
        ax.set_title(f"{model.upper()}: " + ax.get_title())
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Feedback loop check.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    summary, paths = run(args.config, args.out_dir)
    print(json.dumps(summary, indent=2))
    print("\n".join(paths))


if __name__ == "__main__":
    main()
