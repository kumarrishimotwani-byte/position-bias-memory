"""Build the 3D presentation demo as one offline HTML file.

    python poster/demo3d/export.py

Everything shown comes from the project code: the simulator's map and drives,
Member 2's memories, predictor and oracle, and Member 3's feedback loop, run
three times on each drive (naive, PBM and Cascade learners, same random
streams). The page
only draws these numbers. Heights, weather and the rover model are decoration.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from contracts import MemorySet, Query, load_episodes
from evaluation.cascade import cascade_learner
from evaluation.metrics import gini, ndcg_at_k
from retrieval.learners import naive_learner, pbm_learner
from retrieval.loop import run_loop
from retrieval.retrievers import CosineRetriever
from sim.episodes import SimulationConfig, episode_endpoints
from sim.terrain import REGIME_NAMES, generate_terrain, hazard_cells
from worldmodel.error import decoded_prediction
from worldmodel.memory import build, load_config, make_queries
from worldmodel.oracle import make_oracle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import load_results

HERE = Path(__file__).resolve().parent
LEARNERS = {"naive": naive_learner, "pbm": pbm_learner, "cascade": cascade_learner}
# RQ2's main setting (experiments/rq2/learners_mixed.yaml).
LOOP = {"rule": "mixed", "mix": 0.5, "weight": 1.0, "n0": 2.0, "eta": 1.0, "swap_prob": 0.1,
        "explore_prob": 0.1, "alpha_scale": "query", "min_best": 0.02}


def choose_drives(held_out) -> list:
    """The longest held-out drive of each regime: a rule that ignores results."""
    chosen = []
    for regime in range(len(REGIME_NAMES)):
        drives = [e for e in held_out if e.regime_id == regime and e.length]
        if drives:
            chosen.append(max(drives, key=lambda e: (e.length, -e.episode_id)))
    return chosen


def xy(state) -> list[float]:
    return [round(float(state[0]), 3), round(float(state[1]), 3)]


def export_drive(bundle, drive, k: int, sim: SimulationConfig) -> dict:
    memories = bundle.memset.memories
    queries = sorted(make_queries([drive], bundle.embedder, drive.length, bundle.seed),
                     key=lambda q: q.t)
    if [q.t for q in queries] != list(range(drive.length)):
        raise ValueError("expected exactly one query per step of the drive")
    subset = MemorySet(memories, queries, bundle.memset.embed_dim, bundle.memset.source)
    subset.bundle = bundle
    oracle = make_oracle(subset, seed=bundle.seed)
    query_ids, memory_ids = subset.query_ids(), subset.memory_ids()

    def predict(query: Query, ids) -> list[float]:
        return xy(decoded_prediction(bundle, query, ids))

    out = {}
    for name, learner in LEARNERS.items():
        log = run_loop(subset, oracle, CosineRetriever(), n_rounds=drive.length, k=k,
                       learner=learner, seed=bundle.seed, **LOOP)
        rounds = []
        counts = {int(m): 0 for m in memory_ids}
        clicks = 0
        for r, query in enumerate(queries):
            current = log.round == r
            for m in log.memory_id[current]:
                counts[int(m)] += 1
            clicks += int(log.click[current].sum())
            scores = []
            for qid in query_ids:
                rows = np.flatnonzero(current & (log.query_id == qid))
                ids = log.memory_id[rows[np.argsort(log.rank[rows])]]
                score = ndcg_at_k(ids, oracle.row(qid), oracle.memory_ids, k)
                if np.isfinite(score):
                    scores.append(score)
            rows = np.flatnonzero(current & (log.query_id == query.query_id))
            rows = rows[np.argsort(log.rank[rows])]
            shown = [int(m) for m in log.memory_id[rows]]
            # gamma the learner had when it ranked this round (all ones before round 1)
            gamma = (pbm_learner(log, query_ids, memory_ids, upto_round=r - 1).gamma
                     if name == "pbm" and r else None)
            rounds.append({
                "shown": [{"id": int(log.memory_id[i]), "examined": bool(log.examined[i]),
                           "click": bool(log.click[i]), "swapped": bool(log.swapped[i]),
                           "useful": round(float(oracle.value(int(query.query_id),
                                                              int(log.memory_id[i]))), 4)}
                          for i in rows],
                "ndcg": round(float(np.mean(scores)), 4) if scores else None,
                "gini": round(float(gini(list(counts.values()))), 4),
                "clicks": clicks,
                "pred": predict(query, shown),
                "gamma": None if gamma is None else [round(float(g), 3) for g in gamma[:k]],
            })
        out[name] = rounds

    terrain = generate_terrain(drive.terrain_seed, sim.width, sim.height)
    _, goal = episode_endpoints(terrain, drive.episode_id, drive.terrain_seed)
    used = sorted({s["id"] for rounds in out.values() for r in rounds for s in r["shown"]})
    store = {m: bundle.memset.get_memory(m) for m in used}
    return {
        "id": int(drive.episode_id),
        "regime": REGIME_NAMES[drive.regime_id],
        "goal": [int(goal[0]), int(goal[1])],
        "reached": bool(drive.goal_reached),
        "path": [xy(s) for s in drive.states],
        "hit": [bool(h) for h in drive.hazard_hits],
        "hazards": [[int(x), int(y)] for x, y in sorted(hazard_cells(terrain, drive.regime_id))],
        "memories": {m: {"at": xy(v.window_states[0]), "to": xy(v.window_states[-1]),
                         "drive": int(v.episode_id), "regime": REGIME_NAMES[v.regime_id]}
                     for m, v in store.items()},
        "predNone": [predict(q, []) for q in queries],
        "runs": out,
        "source": oracle.source,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=ROOT / "data/member1/episodes.npz")
    parser.add_argument("--three", type=Path, default=ROOT / "data/demo/vendor/three.min.js")
    parser.add_argument("--output", type=Path, default=ROOT / "data/demo/demo3d.html")
    args = parser.parse_args()
    for path, how in ((args.episodes, "python -m sim.dataset generate --output data/member1/episodes.npz"),
                      (args.three, "see poster/demo3d/README.md")):
        if not path.exists():
            parser.error(f"missing {path}\nGet it with: {how}")

    sim = SimulationConfig.from_json(ROOT / "experiments/member1-simulator.json")
    episodes = load_episodes(str(args.episodes))
    cfg = load_config()
    print("training the world model (about a minute) ...", flush=True)
    bundle = build(cfg, episodes=episodes)
    k = cfg["eval"]["k"]
    drives = choose_drives(bundle.splits["query"])
    terrain = generate_terrain(drives[0].terrain_seed, sim.width, sim.height)
    if len({d.terrain_seed for d in drives}) != 1:
        raise ValueError("the drives must share one map")
    data = {"k": k, "seed": bundle.seed, "terrain": [list(row) for row in terrain], "drives": [],
            "results": load_results()}
    for drive in drives:
        item = export_drive(bundle, drive, k, sim)
        data["drives"].append(item)
        for name, rounds in item["runs"].items():
            print(f"drive {item['id']} {item['regime']:11s} {name:5s} steps {drive.length:2d} "
                  f"clicks {rounds[-1]['clicks']:3d} NDCG@{k} first {rounds[0]['ndcg']} "
                  f"last {rounds[-1]['ndcg']} [{item['source']}]", flush=True)

    page = (HERE / "viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*__THREE__*/", args.three.read_text(encoding="utf-8"), 1)
    page = page.replace("/*__DATA__*/null", payload, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
