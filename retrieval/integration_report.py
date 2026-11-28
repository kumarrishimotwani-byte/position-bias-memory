"""Member 3, step 9: retrieval wired to the real components on main (D-035).

    python -m retrieval.integration_report --config experiments/rq2/integration.yaml

Part A  Member 1's real episodes -> state tokenizer: Zipf and Heaps checks.
        Writes real_<name>_tokenizer.json.
Part B  Feedback loop with the naive, PBM and Cascade learners, scored by
        Member 4's metrics. Writes <name>_metrics.csv (Metrics contract),
        prefixed stub_ because memories and oracle are still stubs.

Two rankings are scored for each method after the last round:
    <method>_shown     the ranking the loop would show next (without
                       exploration or swaps)
    <method>_estimate  the learner's own estimates, ignoring the prior; memories
                       without an estimate come last
NDCG compares each with the oracle utility. Loop measures (share examined,
Gini, Zipf exponent of retrieval counts) come from the log of that run.

A metric can be undefined (NDCG when no memory is useful for any query); the
metrics library then leaves it out. The CSV cell is empty and the printed table
shows N/A. Printed means cover the seeds where the metric is defined.
"""
from __future__ import annotations

import argparse
import json
import os
from functools import partial

import numpy as np
import yaml

from contracts import (EstimatedUtility, Memory, MemorySet, MetricsRecord, Query, load_component,
                       save_records)
from retrieval.loop import PolicyEstimate, prior_scores, ranking_scores
from retrieval.tokenizer import StateTokenizer
from retrieval.tokenizer_report import summarise
from sim.episodes import SimulationConfig


def windows_from_episodes(episodes, window: int, stride: int, query_every: int) -> MemorySet:
    """Windows for the token check. Embeddings are left empty: they are Member 2's."""
    none = np.zeros(0, np.float32)
    memories, queries = [], []
    for e in episodes:
        if e.episode_id % query_every == 0:
            for t in range(e.length):
                queries.append(Query(len(queries), e.episode_id, e.regime_id, t, e.states[t],
                                     e.actions[t], none, e.states[t + 1]))
        else:
            for t in range(0, e.length - window + 1, stride):
                memories.append(Memory(len(memories), e.episode_id, e.regime_id, t,
                                       e.states[t:t + window + 1], e.actions[t:t + window], none))
    sources = {e.source for e in episodes}
    out = MemorySet(memories, queries, embed_dim=0,
                    source="stub" if "stub" in sources else "real")
    out.validate()
    return out


def tokenizer_check(cfg: dict, roles: dict) -> dict:
    spec = cfg["episodes"]
    episodes = load_component(roles["episodes"])(
        SimulationConfig.from_json(spec["simulator_config"]))
    memset = windows_from_episodes(episodes, spec["window"], spec["stride"], spec["query_every"])
    tokenizer = StateTokenizer(**cfg["tokenizer"]).fit(memset)
    summary, _ = summarise(memset, tokenizer)
    positions = np.concatenate([m.window_states[:, :2] for m in memset.memories])
    summary.update(
        episodes=len(episodes), queries=len(memset.queries),
        windows="cut by Member 3 for this check; not Member 2's memories",
        distinct_positions=len(np.unique(positions, axis=0)),
        distinct_position_symbols=len({tuple(tokenizer.state_quantiser.symbols(s)[:2])
                                       for m in memset.memories for s in m.window_states}))
    return summary


def loop_records(cfg: dict, roles: dict, config_name: str) -> list[MetricsRecord]:
    metrics = load_component(roles["metrics"])
    learners = {"fixed": None,
                "naive": load_component(roles["learner_naive"]),
                "pbm": partial(load_component(roles["learner_pbm"]), **cfg["pbm"]),
                "cascade": load_component(roles["learner_cascade"])}
    loop, k = cfg["loop"], cfg["metrics_k"]
    rule = {key: loop[key] for key in ("rule", "n0", "weight", "mix")}
    records = []
    for model in cfg["exposure_models"]:
        for seed in cfg["seeds"]:
            memset = load_component(roles["memories"])(seed=seed, **cfg["memories"])
            oracle = load_component(roles["oracle"])(memset, seed=seed)
            ids = memset.query_ids(), memset.memory_ids()
            if not (np.array_equal(ids[0], oracle.query_ids)
                    and np.array_equal(ids[1], oracle.memory_ids)):
                raise ValueError("the oracle table and memory set must share one grid")
            for name, learner in learners.items():
                retriever = load_component(roles["retriever"])()
                log = load_component(roles["feedback"])(
                    memset, oracle, retriever, learner=learner, exposure_model=model,
                    seed=seed, **loop)
                prior = prior_scores(retriever, memset)
                estimate = None if learner is None else learner(log, *ids)
                counts = np.ones(prior.shape, dtype=np.int64)
                shown = ranking_scores(prior, estimate, **rule)
                rankings = [PolicyEstimate(f"{name}_shown", *ids, shown, counts,
                                           source=log.source)]
                if estimate is not None:
                    rankings.append(EstimatedUtility(f"{name}_estimate", *ids, estimate.values,
                                                     counts, source=log.source))
                for ranking in rankings:
                    record = metrics(ranking, oracle, k=k, seed=seed, log=log,
                                     config=f"{config_name}:{model}")
                    record.round = int(log.round.max())
                    records.append(record)
    return records


def averages(records: list[MetricsRecord]) -> dict:
    """{(config, method): {metric: mean over seeds}}."""
    grouped: dict = {}
    for r in records:
        for name, value in r.values.items():
            grouped.setdefault((r.config, r.method), {}).setdefault(name, []).append(value)
    return {key: {n: float(np.mean(v)) for n, v in vals.items()} for key, vals in grouped.items()}


def table_row(config: str, method: str, values: dict) -> str:
    """One printed line; a metric that is undefined for this run shows as N/A."""
    cells = [format(values[name], spec) if name in values else "N/A"
             for name, spec in (("ndcg@k", ".3f"), ("kendall_tau", "+.3f"),
                                ("share_examined", ".3f"), ("gini_retrieval", ".3f"))]
    return f"  {config:22s} {method:18s} " + "  ".join(f"{c:>6s}" for c in cells)


def run(config_path: str, out_dir: str | None = None):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["components"]) as f:
        roles = yaml.safe_load(f)
    out_dir = out_dir or cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    tokens = tokenizer_check(cfg, roles)
    records = loop_records(cfg, roles, cfg["name"])
    stub = any(r.source == "stub" for r in records)
    paths = [os.path.join(out_dir, f"{tokens['source']}_{cfg['name']}_tokenizer.json"),
             os.path.join(out_dir, ("stub_" if stub else "") + cfg["name"] + "_metrics.csv")]
    with open(paths[0], "w", encoding="utf-8", newline="\n") as f:
        json.dump(tokens, f, indent=2)
        f.write("\n")
    save_records(records, paths[1])
    return tokens, records, paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 9 integration check.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    tokens, records, paths = run(args.config, args.out_dir)
    print(f"[{tokens['source']} episodes] tokenizer")
    print(json.dumps(tokens, indent=2))
    k = records[0].k
    print(f"\n[{records[0].source}] mean over seeds: ndcg@{k}, kendall_tau, share_examined, gini")
    for (config, method), v in averages(records).items():
        print(table_row(config, method, v))
    print("\n".join(paths))


if __name__ == "__main__":
    main()
