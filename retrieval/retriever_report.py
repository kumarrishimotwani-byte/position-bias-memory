"""Member 3, step 2: wiring check of the three retrievers from a config.

    python -m retrieval.retriever_report --config experiments/rq2/retrievers.yaml

For each retriever: the mean oracle utility of its top k, next to two reference
points (all memories, which is what random ranking gets on average, and the
oracle's own top k). This is a sanity check, not NDCG; ranking quality is
measured by evaluation/ (Member 4). Also reports how many query terms BM25's
top k share, against an average memory. Output is prefixed `stub_` when a stub
is used.

If the config has a `pagerank` section, that retriever is added, along with how
the top-k lists compare: overlap with cosine, and the share of all memories that
appear in at least one query's top k (low = exposure concentrated on a few).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import yaml

from contracts import load_component
from retrieval.pagerank import PageRankRetriever
from retrieval.retrievers import BM25Retriever, CosineRetriever, HybridRetriever


def run_seed(cfg: dict, roles: dict, seed: int) -> tuple[dict, bool]:
    memset = load_component(roles["memories"])(seed=seed, **cfg.get("memories", {}))
    oracle = load_component(roles["oracle"])(memset, seed=seed)
    k = cfg["k"]
    bm25_cfg = dict(cfg["bm25"], tokenizer=cfg["tokenizer"])
    retrievers = [BM25Retriever(**bm25_cfg), CosineRetriever(),
                  HybridRetriever(**cfg["hybrid"], **bm25_cfg)]
    if "pagerank" in cfg:
        retrievers.append(PageRankRetriever(**cfg["pagerank"]))
    for r in retrievers:
        r.fit(memset)

    utility = {r.name: [] for r in retrievers}
    utility.update(all_memories=[], oracle=[])
    bm25 = retrievers[0]
    terms = {m.memory_id: set(bm25.tokenizer.memory_terms(m)) for m in memset.memories}
    shared_top, shared_all = [], []
    for q in memset.queries:
        for r in retrievers:
            ranking = r.retrieve(q, k)
            ranking.validate()
            utility[r.name].append(np.mean([oracle.value(q.query_id, int(m))
                                            for m in ranking.memory_ids]))
        utility["all_memories"].append(np.mean(oracle.row(q.query_id)))
        utility["oracle"].append(np.mean([oracle.value(q.query_id, int(m))
                                          for m in oracle.ideal_ranking(q.query_id, k)]))

        query = set(bm25.tokenizer.query_terms(q))
        top = bm25.retrieve(q, k).memory_ids
        shared_top.append(np.mean([len(query & terms[int(m)]) for m in top]))
        shared_all.append(np.mean([len(query & t) for t in terms.values()]))

    row = {f"utility@{k}:{name}": float(np.mean(v)) for name, v in utility.items()}
    row.update({
        "bm25:query_terms_shared_by_top_k": float(np.mean(shared_top)),
        "bm25:query_terms_shared_by_average_memory": float(np.mean(shared_all)),
    })
    if "pagerank" in cfg:
        row.update(graph_diagnostics(memset, retrievers, k))
    stub = "stub" in (memset.source, oracle.source)
    return row, stub


def graph_diagnostics(memset, retrievers: list, k: int) -> dict:
    top = {r.name: [set(r.retrieve(q, k).memory_ids.tolist()) for q in memset.queries]
           for r in retrievers}
    out = {f"share_of_memories_in_some_top_{k}:{name}":
           len(set().union(*lists)) / len(memset.memories) for name, lists in top.items()}
    out["pagerank:top_k_overlap_with_cosine"] = float(np.mean(
        [len(a & b) / k for a, b in zip(top["pagerank"], top["cosine"])]))
    graph = next(r for r in retrievers if r.name == "pagerank")
    linked_to = {j for links in graph.links for j in links}
    out["pagerank:sink_memories"] = sum(not links for links in graph.links)
    out["pagerank:memories_nothing_links_to"] = len(memset.memories) - len(linked_to)
    return out


def run(config_path: str, out_dir: str | None = None) -> tuple[dict, str]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["components"]) as f:
        roles = yaml.safe_load(f)
    results = [run_seed(cfg, roles, s) for s in cfg["seeds"]]
    stub = any(s for _, s in results)
    rows = [r for r, _ in results]
    summary = {
        "source": "stub" if stub else "real",
        "config": os.path.basename(config_path),
        "seeds": cfg["seeds"],
        "mean_over_seeds": {m: float(np.mean([r[m] for r in rows])) for m in rows[0]},
        "sd_over_seeds": {m: float(np.std([r[m] for r in rows], ddof=1)) if len(rows) > 1 else 0.0
                          for m in rows[0]},
    }
    out_dir = out_dir or cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, ("stub_" if stub else "") + cfg["name"] + "_check.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    return summary, path


def main() -> None:
    ap = argparse.ArgumentParser(description="Retriever wiring check.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    summary, path = run(args.config, args.out_dir)
    print(json.dumps(summary, indent=2))
    print(path)


if __name__ == "__main__":
    main()
