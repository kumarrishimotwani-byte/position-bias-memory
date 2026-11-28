"""Member 3, step 1: fit the tokenizer from a config and check Zipf and Heaps.

    python -m retrieval.tokenizer_report --config experiments/rq2/tokenizer.yaml

Writes <name>_laws.json and <name>_laws.png to the config's output_dir,
prefixed `stub_` when the memories are synthetic.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import yaml

from contracts import load_component
from retrieval.laws import heaps_fit, rank_frequencies, vocabulary_growth, zipf_fit
from retrieval.tokenizer import StateTokenizer

DATA, FIT, INK, GRID = "#2a78d6", "#6b6a66", "#262624", "#e4e3df"


def summarise(memset, tokenizer: StateTokenizer) -> tuple[dict, list[str]]:
    tokens = [t for m in memset.memories for t in tokenizer.memory_tokens(m)]
    vocabulary = {t for m in memset.memories for t in tokenizer.memory_terms(m)}
    queries = [tokenizer.query_terms(q) for q in memset.queries]
    found = [t in vocabulary for terms in queries for t in terms]
    summary = {
        "source": memset.source,
        "memories": len(memset.memories),
        "merges_learned": len(tokenizer.merges),
        "tokens": len(tokens),
        "token_vocabulary": len(set(tokens)),
        "index_term_vocabulary": len(vocabulary),
        "query_terms_found_in_memories": float(np.mean(found)) if found else None,
        "zipf": zipf_fit(tokens),
        "heaps": heaps_fit(tokens),
    }
    return summary, tokens


def plot(path: str, tokens: list[str], summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    freqs = rank_frequencies(tokens)
    ranks = np.arange(1, len(freqs) + 1)
    z = summary["zipf"]
    a.loglog(ranks, freqs, color=DATA, linewidth=2, label="observed")
    a.loglog(ranks, z["C"] / ranks ** z["s"], color=FIT, linewidth=1.5, linestyle="--",
             label=f"fit: s = {z['s']:.2f}, R² = {z['r2']:.2f}")
    a.set(title="Zipf: frequency vs rank", xlabel="rank", ylabel="frequency")

    n = np.arange(1, len(tokens) + 1)
    h = summary["heaps"]
    b.loglog(n, vocabulary_growth(tokens), color=DATA, linewidth=2, label="observed")
    b.loglog(n, h["K"] * n ** h["beta"], color=FIT, linewidth=1.5, linestyle="--",
             label=f"fit: β = {h['beta']:.2f}, R² = {h['r2']:.2f}")
    b.set(title="Heaps: vocabulary growth", xlabel="tokens read (n)", ylabel="vocabulary V(n)")

    for ax in (a, b):
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    stub = " (STUB DATA: synthetic memories)" if summary["source"] == "stub" else ""
    fig.suptitle("State tokens" + stub, color=INK)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(config_path: str, out_dir: str | None = None) -> tuple[dict, list[str]]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["components"]) as f:
        roles = yaml.safe_load(f)
    memset = load_component(roles["memories"])(seed=cfg["seed"], **cfg.get("memories", {}))
    memset.validate()
    tokenizer = StateTokenizer(**cfg["tokenizer"]).fit(memset)
    summary, tokens = summarise(memset, tokenizer)
    summary.update(config=os.path.basename(config_path), seed=cfg["seed"])

    out_dir = out_dir or cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, ("stub_" if memset.source == "stub" else "") + cfg["name"])
    paths = [prefix + "_laws.json", prefix + "_laws.png"]
    with open(paths[0], "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    plot(paths[1], tokens, summary)
    return summary, paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Tokenizer Zipf and Heaps report.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    summary, paths = run(args.config, args.out_dir)
    print(json.dumps(summary, indent=2))
    print("\n".join(paths))


if __name__ == "__main__":
    main()
