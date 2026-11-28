"""Step 1: cut Member 1's episodes into memories and queries (contracts 1 and 2)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
import yaml

from contracts import Memory, MemorySet, Query, load_episodes

DEFAULT_CONFIG = "experiments/rq1/worldmodel.yaml"


def load_config(path: str | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f)


def cli_config() -> dict:
    """Config named on the command line, else the default one."""
    return load_config(sys.argv[1] if len(sys.argv) > 1 else None)


def read_episodes(cfg: dict) -> list:
    spec = cfg["episodes"]
    if spec["source"] == "toy":
        from stubs.toy_episodes import make_toy_episodes
        episodes = make_toy_episodes(n_episodes=spec["n_episodes"], length=spec["length"],
                                     seed=cfg["seed"])
        # the stub draws a random regime per episode; group them so that phases exist
        episodes.sort(key=lambda e: e.regime_id)
        for i, e in enumerate(episodes):
            e.episode_id = i
        return episodes
    if not os.path.exists(spec["path"]):
        raise FileNotFoundError(f"{spec['path']} not found. Generate it with Member 1's simulator "
                                "(see notes/m2/step-01.md).")
    return load_episodes(spec["path"])


def phases_of(episodes) -> tuple[dict, list]:
    """A phase is a run of consecutive episode ids with the same regime."""
    phase_of, regimes, last = {}, [], None
    for e in sorted(episodes, key=lambda e: e.episode_id):
        if e.regime_id != last:
            regimes.append(e.regime_id)
            last = e.regime_id
        phase_of[e.episode_id] = len(regimes) - 1
    return phase_of, regimes


def split_episodes(episodes, fractions: dict, seed: int) -> dict:
    """Disjoint episode splits; every phase contributes to every split in proportion."""
    rng = np.random.default_rng([seed, 20])
    phase_of, regimes = phases_of(episodes)
    names = list(fractions)
    splits = {n: [] for n in names}
    for p in range(len(regimes)):
        group = [e for e in episodes if phase_of[e.episode_id] == p]
        order = rng.permutation(len(group))
        edges = np.rint(np.cumsum([fractions[n] for n in names]) * len(group)).astype(int)
        start = 0
        for name, end in zip(names, edges):
            splits[name] += [group[i] for i in order[start:end]]
            start = end
    for name in names:
        splits[name].sort(key=lambda e: e.episode_id)
        if not splits[name]:
            raise ValueError(f"split {name!r} is empty; use more episodes")
    return splits


class Embedder:
    """Fixed (untrained) embedding of (state, action) pairs, so that a query (one step)
    and a memory (several steps) live in the same space."""

    def __init__(self, episodes, embed_dim: int, seed: int):
        rows = np.concatenate([np.hstack([e.states[:-1], e.actions]) for e in episodes])
        self.mean, self.std = rows.mean(0), rows.std(0) + 1e-6
        rng = np.random.default_rng([seed, 21])
        self.proj = rng.normal(0, 1, (rows.shape[1], embed_dim)) / np.sqrt(rows.shape[1])
        self.centre = np.tanh((rows - self.mean) / self.std @ self.proj).mean(0)

    def __call__(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        x = (np.hstack([np.atleast_2d(states), np.atleast_2d(actions)]) - self.mean) / self.std
        v = np.tanh(x @ self.proj).mean(0) - self.centre
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def cut_memories(episodes, embedder, window: int, stride: int) -> list[Memory]:
    out = []
    for e in episodes:  # episodes shorter than the window give no memory
        for t in range(0, e.length - window + 1, stride):
            s, a = e.states[t:t + window + 1], e.actions[t:t + window]
            out.append(Memory(len(out), e.episode_id, e.regime_id, t, s, a, embedder(s[:-1], a)))
    return out


def make_queries(episodes, embedder, per_episode: int, seed: int) -> list[Query]:
    rng = np.random.default_rng([seed, 22])
    out = []
    for e in episodes:
        steps = rng.choice(e.length, min(per_episode, e.length), replace=False)
        for t in sorted(int(x) for x in steps):
            out.append(Query(len(out), e.episode_id, e.regime_id, t, e.states[t], e.actions[t],
                             embedder(e.states[t], e.actions[t]), e.states[t + 1]))
    return out


@dataclass
class Bundle:
    """Everything the world model needs that the MemorySet contract does not carry."""
    cfg: dict
    seed: int
    episodes: list
    splits: dict
    embedder: Embedder
    memset: MemorySet
    far_queries: list
    model: object = field(default=None)


def build(cfg: dict, episodes=None, seed: int | None = None) -> Bundle:
    seed = cfg["seed"] if seed is None else seed
    episodes = read_episodes(cfg) if episodes is None else list(episodes)
    splits = split_episodes(episodes, cfg["split"], seed)
    m, q = cfg["memory"], cfg["queries"]
    embedder = Embedder(splits["train"], m["embed_dim"], seed)
    source = "stub" if any(e.source == "stub" for e in episodes) else "real"
    memset = MemorySet(cut_memories(splits["memory"], embedder, m["window"], m["stride"]),
                       make_queries(splits["query"], embedder, q["per_episode"], seed),
                       m["embed_dim"], source)
    memset.validate()
    far = make_queries(splits["far_train"], embedder, q["far_per_episode"], seed + 1)
    bundle = Bundle(cfg, seed, episodes, splits, embedder, memset, far)
    # let oracle(memset) and prediction_error(query, ...) find their world model again
    memset.bundle = bundle
    for query in memset.queries + far:
        query.bundle = bundle
    return bundle


def make_memories(episodes=None, seed: int | None = None,
                  n_memories: int | None = None, n_queries: int | None = None,
                  config: str | None = None) -> MemorySet:
    """The `memories` role in components.yaml. n_memories / n_queries are upper limits.

    seed=None uses the config's seed, so this role and `python -m worldmodel.memory`
    build the same queries (review of PR #14).
    """
    cfg = load_config(config)
    seed = cfg["seed"] if seed is None else seed
    bundle = build(cfg, episodes, seed)
    memset = bundle.memset
    rng = np.random.default_rng([seed, 23])
    for attr, limit in (("memories", n_memories), ("queries", n_queries)):
        items = getattr(memset, attr)
        if limit is not None and limit < len(items):
            keep = sorted(rng.choice(len(items), limit, replace=False))
            setattr(memset, attr, [items[i] for i in keep])
    return memset


def main() -> None:
    cfg = cli_config()
    b = build(cfg)
    print(f"[{b.memset.source}] episodes={len(b.episodes)} "
          + " ".join(f"{k}={len(v)}" for k, v in b.splits.items()))
    print(f"memories={len(b.memset.memories)} queries={len(b.memset.queries)} "
          f"far-train queries={len(b.far_queries)}")


if __name__ == "__main__":
    main()
