"""Member 3, step 10: saved real inputs for RQ2 (D-037).

    python -m retrieval.rq2_inputs build  --seeds 10 11 12 --out experiments/rq2/inputs
    python -m retrieval.rq2_inputs verify --seed 10        --out experiments/rq2/inputs

`build` trains Member 2's world model once per data seed and saves its oracle
table and FAR-lite scores with SHA-256 checksums. `verify` rebuilds one seed
from scratch and compares it with the saved files. The comparison itself only
reads the files, through the components below:

    memories   retrieval.rq2_inputs:memories
    oracle     retrieval.rq2_inputs:oracle
    far_lite   retrieval.rq2_inputs:SavedFarLite

Needs torch for `build` and `verify`; loading needs Member 2's memory code and
Member 1's episode file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from contracts import MemorySet, OracleUtility, Query, Ranking

INPUTS = Path("experiments/rq2/inputs")
CONFIG = "experiments/rq1/worldmodel_chosen.yaml"
THREADS = 2  # torch threads per build; results matched across 1 and 2 on Member 3's machine


def fingerprint(memset: MemorySet) -> str:
    """A hash of everything in a memory set that the comparison depends on."""
    h = hashlib.sha256()
    for m in memset.memories:
        h.update(np.int64([m.memory_id, m.episode_id, m.t_start]).tobytes())
        for a in (m.window_states, m.window_actions, m.embedding):
            h.update(np.asarray(a, np.float32).tobytes())
    for q in memset.queries:
        h.update(np.int64([q.query_id, q.episode_id, q.t]).tobytes())
        for a in (q.state, q.action, q.embedding, q.target_next_state):
            h.update(np.asarray(a, np.float32).tobytes())
    return h.hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(folder: Path) -> None:
    files = sorted(folder.glob("*.npz"))
    with open(folder / "MANIFEST.sha256", "w", encoding="ascii", newline="\n") as f:
        f.writelines(f"{sha256(p)}  {p.name}\n" for p in files)


def checked(path: Path) -> Path:
    """The path, after confirming its checksum matches the manifest beside it."""
    manifest = (path.parent / "MANIFEST.sha256").read_text(encoding="ascii").split()
    wanted = dict(zip(manifest[1::2], manifest[0::2]))
    if wanted.get(path.name) != sha256(path):
        raise ValueError(f"{path} does not match its checksum in MANIFEST.sha256")
    return path


def save_far_lite(path: Path, memset: MemorySet, values: np.ndarray) -> None:
    np.savez_compressed(path, query_ids=memset.query_ids(), memory_ids=memset.memory_ids(),
                        scores=values, fingerprint=fingerprint(memset))


# --- components read by the comparison -------------------------------------------

@lru_cache(maxsize=32)
def memories(seed: int) -> MemorySet:
    from worldmodel.memory import make_memories
    return make_memories(seed=seed, config=CONFIG)


def oracle(memset: MemorySet, seed: int, folder: Path = INPUTS) -> OracleUtility:
    """The saved table of this data seed, if it belongs to this memory set."""
    table = OracleUtility.load(checked(Path(folder) / f"seed{seed}_oracle.npz"))
    table.validate()
    saved = np.load(checked(Path(folder) / f"seed{seed}_far_lite.npz"))
    if str(saved["fingerprint"]) != fingerprint(memset):
        raise ValueError(f"seed {seed}: the saved files were built from a different memory set")
    if not (np.array_equal(table.query_ids, memset.query_ids())
            and np.array_equal(table.memory_ids, memset.memory_ids())):
        raise ValueError(f"seed {seed}: table ids do not match the memory set")
    return table


class SavedFarLite:
    """FAR-lite as scored at build time (Retriever contract)."""

    name = "far_lite"

    def __init__(self, folder: Path = INPUTS):
        self.folder = Path(folder)

    def fit(self, memset: MemorySet) -> None:
        seed = memset.bundle.seed
        saved = np.load(checked(self.folder / f"seed{seed}_far_lite.npz"))
        if str(saved["fingerprint"]) != fingerprint(memset):
            raise ValueError(f"seed {seed}: FAR-lite scores belong to a different memory set")
        self.ids = saved["memory_ids"]
        self.rows = {int(q): row for q, row in zip(saved["query_ids"], saved["scores"])}

    def retrieve(self, query: Query, k: int) -> Ranking:
        scores = self.rows[query.query_id]
        order = np.lexsort((self.ids, -scores))[:k]
        return Ranking(query.query_id, self.ids[order], scores[order], self.name)


# --- building ---------------------------------------------------------------------

def compute(seed: int, cache_dir: str | None = None):
    """(memory set, oracle table, FAR-lite scores) for one data seed."""
    import torch

    from worldmodel.far_lite import FarLiteRetriever
    from worldmodel.memory import build, load_config
    from worldmodel.oracle import make_oracle

    torch.set_num_threads(THREADS)
    cfg = load_config(CONFIG)
    if cache_dir is not None:
        cfg["cache_dir"] = cache_dir
    memset = build(cfg, seed=seed).memset
    table = make_oracle(memset)
    far = FarLiteRetriever()
    far.fit(memset)
    scores = np.stack([far.score_all(q) for q in memset.queries])
    return memset, table, scores


def _build_one(job):
    seed, folder = job
    memset, table, scores = compute(seed)
    table.save(Path(folder) / f"seed{seed}_oracle.npz")
    save_far_lite(Path(folder) / f"seed{seed}_far_lite.npz", memset, scores)
    useful = table.utility.max(1)
    return seed, {"memories": len(memset.memories), "queries": len(memset.queries),
                  "source": table.source,
                  "queries_with_positive_utility": int((useful > 0).sum()),
                  "queries_with_utility_above_0.02": int((useful > 0.02).sum())}


def build_inputs(seeds: list[int], folder: Path, workers: int) -> dict:
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        facts = dict(pool.map(_build_one, [(s, str(folder)) for s in seeds]))
    write_manifest(folder)
    info = {"config": CONFIG, "machine": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "torch_threads": THREADS,
            "seeds": {str(s): facts[s] for s in sorted(facts)}}
    with open(folder / "build_info.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    return info


def verify(seed: int, folder: Path) -> dict:
    """Rebuild one seed with an empty model cache and compare with the saved files."""
    with tempfile.TemporaryDirectory() as cache:
        memset, table, scores = compute(seed, cache)
    saved = OracleUtility.load(checked(folder / f"seed{seed}_oracle.npz"))
    far = np.load(checked(folder / f"seed{seed}_far_lite.npz"))
    return {"memory_set_identical": str(far["fingerprint"]) == fingerprint(memset),
            "oracle_max_abs_difference": float(np.abs(saved.utility - table.utility).max()),
            "far_lite_max_abs_difference": float(np.abs(far["scores"] - scores).max())}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or verify the saved RQ2 inputs.")
    ap.add_argument("action", choices=["build", "verify"])
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", type=Path, default=INPUTS)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.action == "build":
        if not args.seeds:
            ap.error("build needs --seeds")
        print(json.dumps(build_inputs(args.seeds, args.out, args.workers), indent=2))
    else:
        if args.seed is None:
            ap.error("verify needs --seed")
        print(json.dumps(verify(args.seed, args.out), indent=2))


if __name__ == "__main__":
    main()
