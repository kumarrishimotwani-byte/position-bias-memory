"""Step 4: oracle utility (contract 3), u(q, m) = error(q, none) - error(q, only m)."""
from __future__ import annotations

import os

import numpy as np
import torch

from contracts import OracleUtility
from worldmodel.error import prediction_error
from worldmodel.memory import build, cli_config
from worldmodel.predictor import get_model, memory_tensors


@torch.no_grad()
def utility_matrix(bundle, queries) -> np.ndarray:
    """(len(queries), n_memories). Positive = the memory lowers the prediction error."""
    model = get_model(bundle)
    mem = memory_tensors(bundle.memset.memories)  # (M, W, dim)
    M, W = mem[0].shape[:2]
    mask = torch.ones(M, W, dtype=torch.bool)
    empty = [x[:1, :0] for x in mem]
    table = np.zeros((len(queries), M), dtype=np.float32)
    for i, q in enumerate(queries):
        s = torch.from_numpy(np.asarray(q.state, np.float32))[None]
        a = torch.from_numpy(np.asarray(q.action, np.float32))[None]
        z_true = model.target(torch.from_numpy(np.asarray(q.target_next_state, np.float32))[None])
        err0 = ((model(s, a, *empty, mask[:1, :0]) - z_true) ** 2).mean()
        z_hat = model(s.expand(M, -1), a.expand(M, -1), *mem, mask)
        table[i] = (err0 - ((z_hat - z_true) ** 2).mean(1)).numpy()
    return table


def make_oracle(memset, seed: int | None = None) -> OracleUtility:
    """The `oracle` role. `memset` must come from worldmodel.memory.

    The seed that built the memory set also fixed the model, so the table
    records the bundle's seed and ignores anything else passed here
    (review of PR #15).
    """
    bundle = memset.bundle
    if seed is not None and seed != bundle.seed:
        import warnings
        warnings.warn(f"make_oracle(seed={seed}) ignored; the table was built with "
                      f"seed {bundle.seed}", stacklevel=2)
    oracle = OracleUtility(memset.query_ids(), memset.memory_ids(),
                           utility_matrix(bundle, memset.queries),
                           "error_drop_vs_empty", bundle.seed, memset.source)
    oracle.validate()
    return oracle


def make_verifier(memset):
    """verify(query_id, memory_id) for Member 4's LUCID-style baseline (D-016)."""
    oracle = make_oracle(memset)
    return lambda q, m: oracle.value(int(q), int(m)) > 0


def output_path(cfg: dict, source: str, name: str) -> str:
    os.makedirs(cfg["output_dir"], exist_ok=True)
    return os.path.join(cfg["output_dir"], ("stub_" if source == "stub" else "") + name)


def sanity_report(bundle, oracle: OracleUtility) -> str:
    cfg, memset = bundle.cfg, bundle.memset
    k, eps = cfg["eval"]["k"], cfg["oracle"]["useful_threshold"]
    rng = np.random.default_rng([bundle.seed, 25])
    names = ("no memory", f"random {k}", f"oracle top {k}", f"oracle bottom {k}")
    err = {n: [] for n in names}
    for q in memset.queries:
        best = oracle.ideal_ranking(q.query_id)
        for name, ids in zip(names, ([], rng.permutation(oracle.memory_ids), best, best[::-1])):
            err[name].append(prediction_error(q, ids, k))
    u = oracle.utility
    same = (np.array([q.regime_id for q in memset.queries])[:, None]
            == np.array([m.regime_id for m in memset.memories])[None, :])
    lines = [f"# Oracle sanity report (source: {oracle.source})", "",
             f"- table: {u.shape[0]} queries x {u.shape[1]} memories, seed {bundle.seed}",
             f"- utility min / median / max: {u.min():.4f} / {np.median(u):.4f} / {u.max():.4f}",
             f"- share of pairs useful (u > {eps}): {(u > eps).mean():.3f}",
             f"- share of pairs harmful (u < -{eps}): {(u < -eps).mean():.3f}",
             f"- queries with no useful memory: {(~(u > eps).any(1)).mean():.3f}",
             f"- mean utility, same regime: {u[same].mean():.4f}",
             f"- mean utility, other regime: {u[~same].mean():.4f}", "",
             "| context | mean latent error | median latent error |", "|---|---|---|"]
    lines += [f"| {n} | {np.mean(v):.4f} | {np.median(v):.4f} |" for n, v in err.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    cfg = cli_config()
    bundle = build(cfg)
    oracle = make_oracle(bundle.memset, bundle.seed)
    path = output_path(cfg, oracle.source, "oracle_utility.npz")
    oracle.save(path)
    report = sanity_report(bundle, oracle)
    with open(output_path(cfg, oracle.source, "oracle_sanity.md"), "w") as f:
        f.write(report)
    print(report)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
