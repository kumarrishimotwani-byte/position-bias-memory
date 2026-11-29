"""Member 4, step 6: config-driven experiment runner.

    python -m evaluation.runner --config experiments/rq4/stub.yaml

One YAML config fully describes a run, so every number in the paper can be
regenerated from (config, seed). The pipeline, for each condition and seed:

  memories -> oracle -> feedback log -> [self-grading injection]
           -> learners (naive, pbm, cascade, lucid, oracle)
           -> metrics at each checkpoint round -> CSV + figure

Components come from experiments/components.yaml (plus `overrides:` in the
config). Expected call shapes, which the real components must match:
  memories(seed=..., **config["memories"])             -> MemorySet
  oracle(memset, seed=...)                             -> OracleUtility
  feedback(oracle, seed=..., **feedback settings)      -> FeedbackLog
  learner(log, query_ids, memory_ids, upto_round=...)  -> EstimatedUtility
(only the reference PBM stand-in also receives the true simulator gamma)
Outputs are written to experiments/<rq>/results/, prefixed `stub_` whenever
any component is a stub (AGENTS.md: label stub outputs).

With a `loop:` section the run is CLOSED-LOOP instead: each method ranks,
collects feedback and re-estimates inside Member 3's run_loop, round by round
(see evaluation/closed_loop.py). Without it, the feedback role replays a log
from a fixed ranking.
"""
from __future__ import annotations

import argparse
import copy
import os
from collections import defaultdict

import numpy as np
import yaml

from contracts import EstimatedUtility, MetricsRecord, load_component, save_records
from evaluation.bias_injection import inject_self_grading
from evaluation.cascade import cascade_learner
from evaluation.metrics import compute_metrics
from evaluation.verifier import lucid_verify, oracle_verifier

DEFAULT_LEARNERS = {
    "naive": "evaluation.reference_learners:naive_learner",  # stand-in for Member 3 step 6
    "pbm": "evaluation.reference_learners:pbm_learner",      # stand-in for Member 3 step 7
}


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in (extra or {}).items():
        out[key] = _merge(out.get(key, {}), val) if isinstance(val, dict) else val
    return out


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    cfg.setdefault("conditions", {"default": {}})
    cfg.setdefault("components", "experiments/components.yaml")
    return cfg


def resolve_roles(cfg: dict) -> dict[str, str]:
    with open(cfg["components"]) as f:
        roles = yaml.safe_load(f)
    for k, v in DEFAULT_LEARNERS.items():  # defaults only: a configured learner wins
        roles.setdefault("learner_" + k, v)
    roles.update(cfg.get("overrides", {}))
    return roles


def _is_stub(path: str) -> bool:
    return path.startswith("stubs.") or ".reference_learners:" in path


def _oracle_estimate(oracle, round_) -> EstimatedUtility:
    return EstimatedUtility("oracle", oracle.query_ids, oracle.memory_ids,
                            oracle.utility.astype(float),
                            np.ones(oracle.utility.shape, dtype=np.int64), round_,
                            source=oracle.source)


def run_condition(cfg: dict, roles: dict, condition: str, seed: int) -> list[MetricsRecord]:
    c = _merge(cfg, cfg["conditions"][condition])
    if "loop" in c:  # closed loop on Member 3's run_loop (step 9)
        from evaluation.closed_loop import run_condition_closed
        return run_condition_closed(c, roles, condition, seed)
    fb = dict(c["feedback"])
    k_metric = c.get("metrics_k", fb["k"])
    memset = load_component(roles["memories"])(seed=seed, **c.get("memories", {}))
    oracle = load_component(roles["oracle"])(memset, seed=seed)
    log = load_component(roles["feedback"])(oracle, seed=seed, **fb)
    sg = c.get("self_grading", {})
    if any(sg.get(x, 0) for x in ("leniency", "harshness")):
        log = inject_self_grading(log, seed=seed, **sg)

    from stubs.synthetic_feedback import pbm_gamma  # TRUE gamma for the best-case PBM (D-014)
    gamma = pbm_gamma(fb["k"], fb.get("eta", 1.0))
    learners = {
        "naive": lambda r: load_component(roles["learner_naive"])(
            log, oracle.query_ids, oracle.memory_ids, upto_round=r),
        "pbm": lambda r: (
            load_component(roles["learner_pbm"])(log, oracle.query_ids, oracle.memory_ids,
                                                 gamma=gamma, upto_round=r)
            if roles["learner_pbm"] == DEFAULT_LEARNERS["pbm"]  # only the stand-in gets true gamma
            else load_component(roles["learner_pbm"])(log, oracle.query_ids, oracle.memory_ids,
                                                      upto_round=r)),
        "cascade": lambda r: cascade_learner(log, oracle.query_ids, oracle.memory_ids,
                                             upto_round=r),
        "oracle": lambda r: _oracle_estimate(oracle, r),
    }
    vcfg = c.get("verifier", {})
    verify = oracle_verifier(oracle, noise=vcfg.get("noise", 0.1), seed=seed)
    learners["lucid"] = lambda r: lucid_verify(learners[vcfg.get("base", "naive")](r), verify,
                                               n_verify=vcfg.get("n_verify", 5),
                                               demotion=vcfg.get("demotion", 0.0))

    stub = (any(_is_stub(roles[r]) for r in ("memories", "oracle", "feedback"))
            or "stub" in {memset.source, oracle.source, log.source})  # objects, not just names
    records = []
    for r in c.get("checkpoints", [int(log.round.max())]):
        sub = log if r is None else _truncate(log, r)
        for method in c["methods"]:
            rec = compute_metrics(learners[method](r), oracle, k=k_metric, seed=seed, log=sub,
                                  config=f"{c['name']}:{condition}")
            rec.round = int(r)
            if stub or (method in ("naive", "pbm") and _is_stub(roles["learner_" + method])):
                rec.source = "stub"
            records.append(rec)
    return records


def _truncate(log, r):
    from evaluation.cascade import _upto
    return _upto(log, r)


def run(config_path: str, out_dir: str | None = None, plot: bool = True):
    cfg = load_config(config_path)
    roles = resolve_roles(cfg)
    records = [rec for cond in cfg["conditions"] for seed in cfg["seeds"]
               for rec in run_condition(cfg, roles, cond, seed)]
    stub = any(r.source == "stub" for r in records)
    out_dir = out_dir or os.path.join("experiments", cfg.get("rq", "misc"), "results")
    os.makedirs(out_dir, exist_ok=True)
    prefix = ("stub_" if stub else "") + cfg["name"]
    csv_path = os.path.join(out_dir, prefix + "_metrics.csv")
    save_records(records, csv_path)
    paths = [csv_path]
    if plot:
        paths.append(plot_records(records, cfg, os.path.join(out_dir, prefix + ".png"), stub))
    return records, paths


def summarise(records, metric):
    """(condition, method) -> (rounds, mean over seeds, sd over seeds)."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in records:
        if metric in r.values:
            acc[(r.config.split(":", 1)[1], r.method)][r.round].append(r.values[metric])
    out = {}
    for key, by_round in acc.items():
        rounds = sorted(by_round)
        vals = [by_round[x] for x in rounds]
        out[key] = (rounds, [np.mean(v) for v in vals],
                    np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in vals]))
    return out


def plot_records(records, cfg, path, stub, metric=None):
    from evaluation.plots import figure, finish, line_by_method
    metric = metric or cfg.get("plot_metric", "ndcg@k")
    summ = summarise(records, metric)
    conds = list(cfg["conditions"])
    fig, axes = figure(len(conds), stub, cfg.get("title", cfg["name"]))
    for ax, cond in zip(axes, conds):
        curves = {m: summ[(cond, m)] for m in cfg["methods"] if (cond, m) in summ}
        line_by_method(ax, curves, metric, title=cond.replace("_", " "))
    finish(fig, axes, path)
    return path


def main():
    ap = argparse.ArgumentParser(description="Run an experiment from a YAML config.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    _, paths = run(args.config, args.out_dir)
    print("\n".join(paths))


if __name__ == "__main__":
    main()
