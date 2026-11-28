"""Step 5: how many memories are useful, per regime and per phase of time."""
from __future__ import annotations

import numpy as np

from worldmodel.memory import build, cli_config, phases_of
from worldmodel.oracle import make_oracle, output_path


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    cfg = cli_config()
    b = build(cfg)
    oracle = make_oracle(b.memset, b.seed)
    useful = oracle.utility > cfg["oracle"]["useful_threshold"]
    q_reg = np.array([q.regime_id for q in b.memset.queries])
    m_reg = np.array([m.regime_id for m in b.memset.memories])
    phase_of, regimes = phases_of(b.episodes)
    qp = np.array([phase_of[q.episode_id] for q in b.memset.queries])
    mp = np.array([phase_of[m.episode_id] for m in b.memset.memories])

    lines = [f"# Utility report (source: {oracle.source}, seed {b.seed})", "",
             "| query regime | queries | useful memories per query | share useful: same regime "
             "| share useful: other regimes |", "|---|---|---|---|---|"]
    for r in sorted(set(q_reg.tolist())):
        rows = useful[q_reg == r]
        lines.append(f"| {r} | {len(rows)} | {rows.sum(1).mean():.1f} | "
                     f"{rows[:, m_reg == r].mean():.3f} | {rows[:, m_reg != r].mean():.3f} |")
    n = len(regimes)
    share = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1):  # a query can only use memories that already exist
            if (qp == i).any() and (mp == j).any():
                share[i, j] = useful[qp == i][:, mp == j].mean()
    past = [(share[i, j], regimes[i] == regimes[j]) for i in range(n) for j in range(i)
            if not np.isnan(share[i, j])]
    lines += ["", f"Phases in time order (regime ids): {regimes}", "",
              "Share of useful memories among OLDER phases:",
              f"- phases with the same regime as the query: {np.mean([v for v, s in past if s]):.3f}",
              f"- phases with a different regime: {np.mean([v for v, s in past if not s]):.3f}"]
    report = "\n".join(lines) + "\n"
    with open(output_path(cfg, oracle.source, "utility_report.md"), "w") as f:
        f.write(report)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
    im = ax.imshow(share, cmap="viridis")
    ticks = [f"P{i} r{r}" for i, r in enumerate(regimes)]
    ax.set_xticks(range(n), ticks, rotation=90, fontsize=7)
    ax.set_yticks(range(n), ticks, fontsize=7)
    ax.set_xlabel("memory written in phase (r = regime)")
    ax.set_ylabel("query asked in phase")
    ax.set_title(f"Share of useful memories (source: {oracle.source})", fontsize=10)
    fig.colorbar(im)
    fig.savefig(output_path(cfg, oracle.source, "useful_by_phase.png"), dpi=150)
    print(report)


if __name__ == "__main__":
    main()
