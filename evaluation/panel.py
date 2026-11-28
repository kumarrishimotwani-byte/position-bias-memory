"""Member 4, step 7: live metrics panel for the poster demo.

Plugs into Member 1's demo shell through   render(frame_state, ax)   (D-010).
It draws NDCG@k (ranking quality) and the Gini of retrieval counts (how
concentrated retrieval is) up to the current round. When the loop is
rich-get-richer, Gini climbs while NDCG stalls; that is the picture we want
a poster visitor to see.

Data source, in order:
  1. frame_state["metrics"]: a list of MetricsRecord from a real run
  2. frame_state["metrics_csv"]: path to a runner CSV
  3. otherwise a small cached stub run (labelled STUB in the title)
Both metrics live on [0, 1], so one shared y-axis is honest (no dual axes).
"""
from __future__ import annotations

import tempfile
from functools import lru_cache

from contracts import load_records
from evaluation.plots import INK, INK2, style_axes, style_for

PANEL_CONFIG = "experiments/rq4/panel.yaml"


@lru_cache(maxsize=1)
def _stub_records():
    from evaluation.runner import run
    out_dir = tempfile.mkdtemp(prefix="m4_panel_")  # portable: works on Windows too
    records, _ = run(PANEL_CONFIG, out_dir=out_dir, plot=False)
    return tuple(records)


def _records(frame_state: dict):
    if frame_state.get("metrics"):
        return list(frame_state["metrics"])
    if frame_state.get("metrics_csv"):
        return load_records(frame_state["metrics_csv"])
    return list(_stub_records())


def render(frame_state: dict, ax, method: str = "naive") -> None:
    records = [r for r in _records(frame_state) if r.method == method]
    rnd = int(frame_state.get("round", 0))
    by_round = {}
    for r in records:  # average over seeds per round
        by_round.setdefault(r.round, []).append(r.values)
    rounds = sorted(x for x in by_round if x <= rnd)  # empty until the first checkpoint
    ax.clear()
    style_axes(ax)
    colour, marker, _ = style_for(method)
    for metric, ls, name in (("ndcg@k", "-", "NDCG@k"), ("gini_retrieval", "--", "Gini")):
        ys = [sum(v.get(metric, float("nan")) for v in by_round[x]) / len(by_round[x])
              for x in rounds]
        if rounds:
            ax.plot(rounds, ys, linestyle=ls, color=colour if metric == "ndcg@k" else INK2,
                    marker=marker if metric == "ndcg@k" else None, markersize=3, linewidth=2)
            ax.annotate(f"{name} {ys[-1]:.2f}", (rounds[-1], ys[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7, color=INK2,
                        annotation_clip=False)
    last = max(by_round) if by_round else 1
    ax.set_xlim(0, max(last, 1) * 1.25)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("feedback round", fontsize=7, color=INK2)
    stub = any(r.source == "stub" for r in records) or not records
    ax.set_title(f"Live metrics ({method})" + (" [STUB DATA]" if stub else ""),
                 fontsize=8, color=INK, loc="left")
    if not rounds:
        ax.text(0.5, 0.5, "waiting for the first checkpoint", transform=ax.transAxes,
                ha="center", va="center", fontsize=7, color=INK2)
