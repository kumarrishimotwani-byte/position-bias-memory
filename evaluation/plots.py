"""Member 4, step 6: plot templates in one consistent style for every RQ figure.

Colour follows the method (never its position in a list), so naive is the
same blue in every figure of the paper and poster. The palette was checked
with a colour-vision-deficiency validator. Two of the colours are low
contrast on the light surface, so every line also gets a distinct marker and
a direct label at its end; colour never carries identity alone.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
METHOD_STYLE = {  # fixed: colour, marker, line style
    "naive":   ("#2a78d6", "o", "-"),
    "pbm":     ("#eb6834", "s", "-"),
    "cascade": ("#1baf7a", "^", "-"),
    "lucid":   ("#eda100", "D", "-"),
    "oracle":  (INK2, None, "--"),   # reference line, neutral ink
    "naive_fixed":   ("#898781", "v", ":"),  # loop with no learner, neutral muted
}
METRIC_LABEL = {"ndcg@k": "NDCG@k", "kendall_tau": "Kendall τ", "share_examined": "Share examined",
                "gini_retrieval": "Gini of retrievals", "zipf_exponent": "Zipf exponent",
                "prediction_error": "Prediction error", "task_success": "Task success"}


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def style_for(method: str):
    return METHOD_STYLE.get(method, (MUTED, "x", ":"))


def line_by_method(ax, curves: dict, metric: str, title: str = "") -> None:
    """curves: method -> (rounds, mean, sd or None). Draws lines + direct end labels."""
    style_axes(ax)
    ends = []
    for method, (x, y, sd) in curves.items():
        colour, marker, ls = style_for(method)
        x, y = np.asarray(x), np.asarray(y, dtype=float)
        ax.plot(x, y, color=colour, marker=marker, markersize=5, linewidth=2, linestyle=ls,
                label=method)
        if sd is not None:
            ax.fill_between(x, y - sd, y + sd, color=colour, alpha=0.12, linewidth=0)
        ends.append((y[-1], x[-1], method))
    _end_labels(ax, ends)
    ax.set_xlabel("Feedback round", color=INK2, fontsize=9)
    ax.set_ylabel(METRIC_LABEL.get(metric, metric), color=INK2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")


def _end_labels(ax, ends, min_gap_pt=10.0) -> None:
    """Direct labels 6 pt right of each line's last point, nudged apart
    vertically (bottom to top) so close-finishing lines never overlap."""
    fig = ax.figure
    fig.canvas.draw()  # fix the axes transform before measuring
    to_pt = 72.0 / fig.dpi
    last = None
    for y, x, method in sorted(ends):
        y_pt = ax.transData.transform((x, y))[1] * to_pt
        lab_pt = y_pt if last is None else max(y_pt, last + min_gap_pt)
        last = lab_pt
        ax.annotate(method, xy=(x, y), xytext=(6, lab_pt - y_pt), textcoords="offset points",
                    va="center", ha="left", fontsize=8, color=INK2,  # ink, not series colour
                    annotation_clip=False)


def figure(n_panels: int, stub: bool, suptitle: str):
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels + 1.2, 3.4), squeeze=False,
                             layout="constrained", facecolor=SURFACE)
    fig.suptitle(("[STUB / SYNTHETIC DATA] " if stub else "") + suptitle, color=INK, fontsize=11)
    return fig, axes[0]


def finish(fig, axes, path: str) -> None:
    seen = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    handles, labels = list(seen.values()), list(seen)
    if len(labels) >= 2:
        fig.legend(handles, labels, loc="outside right upper", frameon=False, fontsize=8,
                   labelcolor=INK2)
    fig.savefig(path, dpi=180)
    plt.close(fig)
