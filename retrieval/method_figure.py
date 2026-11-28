"""Member 3, step 8: the method figure for the paper and poster.

    python -m retrieval.method_figure            writes paper/member3-retrieval.pdf and .png

(a) the feedback loop; (b) the correction on a worked example. The numbers in
(b) are an illustration chosen by hand, not experimental data; they are
computed here by the same learners the loop uses.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from contracts import FeedbackLog
from retrieval.learners import naive_learner, pbm_estimate

INK, MUTED, BOX, EDGE = "#262624", "#6b6a66", "#f4f3ef", "#a8a69e"
NAIVE, PBM, TRUE = "#2a78d6", "#eb6834", "#c9c7bf"

# Worked example: A is shown at rank 1, B at rank 2; rank 2 is examined half the time.
GAMMA = np.array([1.0, 0.5])
TRUTH = np.array([0.45, 0.60])
SHOWN = 100


def example() -> dict[str, np.ndarray]:
    """Expected click counts for A and B, estimated by both learners."""
    clicks = np.rint(SHOWN * GAMMA * TRUTH).astype(int)  # 45 and 30
    rank = np.repeat([1, 2], SHOWN)
    click = np.concatenate([np.arange(SHOWN) < c for c in clicks]).astype(np.int8)
    n = len(rank)
    log = FeedbackLog(round=np.tile(np.arange(SHOWN), 2), query_id=np.zeros(n, int), rank=rank,
                      memory_id=rank - 1, examined=click.astype(bool), click=click,
                      swapped=np.zeros(n, bool), source="stub")
    ids = np.array([0]), np.array([0, 1])
    return {"true": TRUTH, "naive": naive_learner(log, *ids).values[0],
            "PBM": pbm_estimate(log, *ids, GAMMA).values[0]}


def _loop_panel(ax) -> None:
    ax.set(xlim=(0, 10), ylim=(0, 6))
    ax.axis("off")
    boxes = {  # name: (x, y, title, detail)
        "retriever": (0.1, 3.7, "Retriever", "BM25 on state tokens,\ncosine, or hybrid"),
        "rank": (3.5, 3.7, "Ranking", "prior + learned value;\nexplore, swap ranks"),
        "exposure": (6.9, 3.7, "Exposure", "PBM or Cascade:\nwhich ranks are seen"),
        "log": (6.9, 0.6, "Feedback log", "clicks only where\nexamined"),
        "learner": (3.5, 0.6, "Learner", "naive: clicks / shown\nPBM: clicks / $\\Sigma\\hat\\gamma$"),
    }
    for x, y, title, detail in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), 3.0, 1.7, boxstyle="round,pad=0,rounding_size=0.15",
                                    facecolor=BOX, edgecolor=EDGE, linewidth=0.8))
        ax.text(x + 1.5, y + 1.32, title, ha="center", va="center", fontsize=8, weight="bold",
                color=INK)
        ax.text(x + 1.5, y + 0.58, detail, ha="center", va="center", fontsize=6.6, color=INK)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8,
                                     linewidth=0.9, color=MUTED, shrinkA=0, shrinkB=0))

    arrow((3.1, 4.55), (3.5, 4.55))
    arrow((6.5, 4.55), (6.9, 4.55))
    arrow((8.4, 3.7), (8.4, 2.3))
    arrow((6.9, 1.45), (6.5, 1.45))
    arrow((5.0, 2.3), (5.0, 3.7))
    ax.text(5.15, 3.0, "next round", fontsize=6.6, color=MUTED, va="center")
    ax.text(1.6, 5.75, "current state = query", ha="center", fontsize=6.6, color=MUTED)
    arrow((1.6, 5.65), (1.6, 5.4))
    ax.set_title("(a) Retrieval and feedback loop", fontsize=8.5, color=INK, loc="left")


def _example_panel(ax) -> None:
    values = example()
    x = np.arange(2)
    for offset, (name, colour) in enumerate((("true", TRUE), ("naive", NAIVE), ("PBM", PBM))):
        bars = ax.bar(x + (offset - 1) * 0.27, values[name], width=0.25, color=colour, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=6.4, color=INK, padding=1)
    ax.set_xticks(x, ["A at rank 1\n($\\gamma$ = 1.0)", "B at rank 2\n($\\gamma$ = 0.5)"],
                  fontsize=6.8)
    ax.set_ylim(0, 0.82)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=6.6, ncol=3, loc="upper left", handlelength=1)
    ax.set_title("(b) Estimated value (worked example)", fontsize=8.5, color=INK, loc="left")


def draw(out_dir: str = "paper") -> list[str]:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), width_ratios=[1.75, 1],
                               layout="constrained")
    _loop_panel(a)
    _example_panel(b)
    os.makedirs(out_dir, exist_ok=True)
    paths = [os.path.join(out_dir, "member3-retrieval." + ext) for ext in ("pdf", "png")]
    fig.savefig(paths[0], metadata={"CreationDate": None})  # same bytes on every run
    fig.savefig(paths[1], dpi=300)
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw Member 3's method figure.")
    ap.add_argument("--out-dir", default="paper")
    print("\n".join(draw(ap.parse_args().out_dir)))


if __name__ == "__main__":
    main()
