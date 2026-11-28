"""Poster figures for 'Position Bias in World-Model Memory' (A0, Canva).

Each figure is rendered at 2x its on-poster pixel size, so text sizes here are
given in points that land at roughly the poster's own sizes once placed.
Palette = the poster's own accents: PBM blue, Cascade orange, ink navy,
greys for baselines. Identity is also carried by marker shape + direct labels.
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "Inter", "font.size": 22, "axes.titleweight": "bold"})
INK, INK2, MUTED, GRID, AXIS = "#17263b", "#253346", "#42566b", "#e3e6ea", "#b9c1ca"
BLUE, ORANGE, GREEN, MAGENTA = "#0d658c", "#a34d13", "#13715e", "#963d68"
PALE = {"blue": "#e6f0f5", "orange": "#f7ece4", "green": "#e4f1ed", "magenta": "#f4e8ee",
        "grey": "#eef1f4"}
DPI = 200  # 2 px per poster px when the figure is sized at poster_px / 100 inches


def poster_fig(w_px, h_px):
    return plt.figure(figsize=(w_px * 2 / DPI, h_px * 2 / DPI), dpi=DPI, facecolor="white")


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=19, length=0)
    ax.grid(axis="x", color=GRID, linewidth=1.2)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- 1. flow chart
def flowchart(path):
    """Two-row loop: store -> rank -> examine ; examine -> grade -> learn -> rank."""
    fig = poster_fig(960, 520)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 960)
    ax.set_ylim(520, 0)
    ax.axis("off")
    W, H = 286, 136

    def box(x, y, title, lines, edge, fill):
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=16",
                                    linewidth=2.6, edgecolor=edge, facecolor=fill))
        ax.text(x + W / 2, y + 36, title, ha="center", va="center", fontsize=21,
                fontweight="bold", color=INK)
        for i, line in enumerate(lines):
            ax.text(x + W / 2, y + 78 + i * 32, line, ha="center", va="center", fontsize=16,
                    color=INK2)

    def arrow(p, q, rad=0.0, color=INK2):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=30, linewidth=2.8,
                                     color=color, connectionstyle=f"arc3,rad={rad}",
                                     shrinkA=0, shrinkB=0))

    def pill(x, y, w, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, 44, boxstyle="round,pad=0,rounding_size=22",
                                    linewidth=0, facecolor=color))
        ax.text(x + w / 2, y + 22, text, ha="center", va="center", fontsize=15,
                fontweight="bold", color="white")

    xs, y1, y2 = [12, 337, 662], 24, 330
    box(xs[0], y1, "Memory store", ["windows from", "earlier drives"], GREEN, PALE["green"])
    box(xs[1], y1, "Rank top-k", ["retriever prior", "+ learned score"], BLUE, PALE["blue"])
    box(xs[2], y1, "Examine", ["PBM: rank i seen w.p. $\\gamma_i$", "Cascade: stop at 1st click"],
        ORANGE, PALE["orange"])
    box(xs[2], y2, "Grade", ["click = examined", "and judged helpful"], MAGENTA, PALE["magenta"])
    box(xs[1], y2, "Learn utility", ["naive CTR · PBM ÷ $\\hat\\gamma$", "Cascade ÷ E(i)"],
        INK, PALE["grey"])
    arrow((xs[0] + W + 6, y1 + H / 2), (xs[1] - 6, y1 + H / 2))
    arrow((xs[1] + W + 6, y1 + H / 2), (xs[2] - 6, y1 + H / 2))
    arrow((xs[2] + W / 2, y1 + H + 54), (xs[2] + W / 2, y2 - 6))
    arrow((xs[2] - 6, y2 + H / 2), (xs[1] + W + 6, y2 + H / 2))
    arrow((xs[1] + W / 2, y2 - 6), (xs[1] + W / 2, y1 + H + 6))
    ax.text(xs[1] + W / 2 - 14, (y1 + H + y2) / 2, "re-rank next round", ha="right",
            va="center", fontsize=16, color=MUTED, style="italic")
    pill(xs[2] + 18, y1 + H + 8, W - 36, "BIAS 1 · position", ORANGE)
    pill(xs[2] + 18, y2 + H + 10, W - 36, "BIAS 2 · self-grading", MAGENTA)
    ax.text(xs[0] + W / 2, y2 + 40, "Only examined memories", ha="center", fontsize=16,
            color=INK2)
    ax.text(xs[0] + W / 2, y2 + 74, "can earn credit, so the", ha="center", fontsize=16,
            color=INK2)
    ax.text(xs[0] + W / 2, y2 + 108, "loop can lock in its picks", ha="center", fontsize=16,
            color=INK2)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- 2. ranking quality
METHODS = [  # key, label, colour, marker, filled
    ("fixed", "No learning", MUTED, "o", False),
    ("far_lite", "FAR-lite", "#8a96a3", "D", True),
    ("naive", "Naive", INK, "o", True),
    ("cascade", "Cascade", ORANGE, "^", True),
    ("pbm", "PBM", BLUE, "s", True),
]


def ranking_quality(summary_csv, path):
    rows = [r for r in csv.DictReader(open(summary_csv))
            if r["metric"] == "ndcg@k" and r["comparison"] == "own_loop" and r["rule"] == "mixed"]
    val = {(r["exposure"], r["prior"], r["method"]): float(r["mean"]) for r in rows}
    cells = [("pbm", "cosine"), ("pbm", "bm25"), ("cascade", "cosine"), ("cascade", "bm25"),
             ("no_bias", "cosine"), ("no_bias", "bm25")]
    names = {"pbm": "PBM exposure", "cascade": "Cascade exposure", "no_bias": "No position bias"}

    fig = poster_fig(960, 820)
    ax = fig.add_axes([0.235, 0.385, 0.735, 0.47])
    style(ax)
    ys = [0, 0.75, 2, 2.75, 4, 4.75]
    for (exp, prior), y in zip(cells, ys):
        vs = [val[(exp, prior, m)] for m, *_ in METHODS]
        ax.plot([min(vs), max(vs)], [y, y], color=GRID, linewidth=3, zorder=1)
        for j, ((m, lab, col, mk, filled), v) in enumerate(zip(METHODS, vs)):
            dy = (j - 2) * 0.09  # dodge so equal scores never hide each other
            ax.scatter(v, y + dy, s=170, marker=mk, color=col if filled else "white",
                       edgecolors=col, linewidths=2.4, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{names[e]}\n{p}" if p == "cosine" else p for e, p in cells],
                       fontsize=17, color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0.35, 0.62)
    ax.set_xticks([0.4, 0.45, 0.5, 0.55, 0.6])
    ax.set_xlabel("NDCG@5 after 50 rounds (oracle = 1.0)", fontsize=17, color=MUTED)
    fig.text(0.03, 0.985, "A  Real inputs, learned world model (PR #28)", fontsize=21,
             fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.948, "10 data seeds × 3 loop seeds · starting retriever cosine or BM25",
             fontsize=16, color=MUTED, va="top")
    # legend (identity is also in marker shape)
    handles = [ax.scatter([], [], s=150, marker=mk, color=col if f else "white", edgecolors=col,
                          linewidths=2.2) for _, _, col, mk, f in METHODS]
    fig.legend(handles, [lab for _, lab, *_ in METHODS], ncol=5, loc="upper left",
               bbox_to_anchor=(0.02, 0.918), frameon=False, fontsize=16, handletextpad=0.2,
               columnspacing=1.1, labelcolor=INK2)

    # panel B: the synthetic numbers already on the poster
    bx = fig.add_axes([0.235, 0.055, 0.735, 0.15])
    style(bx)
    synth = {"PBM exposure": {"fixed": 0.859, "naive": 0.851, "match": 0.867},
             "Cascade exposure": {"fixed": 0.859, "naive": 0.801, "match": 0.877}}
    for y, (lab, d) in enumerate(synth.items()):
        bx.plot([min(d.values()), max(d.values())], [y, y], color=GRID, linewidth=3, zorder=1)
        bx.scatter(d["fixed"], y - 0.12, s=170, marker="o", color="white", edgecolors=MUTED,
                   linewidths=2.4, zorder=3)
        bx.scatter(d["naive"], y, s=170, marker="o", color=INK, zorder=3)
        corr_col, corr_mk = (BLUE, "s") if lab.startswith("PBM") else (ORANGE, "^")
        bx.scatter(d["match"], y + 0.12, s=170, marker=corr_mk, color=corr_col, zorder=3)
    bx.set_yticks([0, 1])
    bx.set_yticklabels(list(synth), fontsize=17, color=INK2)
    bx.invert_yaxis()
    bx.set_ylim(1.6, -0.6)
    bx.set_xlim(0.79, 0.89)
    bx.set_xticks([0.80, 0.82, 0.84, 0.86, 0.88])
    fig.text(0.03, 0.262, "B  Synthetic memories, matching correction (5 seeds)", fontsize=21,
             fontweight="bold", color=INK, va="top")
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- 3. RQ4 damage
def rq4(damage_csv, path):
    rows = list(csv.DictReader(open(damage_csv)))
    v = {(r["condition"], r["method"]): float(r["value_mean"]) for r in rows
         if r["metric"] == "ndcg@k"}
    conds = [("no_bias", "No bias"), ("exposure_only", "Position bias"),
             ("selfgrade_only", "Lenient grading"),
             ("selfgrade_reinforced_only", "Familiarity grading"),
             ("both", "Both (uniform)"), ("both_reinforced", "Both (familiarity)")]
    fig = poster_fig(960, 520)
    ax = fig.add_axes([0.255, 0.17, 0.715, 0.62])
    style(ax)
    frozen = v[("no_bias", "naive_fixed")]
    ax.axvline(frozen, color=MUTED, linestyle=(0, (5, 4)), linewidth=2, zorder=1)
    ax.text(frozen - 0.004, -0.62, "frozen ranking", fontsize=15, color=MUTED, va="center",
            ha="right")
    for y, (c, _) in enumerate(conds):
        a, b = v[(c, "naive")], v[(c, "pbm")]
        ax.plot([a, b], [y, y], color=GRID, linewidth=3, zorder=1)
        ax.scatter(a, y - 0.13, s=170, marker="o", color=INK, zorder=3)
        ax.scatter(b, y + 0.13, s=170, marker="s", color=BLUE, zorder=3)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([lab for _, lab in conds], fontsize=17, color=INK2)
    ax.set_ylim(len(conds) - 0.45, -0.85)
    ax.set_xlim(0.58, 0.97)
    ax.set_xlabel("NDCG@5 of the ranking the loop shows (round 59)", fontsize=17, color=MUTED)
    handles = [ax.scatter([], [], s=150, marker="o", color=INK),
               ax.scatter([], [], s=150, marker="s", color=BLUE)]
    ax.legend(handles, ["Naive learner in the loop", "PBM learner (true γ)"], ncol=2,
              loc="lower left", bbox_to_anchor=(-0.33, 1.02), frameon=False, fontsize=16,
              labelcolor=INK2, handletextpad=0.2)
    fig.text(0.03, 0.965, "SYNTHETIC REHEARSAL · closed loop, 5 seeds (#18, in review)",
             fontsize=17, fontweight="bold", color=MAGENTA, va="top")
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    out = sys.argv[1]
    flowchart(f"{out}/fig_loop.png")
    ranking_quality(sys.argv[2] if len(sys.argv) > 2 else "experiments/rq2/results/rq2_real_summary.csv", f"{out}/fig_ranking.png")
    rq4(sys.argv[3] if len(sys.argv) > 3 else "experiments/rq4/results/stub_rq4_closed_loop_damage.csv", f"{out}/fig_rq4.png")
    print("ok")
