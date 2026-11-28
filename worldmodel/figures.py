"""Step 7: poster diagram of the world model and the oracle utility."""
from __future__ import annotations

from worldmodel.memory import cli_config
from worldmodel.oracle import output_path


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, text, colour):
        ax.text(x, y, text, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.5", fc=colour, ec="0.3"))

    def arrow(a, b, style="->", colour="0.3"):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=style, color=colour))

    box(1.1, 3.4, "Query\n(state, action)", "#dbe9f6")
    box(1.1, 1.8, "Retrieved memories\n(top-k windows)", "#fde5c8")
    box(4.0, 3.4, "Encoder", "#e8e8e8")
    box(4.0, 1.8, "Attention over\nmemory transitions", "#e8e8e8")
    box(6.4, 2.6, "Predictor", "#e8e8e8")
    box(8.8, 2.6, "Predicted\nnext latent", "#dff0d8")
    box(8.8, 0.9, "Target encoder\n(true next state)", "#dff0d8")
    for a, b in [((2.1, 3.4), (3.4, 3.4)), ((2.3, 1.8), (2.9, 1.8)), ((4.6, 3.4), (5.8, 2.8)),
                 ((5.1, 1.9), (5.8, 2.4)), ((7.1, 2.6), (7.9, 2.6)), ((1.9, 3.0), (2.9, 2.2))]:
        arrow(a, b)
    arrow((8.8, 2.1), (8.8, 1.35), "<->", "crimson")
    ax.text(8.65, 1.72, "error", ha="right", va="center", color="crimson")
    ax.text(4.2, 0.55, "Oracle utility   u(q, m) = error(q, no memory) - error(q, m)",
            ha="center", fontsize=12, weight="bold")
    ax.text(4.2, 0.15, "positive: the memory helps    negative: the memory misleads",
            ha="center", fontsize=9)
    path = output_path(cli_config(), "real", "poster_world_model.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
