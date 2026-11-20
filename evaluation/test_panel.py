"""Member 4 step 7: the panel follows the demo's render(frame_state, ax) interface."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from contracts import MetricsRecord
from evaluation.panel import render


def test_panel_renders_stub_run_and_labels_it():
    fig, ax = plt.subplots()
    for step in (0, 5, 30):
        render({"round": step}, ax)
    assert "STUB" in ax.get_title(loc="left")
    plt.close(fig)


def test_panel_uses_supplied_records():
    recs = [MetricsRecord("naive", r, 5, {"ndcg@k": 0.5, "gini_retrieval": 0.1 * r},
                          source="real") for r in range(5)]
    fig, ax = plt.subplots()
    render({"round": 3, "metrics": recs}, ax)
    assert "STUB" not in ax.get_title(loc="left")
    assert max(ax.lines[0].get_xdata()) == 3  # only rounds up to the current one
    plt.close(fig)
