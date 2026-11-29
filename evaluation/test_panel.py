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


def test_panel_is_empty_before_first_checkpoint():
    """PR #8 review: round 0 must not show round 8's metrics."""
    recs = [MetricsRecord("naive", r, 5, {"ndcg@k": 0.5, "gini_retrieval": 0.3}, source="real")
            for r in (8, 16)]
    fig, ax = plt.subplots()
    render({"round": 0, "metrics": recs}, ax)
    assert len(ax.lines) == 0
    render({"round": 8, "metrics": recs}, ax)
    assert list(ax.lines[0].get_xdata()) == [8]
    plt.close(fig)


def test_panel_fallback_uses_the_os_temp_dir(tmp_path, monkeypatch):
    """PR #8 review: no hardcoded /tmp (crashed on Windows)."""
    import tempfile

    from evaluation import panel
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    panel._stub_records.cache_clear()
    fig, ax = plt.subplots()
    render({"round": 3}, ax)
    plt.close(fig)
    assert any(p.name.startswith("m4_panel_") for p in tmp_path.iterdir())
    panel._stub_records.cache_clear()
