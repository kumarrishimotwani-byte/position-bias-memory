from matplotlib.figure import Figure

from worldmodel.error import prediction_error
from worldmodel.panel import render


def test_only_the_top_k_matters(bundle):
    q, ids = bundle.memset.queries[0], [m.memory_id for m in bundle.memset.memories[:10]]
    assert prediction_error(q, ids, 3) == prediction_error(q, ids[:3], 3)
    assert abs(prediction_error(q, ids, 0) - prediction_error(q, [], 5)) < 1e-6


def test_panel_draws_a_step_and_the_last_frame(bundle):
    e = bundle.episodes[0]
    ax = Figure().subplots()
    render({"state": e.states[0], "action": e.actions[0], "next_state": e.states[1]}, ax, bundle)
    assert "STUB" in ax.get_title()
    render({"state": e.states[-1], "action": None, "next_state": None}, ax, bundle)
