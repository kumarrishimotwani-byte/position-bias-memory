"""RQ1 wiring on the tiny STUB setup. Skipped until Member 3's retrieval/ is present."""
import numpy as np
import pytest

pytest.importorskip("retrieval.loop")

from worldmodel.oracle import make_oracle  # noqa: E402
from worldmodel.rq1_loop import run_one  # noqa: E402


def test_rq1_records(bundle, cfg):
    cfg["rq1_loop"].update(n_rounds=3, eval_every=1)
    cfg["loop_settings"] = {**cfg.get("loop_settings", {}), "min_best": 0.0}
    records, facts = run_one(bundle, make_oracle(bundle.memset), seed=0)
    assert {r.method for r in records} == {"naive", "no_clicks", "cosine", "oracle"}
    assert all(r.source == "stub" and np.isfinite(r.values["prediction_error"]) for r in records)
    # before any feedback the loop ranks exactly like cosine
    first = {r.method: r.values["ndcg@k"] for r in records if r.round == 0}
    assert first["naive"] == first["cosine"] == first["no_clicks"]
    assert 0 <= facts["click_rate"] <= 1
