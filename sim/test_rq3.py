"""Regression checks for the RQ3 adapter and paired seed summaries."""

from dataclasses import replace

import pytest

from sim.episodes import SimulationConfig
from sim.rq3 import paired_gaps, run_sweep
from sim.rq3_stub import run_case


def _config():
    return {
        "cutoffs": [1, 3],
        "examination_decays": [0.0, 1.0],
        "seeds": [469, 470],
        "rounds": 2,
        "scenarios": {"recurring": {
            "regimes": ["clear", "dust_storm", "winter"], "regime_block_size": 2,
        }},
    }


def test_stub_sweep_is_paired_and_reproducible():
    simulator = replace(SimulationConfig.from_json("experiments/member1-simulator.json"),
                        episode_count=8)
    rows = run_sweep(_config(), simulator, run_case, "stub")
    assert len(rows) == 16
    assert rows == run_sweep(_config(), simulator, run_case, "stub")
    gaps = paired_gaps(rows)
    assert len(gaps) == 4
    assert all(row["seeds"] == 2 and row["source"] == "stub" for row in gaps)


def test_real_sweep_rejects_stub_provenance():
    simulator = replace(SimulationConfig.from_json("experiments/member1-simulator.json"),
                        episode_count=8)
    with pytest.raises(ValueError, match="provenance"):
        run_sweep(_config(), simulator, run_case, "real")
