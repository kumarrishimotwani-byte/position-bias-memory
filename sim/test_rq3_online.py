from dataclasses import replace

import numpy as np
import pytest
import yaml

from sim.episodes import SimulationConfig, generate_episodes
from sim.rq3 import SweepCase


def test_chronological_backend_uses_only_past_memories_and_one_model(tmp_path):
    pytest.importorskip("torch")
    from sim.rq3_online import ChronologicalBackend

    with open("experiments/rq3/member1.yaml", encoding="utf-8") as handle:
        options = yaml.safe_load(handle)["backend_options"]
    with open(options["model_config"], encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["predictor"].update(steps=1, batch=4)
    config["cache_dir"] = str(tmp_path / "models")
    model_config = tmp_path / "model.yaml"
    model_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    backend = ChronologicalBackend(**dict(options, model_config=model_config))
    sim = SimulationConfig.from_json(options["simulation_config"])
    episodes = generate_episodes(replace(sim, episode_count=24, regime_block_size=8))
    case = SweepCase("frequent_shifts", sim.regimes, 8, 3, 0.8, sim.seed, 2)
    records = backend(case, episodes)

    assert len(backend.batches) == 2
    for batch in backend.batches:
        assert max(m.episode_id for m in batch.memories.memories) < min(
            q.episode_id for q in batch.memories.queries)
        assert batch.memories.bundle.model is backend.training.model
        assert all(q.bundle is batch.memories.bundle for q in batch.memories.queries)
    assert set(backend.batches[0].oracle.memory_ids) < set(backend.batches[1].oracle.memory_ids)
    assert [record.method for record in records] == ["naive", "oracle"]
    for record in records:
        record.validate()
        assert record.source == "real"
        assert np.isfinite(record.values["prediction_error"])
    with pytest.raises(ValueError, match="chronologically ordered"):
        backend.prepare(episodes[::-1], case.seed)
