from types import SimpleNamespace

import numpy as np
import pytest

from retrieval import rq2_inputs as inputs
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle


@pytest.fixture
def saved(tmp_path):
    memset = make_synthetic_memories(n_memories=20, n_queries=4, seed=10)
    memset.bundle = SimpleNamespace(seed=10)
    table = make_synthetic_oracle(memset, seed=10)
    scores = np.random.default_rng(0).random((4, 20))
    table.save(tmp_path / "seed10_oracle.npz")
    inputs.save_far_lite(tmp_path / "seed10_far_lite.npz", memset, scores)
    inputs.write_manifest(tmp_path)
    return tmp_path, memset, table, scores


def test_saved_files_load_back(saved):
    folder, memset, table, scores = saved
    assert np.array_equal(inputs.oracle(memset, 10, folder).utility, table.utility)
    far = inputs.SavedFarLite(folder)
    far.fit(memset)
    ranking = far.retrieve(memset.queries[2], k=5)
    ranking.validate()
    assert ranking.memory_ids.tolist() == np.argsort(-scores[2])[:5].tolist()


def test_a_changed_file_is_refused(saved):
    folder, memset, table, _ = saved
    table.utility = table.utility + 1
    table.save(folder / "seed10_oracle.npz")  # manifest not updated
    with pytest.raises(ValueError, match="checksum"):
        inputs.oracle(memset, 10, folder)


def test_a_different_memory_set_is_refused(saved):
    folder, memset, *_ = saved
    memset.memories[0].embedding = memset.memories[0].embedding + 1
    with pytest.raises(ValueError, match="different memory set"):
        inputs.oracle(memset, 10, folder)
    with pytest.raises(ValueError, match="different memory set"):
        inputs.SavedFarLite(folder).fit(memset)
