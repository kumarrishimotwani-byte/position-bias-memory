import pytest
import torch

from worldmodel.predictor import get_model, memory_tensors


@pytest.mark.parametrize("n", [0, 1, 5, 20])
def test_accepts_any_number_of_memories(bundle, n):
    model, q = get_model(bundle), bundle.memset.queries[0]
    s, a = torch.from_numpy(q.state)[None], torch.from_numpy(q.action)[None]
    if n:
        mem = [x.flatten(0, 1)[None] for x in memory_tensors(bundle.memset.memories[:n])]
    else:
        mem = [s.new_zeros(1, 0, s.shape[1]), a.new_zeros(1, 0, a.shape[1]),
               s.new_zeros(1, 0, s.shape[1])]
    z = model(s, a, *mem, torch.ones(1, mem[0].shape[1], dtype=torch.bool))
    assert z.shape == (1, model.dims["latent_dim"])
    assert torch.isfinite(z).all()
