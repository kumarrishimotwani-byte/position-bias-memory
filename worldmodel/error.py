"""Step 3: prediction_error(query, ranking, k), the `prediction_error` role."""
from __future__ import annotations

import numpy as np
import torch

from contracts import Ranking
from worldmodel.memory import build, cli_config
from worldmodel.predictor import get_model, memory_tensors


@torch.no_grad()
def predict_latent(bundle, query, memory_ids):
    model = get_model(bundle)
    s = torch.from_numpy(np.asarray(query.state, np.float32))[None]
    a = torch.from_numpy(np.asarray(query.action, np.float32))[None]
    if len(memory_ids):
        memories = [bundle.memset.get_memory(int(i)) for i in memory_ids]
        mem = [x.flatten(0, 1)[None] for x in memory_tensors(memories)]
    else:
        mem = [s.new_zeros(1, 0, s.shape[1]), a.new_zeros(1, 0, a.shape[1]),
               s.new_zeros(1, 0, s.shape[1])]
    return model(s, a, *mem, torch.ones(1, mem[0].shape[1], dtype=torch.bool))[0]


def prediction_error(query, ranking, k: int) -> float:
    """Mean squared latent error with the top-k of `ranking` as context.

    `ranking` is a contracts.Ranking, or a list of memory ids, best first. Order
    inside the top-k does not matter; ranking quality acts through WHICH memories
    make the cut. `query` must come from worldmodel.memory (build / make_memories).
    """
    bundle = query.bundle
    ids = ranking.memory_ids if isinstance(ranking, Ranking) else ranking
    z_hat = predict_latent(bundle, query, list(ids[:k]))
    z_true = get_model(bundle).target(
        torch.from_numpy(np.asarray(query.target_next_state, np.float32))[None])[0]
    return float(((z_hat - z_true) ** 2).mean())


def decoded_prediction(bundle, query, memory_ids) -> np.ndarray:
    return get_model(bundle).decode(predict_latent(bundle, query, memory_ids)[None])[0].numpy()


def cosine_ids(query, memories) -> list[int]:
    scores = np.stack([m.embedding for m in memories]) @ query.embedding
    return [memories[i].memory_id for i in np.argsort(-scores, kind="stable")]


def main() -> None:
    cfg = cli_config()
    b = build(cfg)
    k = cfg["eval"]["k"]
    empty = [prediction_error(q, [], k) for q in b.memset.queries]
    cos = [prediction_error(q, cosine_ids(q, b.memset.memories), k) for q in b.memset.queries]
    print(f"[{b.memset.source}] latent error over {len(empty)} queries (mean / median)")
    print(f"  no memory    : {np.mean(empty):.4f} / {np.median(empty):.4f}")
    print(f"  cosine top-{k} : {np.mean(cos):.4f} / {np.median(cos):.4f}")


if __name__ == "__main__":
    main()
