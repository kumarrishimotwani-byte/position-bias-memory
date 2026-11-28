"""Step 3: the prediction panel for Member 1's demo shell, render(frame_state, ax).

Uses frame_state["state"], ["action"], ["next_state"]; optionally ["retrieved_ids"]
(for example from Member 3's retriever). Without it, cosine retrieval is used.
The first two state values are drawn as a position (x, y).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from contracts import Query
from worldmodel.error import cosine_ids, decoded_prediction
from worldmodel.memory import build, load_config


@lru_cache(maxsize=1)
def _bundle():
    return build(load_config())


def render(frame_state: dict, ax, bundle=None) -> None:
    ax.clear()
    if frame_state.get("next_state") is None:  # last frame: nothing left to predict
        ax.set_title("World model prediction")
        ax.text(0.5, 0.5, "drive finished", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    b = bundle or _bundle()
    state = np.asarray(frame_state["state"], np.float32)
    action = np.asarray(frame_state["action"], np.float32)
    true = np.asarray(frame_state["next_state"], np.float32)
    query = Query(-1, -1, -1, 0, state, action, b.embedder(state, action), true)
    k = b.cfg["eval"]["k"]
    ids = frame_state.get("retrieved_ids")
    ids = cosine_ids(query, b.memset.memories)[:k] if ids is None else list(ids)[:k]
    ax.plot(*state[:2], "s", color="0.5", label="now")
    ax.plot(*true[:2], "o", ms=11, mfc="none", color="black", label="true next")
    ax.plot(*decoded_prediction(b, query, ids)[:2], "x", ms=9, color="tab:blue", label="with memory")
    ax.plot(*decoded_prediction(b, query, [])[:2], "+", ms=11, color="tab:orange", label="no memory")
    ax.set_xlim(state[0] - 2.5, state[0] + 2.5)
    ax.set_ylim(state[1] + 2.5, state[1] - 2.5)  # y grows downwards, as on the rover map
    stub = " (STUB data)" if b.memset.source == "stub" else ""
    ax.set_title(f"World model prediction{stub}")
    ax.legend(loc="upper left", fontsize=6, framealpha=0.9)
