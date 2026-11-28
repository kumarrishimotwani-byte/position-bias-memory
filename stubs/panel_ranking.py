"""STUB panel (Member 3 replaces it): replays a hand-made Feedback log.

Shows, for one query, which ranks were examined and clicked in this round.
Interface: render(frame_state: dict, ax) -> None  (see D-006).
"""
from __future__ import annotations

import numpy as np

# Hand-made log: rounds x ranks. 2 = clicked, 1 = examined only, 0 = not examined.
_LOG = np.array([[2, 1, 0, 1, 0, 0],
                 [2, 1, 1, 0, 0, 0],
                 [2, 0, 1, 0, 0, 0],
                 [1, 2, 0, 0, 1, 0]])


def render(frame_state: dict, ax) -> None:
    row = _LOG[frame_state.get("round", 0) % len(_LOG)]
    colours = ["lightgrey", "skyblue", "seagreen"]
    ax.clear()
    ax.bar(np.arange(1, len(row) + 1), np.ones(len(row)), color=[colours[v] for v in row])
    ax.set_xlabel("rank")
    ax.set_yticks([])
    ax.set_title("Ranking & exposure (STUB): grey unseen, blue seen, green click")
