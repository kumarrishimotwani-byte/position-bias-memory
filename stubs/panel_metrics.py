"""STUB panel (Member 4 replaces it in step 7): dummy NDCG and Gini curves.

Interface: render(frame_state: dict, ax) -> None  (see D-006).
"""
from __future__ import annotations

import numpy as np


def render(frame_state: dict, ax) -> None:
    r = np.arange(frame_state.get("round", 0) + 1)
    ax.clear()
    ax.plot(r, 0.8 - 0.3 * (1 - np.exp(-r / 10)), label="NDCG (dummy)")
    ax.plot(r, 0.3 + 0.5 * (1 - np.exp(-r / 10)), label="Gini (dummy)")
    ax.set_ylim(0, 1)
    ax.set_xlabel("round")
    ax.set_title("Live metrics (STUB)")
    ax.legend(loc="lower right", fontsize=7)
