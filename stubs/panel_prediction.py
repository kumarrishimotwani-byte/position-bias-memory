"""STUB panel (Member 2 replaces it): predicted vs true next state placeholder.

Panel interface (provisional, Member 1 owns it in demo/, see D-006):
    render(frame_state: dict, ax) -> None
frame_state carries at least {"round": int}.
"""
from __future__ import annotations

import numpy as np


def render(frame_state: dict, ax) -> None:
    t = np.linspace(0, 2 * np.pi, 50)
    shift = 0.1 * frame_state.get("round", 0)
    ax.clear()
    ax.plot(t, np.sin(t), label="true")
    ax.plot(t, np.sin(t + shift), "--", label="predicted")
    ax.set_title("Prediction (STUB)")
    ax.legend(loc="upper right", fontsize=7)
