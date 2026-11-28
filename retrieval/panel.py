"""Member 3, step 5: the ranking and exposure panel for the poster demo.

    retrieval.panel:render      interface render(frame_state, ax)  (D-010)

Shows one query's ranking in the current round: each cell is a rank, labelled
with the memory shown there, and coloured as not examined, examined or clicked.
The axis label counts the distinct memories examined so far, over all queries.

frame_state keys (all optional): "round"; "feedback_log" (a FeedbackLog);
"query_id". Without a log it replays a small loop on STUB data, with a fixed
ranking. This panel shows the hidden `examined` column: it is a view of the
simulation for the audience, not something a learner reads.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from matplotlib.patches import Patch, Rectangle

from retrieval.loop import run_loop
from retrieval.retrievers import CosineRetriever
from stubs.synthetic_memories import make_synthetic_memories
from stubs.synthetic_oracle import make_synthetic_oracle

STATES = (("not examined", "#e4e3df"), ("examined", "#9cc3f0"), ("clicked", "#eda100"))
INK = "#262624"


@lru_cache(maxsize=1)
def _demo_log():
    memset = make_synthetic_memories(n_memories=60, n_queries=6, seed=0)
    oracle = make_synthetic_oracle(memset, seed=0)
    return run_loop(memset, oracle, CosineRetriever(), n_rounds=30, k=8, seed=0)


def render(frame_state: dict, ax) -> None:
    log = frame_state.get("feedback_log")
    if log is None:
        log = _demo_log()
    ax.clear()
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    stub = " [STUB DATA]" if log.source == "stub" else ""
    if not len(log):
        ax.set_title("Ranking and exposure: no feedback yet" + stub)
        return
    r = int(np.clip(frame_state.get("round", 0), log.round.min(), log.round.max()))
    query = frame_state.get("query_id", int(log.query_id[0]))
    rows = np.flatnonzero((log.round == r) & (log.query_id == query))
    rows = rows[np.argsort(log.rank[rows])]
    for i in rows:
        state = 2 if log.click[i] else int(log.examined[i])
        rank = int(log.rank[i])
        ax.add_patch(Rectangle((rank - 0.46, 0), 0.92, 1, color=STATES[state][1]))
        label = f"m{log.memory_id[i]}" + ("\nclick" if state == 2 else "")
        ax.text(rank, 0.5, label, ha="center", va="center", fontsize=7, color=INK)
    last = int(log.rank[rows].max()) if len(rows) else 1
    ax.set_xlim(0.5, last + 0.5)
    ax.set_ylim(0, 1.45)  # room for the legend
    ax.set_xticks(range(1, last + 1))
    seen = len(np.unique(log.memory_id[(log.round <= r) & log.examined]))
    ax.set_xlabel(f"rank  ·  distinct memories examined so far: {seen}")
    ax.set_title(f"Ranking and exposure, query {query}, round {r}" + stub)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in STATES], loc="upper center",
              ncol=3, fontsize=7, frameon=False)
