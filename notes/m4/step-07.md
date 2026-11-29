# Member 4, step 7: live metrics panel

**What we are doing:** a small live chart for the poster demo that shows
ranking quality (NDCG) and retrieval concentration (Gini) round by round.

**Why:** the rich-get-richer loop is the project's core story, and this
panel makes it visible. Gini rising while NDCG stalls means the agent is
stuck on a few memories. Course idea: rank evaluation over time; the
popularity feedback loop.

**What I built:** `evaluation/panel.py` with `render(frame_state, ax)`, the
demo shell's panel interface (D-010). It uses real records from
`frame_state["metrics"]` or `["metrics_csv"]` when given; otherwise a small
cached stub run (`experiments/rq4/panel.yaml`), titled [STUB DATA]. It takes
about 0.1 s for the first frame and under 0.01 s per frame after that.

**How to check it:** `python -m pytest -q evaluation/test_panel.py`.

**Decisions:** none new. NDCG and Gini share one 0–1 axis, so there's no
dual axis.

**Known limit:** on stub data Gini is flat, because the feedback stub uses a
fixed ranking. It will move once Member 3's loop re-ranks from feedback.

**What the next person needs:** Member 1: at integration, set
`panel_metrics: evaluation.panel:render` in `experiments/components.yaml`.
That's a shared file, so it's done through the integration step, not by me
alone.
