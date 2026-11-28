# Step 10: paper, poster, rehearsal

**Status: Member 2's parts are written. Assembly waits on the other members.**

**What I built.** `paper/member2-world-model.tex` (method, step 7),
`paper/member2-rq1.tex` (RQ1 result, this step), `poster/member2-panel.md` (poster text),
`worldmodel/figures.py` (poster diagram) and the RQ1 figure
`experiments/rq1/results/stub_rq1_loop.png`.

**How to check it.** Read the .tex files against `notes/m2/step-08.md` and `step-09.md`;
every number should match. Regenerate the figures with `bash run_step9.sh`.

**Demo.** Member 1's shell runs with my prediction panel through
`experiments/rq1/components.yaml`; checked on `m1/step-10-rq3`, the rover moves and the
panel updates. For the rehearsal, play episode 12 and point at the panel while explaining
that the cross is the prediction with memories and the plus without.

**Questions to be ready for.**
- *Why does the oracle need a simulator?* Utility is defined by the true next state, which
  only a simulator gives us for every query.
- *Why can utility be negative?* A memory from the wrong regime pulls the attention readout
  toward the wrong transition, so the prediction gets worse than with no memory at all.
- *How is this different from click relevance judgments?* Ours is measured in the agent's
  own loss, not a human's opinion, so it is graded and signed rather than binary.
- *Biggest limitation?* The world model barely distinguishes regimes (step 8), so every
  effect we measure is small, and utility is measured one memory at a time while the model
  is given five.

**What is still needed from the team.** Member 3's real naive and PBM learners to drop the
`stub` label from RQ1; Member 4's RQ4 numbers for the comparison paragraph; one owner for
the final paper assembly and the decision-id renumbering.
