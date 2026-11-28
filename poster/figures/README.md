# Poster figures (Member 4)

Rendered for the A0 Canva poster at 2x their on-poster pixel size.

| File | Shows | Data |
|---|---|---|
| `fig_loop.png` | The feedback loop and where the two biases enter | none (diagram) |
| `fig_ranking.png` | A: RQ2 NDCG@5 on real inputs; B: the synthetic matching-correction result already on the poster | A: `experiments/rq2/results/rq2_real_summary.csv` from PR #28 (in review); B: the poster's existing numbers |
| `fig_rq4.png` | RQ4 closed-loop rehearsal: deployed-policy NDCG@5 under each bias | `experiments/rq4/results/stub_rq4_closed_loop_damage.csv` from PR #18 (in review); STUB data |

Regenerate: `python poster/figures/make_figures.py poster/figures <rq2_summary.csv> <rq4_damage.csv>`.
The palette is the poster's own (PBM blue, Cascade orange, navy, greys); every series
also has its own marker shape, so colour is never the only cue.
