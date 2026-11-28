# Paste at the end of DECISIONS.md (D-050..D-055 are already there)

### D-056: Hazard flag as a second target, tested and rejected
- Date: 2026-11-28
- By: Member 2 and agent (step 8)
- Status: Rejected
- Context: With only the latent next-state objective, memories from the query's own regime
  were barely more useful than memories from other regimes (D-055).
- Decision: A linear head on the latent predicting the state's hazard flag was tried, under
  a rule fixed before the run (worldmodel/model_choice.py) and judged on the far_train
  split only: adopt only if the same-minus-other regime gap is positive for every data seed
  and beats the current model on average. It raised the mean gap (+0.025 against +0.005)
  but was negative for seed 8, so the rule rejected it. The code stays, switched off by
  `predictor.hazard_weight = 0`, so the test can be repeated with more data.
- Alternatives tried earlier and not adopted: a LayerNorm latent; four times the episodes.
- Impact: worldmodel/predictor.py, worldmodel/model_choice.py,
  experiments/rq1/worldmodel_chosen.yaml (generated, do not edit by hand). No contract change.

### D-057: A no-clicks control for RQ1
- Date: 2026-11-28
- By: Member 2 and agent (step 9)
- Status: Proposed
- Context: In the loop a memory's score changes both because of clicks and because being
  shown adds evidence to the denominator of the re-ranking rule (D-026, Member 3's). Without a control,
  any change in prediction error would be credited to the clicks.
- Decision: Every RQ1 run is repeated with a grader that erases all clicks; the difference
  is what the clicks themselves contribute and is reported beside the headline numbers. On
  our run it was -0.017, so the clicks helped slightly and the churn did the damage.
- Impact: worldmodel/rq1_loop.py. No contract change.

### D-058: Publish the oracle table, with its limitation stated
- Date: 2026-11-28
- By: Member 2 and agent (step 8)
- Status: Proposed, supersedes D-055
- Context: D-055 held the real table back because the world model did not clearly prefer
  memories from the query's own regime. The attempted fix was rejected (D-056), and RQ1,
  RQ2 and RQ4 all need a real table to measure against.
- Decision: Publish `experiments/rq1/results/oracle_utility.npz` and the sanity and utility
  reports as real results. The error table (no memory 4.57, random 5 4.16, oracle top 5
  3.50, oracle bottom 5 5.48) may be quoted. The regime split (useful share 0.364 same
  against 0.340 other among older phases; mean gap over three data seeds +0.005, negative
  for one) may NOT be quoted as evidence that memories are regime-specific, and any paper
  or poster text using the table must carry that limitation.
- Impact: notes/m2/step-08.md, paper/member2-rq1.tex, poster/member2-panel.md,
  experiments/rq1/results/. No contract change.
