# My reviews of Member 1 (DRAFT: read the change yourself, then record the outcome)

Checks were run on 2026-11-28 on Ubuntu with Python 3.

## Step 3, episodes dataset (branch m1/step-03-episodes, commit 6cbc07f)
In plain words: a shortest-path rover with some random moves drives on one seeded map. Hazards depend on the regime, which changes every 12 episodes. Each drive is saved as a contract `Episode`.

Checked (on the later m1/step-10-rq3 checkout):
- 144 episodes, 48 per regime, all pass `Episode.validate()`
- Generating twice gives identical states and actions
- Loads in my memory store (`python -m worldmodel.integrate`)
- Regime ids present; step note present; tests pass there (23)

Worth raising (not contract violations):
- Drives are short (median 9 steps); 15 of 144 are shorter than my 4-step memory window.
- Only about 1,400 steps in total, which looks too few for my predictor.
- Actions are the exact change in position, so the only hard part of the next state is terrain and hazard.

Suggested outcome: Approved, with the notes above. Not checked: free Colab.

## Step 6, demo shell (commit adbc1d8)
My `render(frame_state, ax)` panel plugged in through `--components experiments/rq1/components.yaml` with no change to `demo/` (checked on m1/step-10-rq3).

Suggested outcome: Approved once it has also been run on free Colab (not checked).

## Step 10, RQ3
Not reviewable yet: only a stub run exists.
