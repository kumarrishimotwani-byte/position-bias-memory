# 3D presentation demo

Two forms with the same 3D view: a **live** demo, computed as you click, and a
recorded **replay** for backup.

## Live demo

    python poster/demo3d/live.py        # opens http://127.0.0.1:8469 ; Ctrl+C stops

Needs numpy, PyYAML, PyTorch and `data/demo/vendor/three.min.js` (below). The
first start trains the world model; later starts take seconds.

- Click a tile: the rover plans the shortest route and drives it.
- Arrows (or the on-screen pad) steer from the rover's point of view: up is
  forward, down reverses, left and right turn that way and move one cell.
- Practise route x50: every step of the route is shown 50 more times, then the
  rover returns to the start with the learned ranking. "Drive it again" uses it.
- Settings: weather (changes the hazards), how the simulated user reads (position
  based or cascade), position bias (eta) and exploration. Changing the way of
  reading or eta resets learning.
- Naive, PBM and Cascade (evaluation/cascade.py, Member 4) learn side by side
  from their own clicks; the tabs or M switch between them.
- Panel tabs: Ranking, Charts, Prediction, Experiment (the saved RQ2 table, read
  from `experiments/rq2/results/rq2_real_summary.csv`) and Help.
- Ranking quality is NDCG@5 over the current route, without exploration, next
  to the ranking with no learning. A route where no memory is useful enough to
  be clicked can score 1.0 for everything; the page says when that is so.
- The learners keep one estimate per (cell, move, weather) and memory, so they
  improve only where the rover has been. A first visit shows the retriever.
- The server listens on this computer only.

Code: `engine.py` (simulation, uses `retrieval.loop.run_session`), `live.py`
(local server), `live.js` (page controls), `results.py` (the RQ2 table). Settings:
`experiments/rq2/learners_mixed.yaml`. Tests: `python -m pytest poster/demo3d`.

## For another computer

    python poster/demo3d/export.py      # the replay
    python poster/demo3d/package.py     # writes data/demo/rover-demo.zip

Unzip there and read `READ_ME_FIRST.txt`. The zip carries the trained model.
The first start on a new computer installs the Python packages (internet once).

## Replay

One HTML file that opens in Chrome or Edge with no internet and no Python.
A rover drives over a 3D view of the simulator map. At each step, beams link it
to the places where its top 5 retrieved memories were recorded, coloured not
examined, examined or clicked. Tabs switch between naive, PBM and Cascade.

## Build

From the repository root:

    python -m sim.dataset generate --output data/member1/episodes.npz   # once
    python poster/demo3d/export.py                                      # about 2 minutes

Output: `data/demo/demo3d.html` (not tracked by git; copy it where you need it).

The page needs `data/demo/vendor/three.min.js`: file `package/build/three.min.js`
from https://registry.npmjs.org/three/-/three-0.149.0.tgz (three.js, MIT licence).

## Controls

Space play/pause · left/right step · N next click · M next method · 1-4 camera
(orbit, follow, top, rover) · H hide panels · drag and scroll to orbit.

## What is real and what is decoration

| From the project code | Display only |
|---|---|
| map, drives, hazards, hazard hits | tile heights, rocks, rover model |
| retrieved memories and where they were recorded | beams, dust and snow, sky colour |
| examined, clicked, swapped (simulated user) | smooth motion between grid cells |
| NDCG@5, Gini, true usefulness, estimated examination probabilities | |
| world model's predicted next position | |

- The simulator is a flat grid: there is no physics.
- One drive per regime, the longest held-out drive of each (chosen by length only).
- One round per step, over all queries of that drive. Ranking and learner
  settings are those of `experiments/rq2/learners_mixed.yaml`; the memory set,
  seed and number of rounds differ from RQ2, so do not compare the numbers.
- "Examined" and "true usefulness" are shown to the audience; learners see clicks only.
