# Member 1, step 7 · Simulator methods and poster visuals

## What we are doing

Describe the simulator in the paper and show the same seeded terrain under each regime on the poster.

## Why

Simulation makes hazard labels observable, and non-stationarity changes which memories may help prediction over time. For example, a slope stays in place while its hazard flag changes from clear weather to a dust storm.

## What I built

- `paper/member1-simulator.tex` describes the grid, regimes, rover behavior, episode records, and success rule.
- `poster/render_terrain.py` recreates the terrain and hazard masks through the simulator APIs and reads an example rollout from the shared `Episode` archive.
- `poster/member1-simulated-terrain-regimes.png` is the rendered 300 dpi poster figure. `poster/member1-panel.md` provides the caption, reproduction command, and live demo cues.

## How to check it

Run the figure command in `poster/member1-panel.md` with the generated episode archive. Check that the maps share their tile colors and that the dust-storm panel marks both sand and slopes. The clear panel marks sand, and the winter panel marks slopes.

## Decisions

The figure uses a common map and a recorded drive so readers can compare hazards cell by cell (D-011).

## What the next person needs

The team can embed the PNG and its caption in the poster, and include the TeX subsection under Methods. The figure depicts the simulation setup. Experiment results belong in their own figures.
