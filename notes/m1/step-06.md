# Step 6 — Animated poster demo shell

## What and why

Replay a rover drive beside three panels for the predictor, the memory ranks and their exposure, and evaluation over successive rounds. For example, the ranking panel can show that the first-ranked memory was examined while useful memories lower in the same list were skipped. The panel slots let their owners show that behavior against the same rover episode.

## What was built

`demo/shell.py` draws a route on the terrain reconstructed from the episode seed, including the changing hazard mask and the episode's goal. Its three panel slots call the existing `render(frame_state, ax)` function. `demo/player.html` packages each frame and the playback controls together for replay in a browser without a server or network. A toy episode and the stock panel stubs are labelled on screen.

## How to check it

From the repository root, install `requirements.txt` and generate or obtain the Member 1 dataset. Export a dust-storm drive with the stock panels:

```sh
python -m demo --episodes data/member1/episodes.npz --episode-id 12 \
  --sim-config experiments/member1-simulator.json \
  --output data/member1/poster-demo-stub-panels.html
```

Open the output in a browser. Confirm Play moves the rover, Pause stops playback, and the slider and Back/Next buttons can position the replay. Check the hazard counters, start and goal markers, and the three stub panels. Pass `--output data/member1/toy-poster-demo-stub.html` alone to try the labelled toy replay without a dataset. The same commands run with Python and the project requirements in Colab. For inline use, call `IPython.display.HTML(demo.shell.render_demo(episode, sim_config=config))`.

## Decisions

See `D-010`. The demo retains the scaffold's Matplotlib panel signature and uses the existing component-role YAML. The exported replay uses inline images and browser controls so the poster can run offline with identical frames. Teammates who need Python control can use the `make_animation` or `render_demo` functions directly.

## What the next person needs

Change `panel_prediction`, `panel_ranking`, or `panel_metrics` in a components YAML and pass it with `--components`. `frame_state` contains `round`, `step`, `episode`, `regime`, `regime_id`, `state`, `next_state`, `action`, `trajectory_xy`, `goal_xy`, `hazard_hits` and `goal_reached`. `next_state` and `action` are `None` on the final frame. Treat the data as read-only. For a real experiment, pass a `frame_data(step)` callback to `render_demo` or `write_demo` with the intended retrieval round and any panel-specific logged data. If no round is supplied, it defaults to the rover step for the stock replay. Each renderer gets its own Matplotlib `Axes`.
