# Rover simulator

**A fixed map, changing hazards.** The rover travels across a seeded grid of plain ground, rocks, slopes, and sand. Clear conditions, dust storms, and winter recur in blocks. Rocks always block movement. The active hazard cells change with the regime, so an older episode can become useful when similar conditions return.

**Figure caption.** Simulated rover terrain and its three hazard masks. The maps share one seed. The terrain panel shows one generated drive from start to goal. Red dots mark hazardous cells in each regime. A successful drive reaches the goal without entering a hazardous cell.

### Live demo cues

1. Start with the rover on the map. Point out a slope cell and compare its hazard marking in clear conditions and during a dust storm.
2. Explain that each drive becomes a recorded episode. When conditions recur, a past episode may help the world model predict the next state.
3. Point to the ranking and exposure panel. An episode needs a chance to be examined before it can earn credit. Then point to the prediction overlay and live metrics as teammates explain what the ranking does downstream.
4. When using the placeholder panels, identify them as synthetic illustrations. The terrain and rover path come from the simulator.

Run this from the repository root after generating the episode archive. It regenerates the 300 dpi poster figure from the shared episode format and simulator configuration.

```sh
python -m poster.render_terrain --config experiments/member1-simulator.json --episodes data/member1/episodes.npz --output poster/member1-simulated-terrain-regimes.png
```
