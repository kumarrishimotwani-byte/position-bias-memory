# Step 1: memory store

**What we are doing.** Cutting Member 1's drives into windows of 4 moves (memories) and turning each moment of other drives into a query.

**Why.** Retrieval needs a collection and queries. Course idea: a memory is a document, the current situation is the query.

**What I built.** `worldmodel/memory.py`: disjoint episode splits, a fixed embedding, `Memory`/`Query` objects from `contracts`, and `make_memories` (the `memories` role).

**How to check it.**
Generate Member 1's dataset once (needs their `sim/` code):

    git worktree add ../sim-ref origin/m1/step-10-rq3
    (cd ../sim-ref && python -m sim.dataset generate --output ../position-bias-memory/data/member1/episodes.npz)

Then `python -m worldmodel.memory`.

**Decisions.** D-023.

**What the next person needs.** A query is a single step (contract), so its embedding uses state and action only; a memory's embedding averages the same thing over its window. Episodes shorter than 4 steps give no memory (15 of 144).
