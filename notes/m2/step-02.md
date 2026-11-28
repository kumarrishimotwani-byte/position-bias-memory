# Step 2: latent next-state predictor

**What we are doing.** A small model that predicts a latent of the next state from state, action and any set of memories.

**Why.** It is the reader of the retrieved documents. A memory is useful only if this model can use it.

**What I built.** `worldmodel/predictor.py`: encoder, EMA target encoder, attention over memory transitions with a "no memory" slot, variance term, plot-only decoder, disk cache.

**How to check it.** `python -m worldmodel.predictor` (about 3 minutes on 2 CPU cores).

**Decisions.** D-024.

**What the next person needs.** KNOWN WEAKNESS: see step 8. Free Colab not yet verified.
