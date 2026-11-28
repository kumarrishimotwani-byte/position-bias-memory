# Paste each entry at the BOTTOM of DECISIONS.md before the commit that cites it.

### D-050: Memory and query construction
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: The Memory and Query contracts leave the window size, splits and embedding open.
- Decision: Windows of 4 steps, stride 2. A fixed seeded embedding of (state, action), averaged over a memory's steps. Disjoint episode splits inside every phase: predictor 50%, memory 25%, queries 15%, FAR training 10%.
- Alternatives: Learned embeddings; padding short episodes.
- Impact: worldmodel/memory.py; Members 3 and 4.
- Commit:

### D-051: Predictor design
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: The predictor must accept any number of memories, including none.
- Decision: Attention over memory transitions with a null slot, EMA target, variance term. Training contexts come from drives close in time and at random; regime labels are not read. Order inside top-k has no effect.
- Alternatives: Position-weighted context.
- Impact: prediction_error, oracle.
- Commit:

### D-052: Oracle utility
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: D-006 names error_drop_vs_empty.
- Decision: u(q,m) = latent MSE with no memory minus latent MSE with only m. Negative values kept. Useful means u > 0.02.
- Alternatives: Marginal utility over random contexts.
- Impact: Members 3 and 4.
- Commit:

### D-053: FAR-lite training
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: FAR-lite must not train on evaluation judgments.
- Decision: Two-tower retriever, listwise loss, separate far_train queries, utility observed for all memories (cosine_top_n available).
- Alternatives: Utility only for retrieved candidates.
- Impact: RQ2; Member 3.
- Commit:

### D-054: RQ1 protocol on a mock loop
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: Member 3's loop does not exist yet.
- Decision: Memories accumulate phase by phase; PBM with eta = 1; naive value = clicks / times shown added to cosine. Outputs labelled stub.
- Alternatives: Wait for Member 3.
- Impact: Replace before any result.
- Commit:

### D-055: Oracle table not published yet
- Date: 2026-11-28
- By: Member 2 and agent
- Status: Proposed
- Context: On real episodes the predictor does not use memories in a regime-specific way (notes/m2/step-08.md).
- Decision: Do not hand the real table to Members 3 and 4 until fixed; they keep the stubs.
- Alternatives: Publish with caveats.
- Impact: Members 1, 3, 4. Needs team input.
- Commit:
