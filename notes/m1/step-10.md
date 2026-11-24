# Step 10 · RQ3 sensitivity

**What we are doing.** Compare naive and oracle rankings over retrieval
cutoff, position-examination decay, and terrain regime schedules.

**Why.** A large naive-to-oracle gap under a steep examination curve would
indicate a setting where recovering useful feedback matters. A uniform
examination curve and a static terrain regime provide controls.

**What I built.** The grid, seed pairing, adapter entry point, CSVs, and
sensitivity figure are described in `experiments/rq3/MEMBER1.md`.

**How to check it.** Run the stub sweep twice into separate directories and
compare the per-run and summary CSVs. After the real backend lands, repeat
with the real configuration.

**Verified locally.** The workflow check ran 81 cases with two method
records each. Running it twice produced byte-identical per-run and summary
CSVs. The plot is labeled as stub output.

The same grid also ran through Member 4's `evaluation.rq3_adapter:rq3_backend`
in a combined checkout. Both CSVs matched across two runs and all 162
records were marked as stub data. The real adapter review still needs to
resolve how rover episodes and input provenance are enforced.

**Decisions.** D-012 records the sweep and the provenance check.

**What the next person needs.** Connect the real runner and regenerate the
figure before adding a real RQ3 results paragraph. The workflow-check plot
shows synthetic behavior only.
