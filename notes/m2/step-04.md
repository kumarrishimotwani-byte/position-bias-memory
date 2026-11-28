# Step 4: oracle utility

**What we are doing.** For every (query, memory) pair, how much that memory alone lowers the error.

**Why.** These are the relevance judgments NDCG is scored against.

**Example.** Error 0.50 without a memory and 0.30 with it gives u = +0.20.

**What I built.** `worldmodel/oracle.py`: `make_oracle`, `make_verifier`, sanity report.

**How to check it.** `python -m worldmodel.oracle`.

**Decisions.** D-052.

**What the next person needs.** DO NOT use the real table yet (see step 8). Utilities can be negative; Member 4's NDCG already clips them.

**Published artefact (D-058).** `experiments/rq1/results/oracle_utility.npz` is the real
table for Member 1's seed-7 episodes, with its SHA-256 in
`experiments/rq1/results/MANIFEST.sha256`. Use the committed file rather than rebuilding
it: rebuilds differ between machines. Quote the error table in `oracle_sanity.md` freely;
do not quote the regime split as evidence that memories are regime-specific.
