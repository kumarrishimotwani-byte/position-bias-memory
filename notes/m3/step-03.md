# Step 3 (stretch) · Personalised PageRank graph retriever

**What we are doing.** Link similar memories into a graph and rank them by how often a random walker, restarting at memories that match the query, visits each one.

**Why.** The other retrievers score each memory on its own. A graph can also surface a memory that matching memories point to. The course ideas are PageRank, damping, personalisation and sink nodes: r = d (Pᵀr + s v) + (1 − d) v, where s is the score on sinks.

Example: links A → B → C (a sink) and an isolated D, with jumps only to A and d = 0.85, give A = 0.389, B = 0.330, C = 0.281, D = 0.

**What I built.**
- `retrieval/pagerank.py`: `personalised_pagerank` (power iteration with sink handling) and `PageRankRetriever`, following `contracts.Retriever`.
- `retrieval/retriever_report.py`: with a `pagerank` section in the config, it adds this retriever and some graph and exposure counts.
- `experiments/rq2/pagerank.yaml` and `retrieval/test_pagerank.py` (hand example, a direct linear solve as a second check, contract tests).

**How to check it.**

```sh
python -m pytest -q
python -m retrieval.retriever_report --config experiments/rq2/pagerank.yaml
```

**Result on STUB memories and oracle (wiring check, not a finding).** 200 memories, 20 queries, k = 10, means over seeds 0 to 4.

| Retriever | Mean oracle utility of top 10 | Share of memories in at least one top 10 |
|---|---|---|
| Cosine | 1.074 | 0.56 |
| PageRank | 1.012 | 0.38 |
| Hybrid | 0.760 | 0.64 |
| BM25 | 0.300 | 0.65 |

- PageRank shares 69% of its top 10 with cosine. Both use the same embeddings.
- Its utility is close to cosine's (SDs 0.076 and 0.066). The stub oracle is built from embeddings.
- It spreads the top 10 over fewer memories: 38% against 56% for cosine. Well-linked memories appear for many queries, which concentrates exposure before any feedback is involved.
- No memory was a sink; on average 3 of 200 had no incoming link.

**Decisions.** D-023: 10 nearest neighbours with positive cosine, uniform link choice, 10 weighted seeds, d = 0.85, sink score sent to the seeds. Not tuned. Alternatives: skipping the step, temporal or token-based edges, other seeds, weighted edges.

**Limitations.** The graph compares every pair of memories (n × n), which is fine for thousands of memories but not far beyond. Temporal links were not tried. Not run on real memories or on Colab.

**What the next person needs.** No research question depends on this retriever. If it is used in a feedback experiment, its concentration of exposure would mix with position bias, so report it separately.
