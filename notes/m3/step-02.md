# Step 2 · Inverted index, BM25, cosine and hybrid retrievers

**What we are doing.** Given the current step, rank all memories and return the best k, in three different ways.

**Why.** These rankings decide which memories get examined, so position bias starts here. The course ideas are the inverted index, BM25 and vector search. In IR terms a memory is a document and the current step is the query.

Example (N = 3, average length 4): for the query "sand haz", a memory "sand haz sand haz" scores 1.99, "sand safe" scores 0.59, and a memory with neither term scores 0.

**What I built.**
- `retrieval/bm25.py`: `InvertedIndex` (term to postings of document and count) with `idf` and `bm25`.
- `retrieval/retrievers.py`: `BM25Retriever`, `CosineRetriever`, `HybridRetriever`, all following `contracts.Retriever`.
- `retrieval/retriever_report.py` and `experiments/rq2/retrievers.yaml`: a wiring check.
- `retrieval/test_retrievers.py`: contract tests, a hand-computed BM25 example, and a check that a very common term never lowers a score.

**How to check it.**

```sh
python -m pytest -q
python -m retrieval.retriever_report --config experiments/rq2/retrievers.yaml
```

**Hand computation for the reviewer.** Documents: D1 "sand haz sand haz", D2 "sand safe", D3 "plain safe plain safe plain safe". N = 3, average length 4, k1 = 1.2, b = 0.75.
IDF(t) = ln(1 + (N − df + 0.5) / (df + 0.5)), so IDF(sand) = ln(1.6) = 0.4700 and IDF(haz) = ln(2.6667) = 0.9808.
D1: factor 4.4 / 3.2 = 1.375, score (0.4700 + 0.9808) × 1.375 = 1.9949.
D2: factor 2.2 / 1.75 = 1.2571, score 0.4700 × 1.2571 = 0.5909.
D3: 0.

**Result on STUB memories and oracle (wiring check, not a finding).** 200 memories, 20 queries, k = 10, seeds 0 to 4. Mean oracle utility of the top 10:

| Ranking | Mean | SD over seeds |
|---|---|---|
| Oracle top 10 (upper reference) | 1.219 | 0.084 |
| Cosine | 1.074 | 0.066 |
| Hybrid, w = 0.5 | 0.760 | 0.087 |
| BM25 | 0.300 | 0.067 |
| All memories (what random gets on average) | 0.325 | 0.050 |

These follow from how the stubs are built: the oracle is made from embedding cosine and regime, and the stub states are unrelated random numbers. BM25 is at about the random level, within one SD of it. None of this says which retriever is better on real memories.

**Why the IDF has a 1 inside the log.** We first used the probabilistic IDF, ln((N − df + 0.5) / (df + 0.5)), which is negative for a term in more than half the memories. With only 24 base symbols that was 66% of query term occurrences: nearly every score was negative, and the top 10 shared 3.4 query terms against 5.6 for an average memory, so BM25 preferred memories that matched less. With ln(1 + …) the top 10 share 8.3. The floored form max(0, …) gave 8.2 in a one-off comparison (not saved as a script), with 42% of scores exactly 0.

**Decisions.** D-022: IDF ln(1 + …), min-max weighted-sum hybrid with w = 0.5, ties by memory ID. Alternatives: the probabilistic IDF with or without a floor, reciprocal rank fusion.

**Effect of indexing merged pieces (D-021).** One matching step contributes its base symbols and each merged piece, so a closer match counts several times, much like n-gram boosting. The pieces also lengthen each memory, which enters BM25 through the length penalty b.

**Limitations.** Scoring is a Python loop over postings, adequate for a few thousand memories. Not run on real memories or on Colab.

**What the next person needs.**
- Member 4 (reviewer): every retriever returns ids best first with non-increasing scores. Cosine scores can be negative.
- Swapping `retriever:` in `experiments/components.yaml` away from the stub failed a shared test at the time of this step. Member 4 changed that test in commit `2bdf37e` to accept any retriever that follows the contract.
