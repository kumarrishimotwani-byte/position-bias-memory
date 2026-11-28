# Step 1 · State tokenizer

**What we are doing.** Turn the numbers in each memory into discrete tokens, so that BM25 can index them like words.

**Why.** An inverted index and BM25 need terms. The course ideas are byte-pair encoding (merge the most frequent adjacent pair), Zipf's law (frequency of the rank-r token is about C / r^s) and Heaps' law (vocabulary V = K n^β). One feature symbol plays the role of a character, one time step a word, one memory a document, and the current step the query.

Example: if "sand, hazard" is the most frequent adjacent pair, it becomes one symbol, `sand+haz`. A query "sand, hazard, north" then shares `sand`, `haz` and `sand+haz` with a stored "sand, hazard, east".

**What I built.**
- `retrieval/tokenizer.py`: `Quantiser` (numbers to symbols), `learn_bpe` and `apply_bpe`, and `StateTokenizer` with `fit`, `memory_tokens` (BPE segmentation), `memory_terms` and `query_terms` (base symbols plus merged pieces).
- `retrieval/laws.py`: `zipf_fit`, `heaps_fit`, `vocabulary_growth`.
- `retrieval/tokenizer_report.py`: runs both checks from a config and writes a JSON file and a figure.
- `experiments/rq2/tokenizer.yaml`: the settings.
- `retrieval/test_tokenizer.py`: includes a worked BPE example (pair counts 5, then 4).

**How to check it.**

```sh
python -m pytest -q
python -m retrieval.tokenizer_report --config experiments/rq2/tokenizer.yaml
```

Then look at `experiments/rq2/results/stub_tokenizer_laws.png`.

**Result on STUB memories (workflow check, not a finding).** 200 synthetic memories give 3,325 tokens and a token vocabulary of 100. Zipf fit: s = 0.72, R² = 0.91. Heaps fit: β = 0.53, R² = 0.88. The figure shows that neither law holds well: the Zipf curve is much flatter than the fit at low ranks, and vocabulary growth stops completely.

The fits also depend on the merge limit (same memories, seed 0; change `num_merges` to reproduce):

| Merge limit | Merges learned | Tokens | Token vocabulary | Zipf s | Zipf R² | Heaps β | Heaps R² |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 6800 | 24 | 0.07 | 0.40 | 0.24 | 0.61 |
| 25 | 25 | 4980 | 47 | 0.48 | 0.89 | 0.38 | 0.76 |
| 50 | 50 | 4095 | 64 | 0.66 | 0.87 | 0.44 | 0.83 |
| 100 | 100 | 3325 | 100 | 0.72 | 0.91 | 0.53 | 0.88 |
| 200 | 200 | 2643 | 199 | 0.73 | 0.89 | 0.67 | 0.94 |
| 400 | 400 | 2077 | 378 | 0.76 | 0.93 | 0.80 | 0.98 |
| 100000 | 427 | 2023 | 405 | 0.73 | 0.93 | 0.81 | 0.98 |

The stub states are independent random numbers, so the Zipf-like slope after merging comes from how BPE builds tokens, not from any structure in rover behaviour. A high R² here is not evidence for either law. The limit stays at 100, the value chosen before seeing results.

All query terms are found in the memories (1.0). With only 24 base symbols this is expected and says nothing about retrieval quality.

**Decisions.** D-021: merge within a step only, and index base symbols plus merged pieces. Alternatives were merging across steps, rebuilding query history, and tokenising the embedding.

**After review (D-024).** The categorical limit was raised from 8 to 16 distinct values, so the rover's 14 by 10 grid coordinates stay distinct. The stub numbers above are unchanged, because every stub column has more than 16 values. BPE joins only neighbouring columns, in the order s0, s1, …, a0, a1: with the rover columns [x, y, terrain, hazard] and [dx, dy], "terrain + hazard" can become a token but "x + hazard" cannot.

**Limitations.** BM25 over these terms cannot match motion patterns that span several steps. A grid wider than 16 cells would be binned again. Not yet run on real memories, and not run on Colab.

**What the next person needs.**
- Member 2: the tokenizer reads `window_states`, `window_actions`, `Query.state` and `Query.action`. Columns holding categories should keep few distinct values (at most 16 by default) so they are not binned. It never reads `target_next_state`.
- Member 4 (reviewer, after step 2): `StateTokenizer.fit(memset)` is deterministic and uses memories only.
