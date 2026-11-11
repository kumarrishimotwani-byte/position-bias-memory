# position-bias-memory

CS F469 project: position bias in retrieval-augmented world-model memory.
Can click-model debiasing (PBM, Cascade) recover the true value of memories
when a world model learns only from the memories it retrieved?

## Quick start (laptop or free Colab)

    git clone <repo-url> && cd position-bias-memory
    pip install -r requirements.txt
    python -m pytest -q          # every stub must pass

`main` always runs on the stubs.

## Who owns what

| Folder | Owner | Contents |
|--------|-------|----------|
| sim/ | Member 1 | terrain, regimes, rover, episodes, task scorer |
| worldmodel/ | Member 2 | memory store, predictor, oracle utility, FAR-lite |
| retrieval/ | Member 3 | tokenizer, retrievers, exposure model, loop, PBM learner |
| evaluation/ | Member 4 | metrics, Cascade, bias injection, experiment runner |
| demo/ | Member 1 (shell); each member adds a panel | poster demo |
| contracts/ | everyone, via DECISIONS.md | the seven frozen interfaces |
| stubs/ | Member 4 (step 1), then via DECISIONS.md | mock components |

## The seven contracts (contracts/)

| # | Contract | File | Producer -> consumer |
|---|----------|------|----------------------|
| 1 | Episode | episode.py | Member 1 -> Member 2 |
| 2 | Memory and query | memory.py | Member 2 -> Members 3, 4 |
| 3 | Oracle utility | oracle.py | Member 2 -> Members 3, 4 |
| 4 | Retriever | retriever.py | Members 3, 2 -> Members 3, 4 |
| 5 | Feedback log | feedback.py | Member 3 -> Member 4 |
| 6 | Estimated utility | estimated_utility.py | Members 2, 3, 4 -> Member 4 |
| 7 | Metrics | metrics.py | Member 4 -> everyone |

## Stubs (stubs/)

| Stub | Stands in for |
|------|---------------|
| toy_episodes.py | Member 1's episodes |
| scorer_random.py | Member 1's task-success scorer |
| synthetic_memories.py | Member 2's memories and queries |
| synthetic_oracle.py | Member 2's oracle table |
| prediction_error.py | Member 2's prediction_error(query, ranking, k) |
| retriever_random.py | any retriever |
| synthetic_feedback.py | Member 3's feedback loop (PBM or Cascade) |
| metrics.py | Member 4's metrics library |
| panel_*.py | the three demo panels |

To swap a stub for the real component, change one line in
`experiments/components.yaml` and rerun `python -m pytest -q`.

## Rules

Read AGENTS.md and DECISIONS.md before any work. Branches look like
`m4/step-02-metrics`; commits look like `[evaluation] step 2: NDCG and Kendall tau`.
