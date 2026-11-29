# Member 3 paper section

Inside the team's Methods section:

```tex
\input{member3-retrieval}
```

- Packages: `amsmath`, `graphicx`.
- Figure: `member3-retrieval.pdf`, drawn by `python -m retrieval.method_figure`.
  It is a two-column `figure*`.
- Cite keys from `member1.bib` (Member 1's file): `craswell2008position`,
  `joachims2017unbiased`, `ovaisi2020selection`.
- Cite keys from `member3.bib`: `sennrich2016neural`,
  `robertson2009probabilistic`, `richardson2007predicting`. Add `member3` to the
  bibliography list. Authors, venue, year and page ranges were checked on
  2026-11-29 against the ACL Anthology, the publisher and DBLP listings.

## Before submission

| Item | Status |
|---|---|
| Ranking rules | The method section names "mixed" and "blend"; RQ1 uses blend, RQ2 reports both |
| Usefulness threshold τ (D-033) | 0.02 in RQ1 and RQ2 (stated in the section); code default 0 |
| Symbol `u(q,m)` | Matches the Member 2 and Member 4 sections |
| Naive / PBM / γ estimator descriptions | Match `retrieval/learners.py` |
| Results | RQ2 is in `member3-rq2.tex` (D-037); Member 2 agreed to the saved inputs (comment on PR #28); awaiting the recorded review |
| PageRank retriever (step 3) | Left out for space; no research question uses it |

The section also overlaps Member 4's, which states the PBM estimate in one line.
Keep the definition here and let theirs refer to Section `sec:retrieval`.

## RQ2 results

```tex
\input{member3-rq2}
```

- Packages: add `booktabs`.
- Figure: the section includes `member3-rq2.png` (corrections only, two-column
  `figure*`). The poster can use `experiments/rq2/results/rq2_real.png`, which
  also shows no learning and FAR-lite. Redraw both without rerunning:
  `python -m retrieval.rq2 --config experiments/rq2/rq2_real.yaml --replot --paper-figure paper/member3-rq2.png`
