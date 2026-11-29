# Step 11 · Paper, poster and demo rehearsal (Member 3's share; team part open)

**What we are doing.** Making retrieval, exposure and RQ2 ready for the paper, poster and live demo, and trying them alongside the other members' parts.

**Why.** It is where the work is presented. Example: a visitor should see one grey cell in the ranking panel and understand that its memory could not earn credit.

**What I built.** `poster/member3-panel.md` (poster text, demo cues, likely questions). Small consistency fixes in my two paper sections and `paper/member3.bib`.

## Trial assembly of the paper (scratch folder, not committed)
All section files on `main` plus Member 4's method section from `m4/step-09-integration`, in a two-column 10 pt article with 2 cm margins (the team template does not exist).

- Compiles with pdflatex and bibtex: no errors, undefined references or duplicate labels; one box 4.5 pt too wide.
- **6 pages; references start on page 5**, for a 4-page paper. Words per file: RQ1 620, my method 552, my RQ2 509, evaluation 411, world model 254, simulator 201, introduction 189, related work 159.
- Still missing: abstract, RQ3 results, RQ4 results, discussion or conclusion. Adding them makes it longer.
- Fixed here: RQ2 spoke of a "second ranking rule" that no section defined. The method section now names the mixed and blend rules and the threshold.
- For the team: RQ1 uses data seeds 7 to 9 and the blend rule; RQ2 uses seeds 10 to 19 and reports both rules. Say so once in the paper.

## Demo rehearsal (scratch copy)
`main`, Member 1's `demo/` from the draft branch `m1/step-10-rq3`, and Member 4's `evaluation/panel.py` from an unmerged branch. Windows laptop; not Colab. Drive 5, 22 steps.

| | Replay as written | Same, with per-query clicks |
|---|---|---|
| Clicks in the feedback log (of 2,420 rows) | 32 | 359 |
| Clicks on screen over the whole replay | 2 | 17 |

- All three panels render; the ranking panel shows real memories. Building takes about 84 s the first time (world model training), drawing about 9 s. Export the HTML before the poster session.
- **As written, a visitor will almost never see a click:** `demo/team_replay.py` passes `alpha_scale="table"`, the first formula, which my D-033 replaced. Passing `alpha_scale="query", min_best=0.02` fixes it. The file is Member 1's; not changed.
- The replay also uses `rule="blend"`, no exploration and the naive learner. RQ2's main setting is the mixed rule with exploration, and the poster story is the correction: consider `retrieval.learners:pbm_learner`.
- The replay was tested by overriding the loop call in the scratch copy, not by editing the file.

## References
The BPE, BM25 and click-prediction entries match the ACL Anthology, publisher and DBLP listings for authors, venue, year and pages.

## Still open
- Team: final paper in the real template, cut to 4 pages; poster layout; joint rehearsal.
- Mine: shorten my sections (postponed by choice).

## Colab run
`retrieval/member3_colab.ipynb` clones the repository and runs my code (upload it
to Colab, or open it from GitHub; then Runtime, Run all). Run on 2026-11-29 on
`main` at `6ef2171`: Python 3.13.18, Linux, 2 CPUs, numpy 2.4.6, torch
2.14.1+cpu. **13 of 13 checks passed.**

| Check | Seconds |
|---|---|
| clone, install requirements | 2, 2 |
| tests | 89 |
| generate episodes | under 1 |
| step 1 tokenizer, step 2 retrievers, step 3 PageRank | 2, 6, 6 |
| steps 4-5 loop | 1 |
| learners: blend, additive, mixed | 14, 14, 13 |
| step 9 integration | 670 |
| RQ2 input checksums | under 1 |

- Steps 1-7 use stubs: they show the code runs, and are not results.
- **Not run on Colab:** the full RQ2 rerun and the rebuild of a seed's inputs (both
  optional, off by default), and the 3D demo.
- The run used `main`, so it does not cover the `run_session` change in
  `retrieval/loop.py` from this step.
- On the Windows laptop the full RQ2 rerun from the notebook (4 workers, about 11
  minutes) matched every committed mean and verdict. With one worker per CPU (16)
  it ran out of memory, so the notebook uses at most 4.

## 3D demo (added later the same day)
`poster/demo3d/`: a live 3D demo and a replay; see its README and D-060.
Check: `python poster/demo3d/live.py`, click a tile, press "Practise route x50".
Tested in headless Chrome and from the zip in a fresh Python environment on this
laptop; not yet on a real second computer or the presentation screen.

**Decisions.** D-060. **What the next person needs.** The two demo points above (Member 1).
