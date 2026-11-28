# Step 8 · Method subsection and figure

**What we are doing.** Writing the paper's description of retrieval, exposure and PBM correction, with one figure.

**Why.** It explains the method: how memories are tokenised and ranked, how position bias is simulated, and how the correction removes it. Example from the figure: B (true value 0.60) at rank 2 gets a click-through rate of 0.30, below A (0.45) at rank 1; dividing by γ = 0.5 restores 0.60.

**What I built.**
- `paper/member3-retrieval.tex`: the subsection, with three equations.
- `retrieval/method_figure.py`: draws `paper/member3-retrieval.pdf` and `.png`.
- `paper/member3.bib` and `paper/MEMBER3.md` (assembly notes and open items).
- `retrieval/test_method_figure.py`.

**How to check it.** `python -m retrieval.method_figure`, then read the section against `retrieval/`. To compile, `\input{member3-retrieval}` in a two-column document with `amsmath`, `graphicx` and both bibliography files.

**Checked.** Compiled once with pdflatex and bibtex in a temporary two-column article (10 pt, 2 cm margins) with no errors, undefined references or overfull boxes. Text and figure take about one page there. Not compiled in the team template, which does not exist yet.

**Decisions.** The figure's right panel uses hand-chosen numbers and says so in its caption, so that no stub result appears in the paper. No new `DECISIONS.md` entry: the section describes D-021, D-022, D-025, D-030, D-032 and D-033.

**What the next person needs.** The ranking rule and the threshold τ are not yet agreed (see `paper/MEMBER3.md`). Check the three new bibliography entries against the publishers. The paper is four pages, so this section may need shortening.
