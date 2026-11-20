# Member 4, step 8: method subsection

**What we are doing:** writing the paper's description of how we evaluate,
the Cascade correction, bias injection and the verifier baseline.

**Why:** the four-page paper needs one precise, reproducible paragraph per
method. These notes double as viva material.

**What I built:**
- `paper/member4-evaluation.tex`: the subsection.
- `paper/member4.bib`: NDCG and Kendall τ references.
- `paper/MEMBER4.md`: how to include them.
- It reuses Member 1's cite keys for Cascade, PBM and Memory Reward Inflation.

**How to check it:** read the .tex. Every formula matches the code in
`evaluation/`: the NDCG gain and discount, tau-b, Gini, the Zipf fit, the
Cascade rule E(i+1)=E(i)(1−C(i)), leniency, and the verifier.

**Decisions:** none new; the text follows D-013 to D-018.

**What the next person needs:** the assembler adds `\input{member4-evaluation}`
under Methods and `member4` to the bibliography.
