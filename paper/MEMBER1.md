# Member 1 paper sections

From a main TeX file in `paper/`, use these inputs in the team's paper structure.

```tex
\input{member1-introduction}
\input{member1-related-work}

\section{Methods}
\input{member1-simulator}
% Insert the remaining methods and results sections here.
\input{member1-rq3}
```

Include `member1` in the shared bibliography list, or merge the entries from `member1.bib` into the team's bibliography. Use the bibliography style chosen for the paper. Quote any RQ results only once the experiment is run and verified with the team components.

Place `member1-rq3` under Results. Its figure uses `graphicx` and assumes
the main TeX file is in `paper/`.

The related-work section prioritizes the methods and the closest comparisons for the four-page limit. The remaining proposal readings provide useful context for editing or answering poster questions.

| Reading | Connection to this project |
| --- | --- |
| [MemRetriever](https://arxiv.org/abs/2609.11951) | Learns to search, reflect, and retrieve across long-term memories. |
| [How Memory Management Impacts LLM Agents](https://arxiv.org/abs/2505.16067) | Studies when agents follow retrieved experiences and how that affects longer-term behavior. |
| [Do RAG Systems Really Suffer From Positional Bias?](https://arxiv.org/abs/2505.15561) | Studies how the placement of retrieved passages within a prompt affects model behavior. Our rank variable governs whether a memory is examined. |
| [Generalizable Episodic Memory for Deep Reinforcement Learning](https://proceedings.mlr.press/v139/hu21d.html) | Uses state-action values from past trajectories for planning in reinforcement learning. |
