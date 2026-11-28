"""Step 6: FAR-lite (Retriever contract): learns to rank from predictive utility,
with no bias correction. Trained on the far_train queries, never on evaluation ones."""
from __future__ import annotations

import numpy as np
import torch

from contracts import EstimatedUtility, MemorySet, Query, Ranking
from evaluation.metrics import ndcg_at_k
from worldmodel.error import cosine_ids, prediction_error
from worldmodel.memory import build, cli_config
from worldmodel.oracle import make_oracle, output_path, utility_matrix
from worldmodel.predictor import get_model, mlp


class FarLiteRetriever:
    name = "far_lite"

    def fit(self, memories: MemorySet) -> None:
        bundle = memories.bundle
        c, model = bundle.cfg["far"], get_model(bundle)
        torch.manual_seed(bundle.seed)
        rng = np.random.default_rng([bundle.seed, 26])
        self.model = model
        self.ids = memories.memory_ids()
        # labels: measured utility of each memory for the training queries
        util = torch.from_numpy(utility_matrix(bundle, bundle.far_queries))
        Q = torch.stack([self._query_x(q) for q in bundle.far_queries])
        M = torch.stack([self._memory_x(m) for m in memories.memories])
        seen = torch.ones_like(util, dtype=torch.bool)
        if c["candidate_mode"] == "cosine_top_n":  # utility known only for cosine's candidates
            qe = np.stack([q.embedding for q in bundle.far_queries])
            top = np.argsort(-(qe @ memories.memory_embeddings().T), 1)[:, :c["cosine_top_n"]]
            seen = torch.zeros_like(seen).scatter_(1, torch.from_numpy(top), True)
        target = torch.softmax((util / c["temperature"]).masked_fill(~seen, -1e9), 1)
        self.q_tower = mlp(Q.shape[1], c["hidden"], c["out_dim"])
        m_tower = mlp(M.shape[1], c["hidden"], c["out_dim"])
        opt = torch.optim.Adam([*self.q_tower.parameters(), *m_tower.parameters()],
                               lr=c["lr"], weight_decay=1e-4)
        for _ in range(c["steps"]):
            i = torch.from_numpy(rng.integers(0, len(Q), c["batch"]))
            scores = self.q_tower(Q[i]) @ m_tower(M).T
            logp = torch.log_softmax(scores.masked_fill(~seen[i], -1e9), 1)
            loss = -(target[i] * logp).sum(1).mean()  # listwise (softmax) ranking loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            self.index = m_tower(M)

    def _query_x(self, q: Query) -> torch.Tensor:
        s = self.model.norm(torch.from_numpy(np.asarray(q.state, np.float32)))
        return torch.cat([s, torch.from_numpy(np.asarray(q.action, np.float32))])

    def _memory_x(self, m) -> torch.Tensor:
        s = self.model.norm(torch.from_numpy(np.asarray(m.window_states, np.float32)))
        a = torch.from_numpy(np.asarray(m.window_actions, np.float32))
        return torch.cat([s.flatten(), a.flatten()])

    @torch.no_grad()
    def score_all(self, query: Query) -> np.ndarray:
        return (self.index @ self.q_tower(self._query_x(query))).numpy().astype(float)

    def retrieve(self, query: Query, k: int) -> Ranking:
        scores = self.score_all(query)
        order = np.lexsort((self.ids, -scores))[:k]
        return Ranking(query.query_id, self.ids[order], scores[order], self.name)


def far_estimate(retriever: FarLiteRetriever, memset: MemorySet) -> EstimatedUtility:
    """FAR-lite scores on the oracle's grid (contract 6). They are ranking scores,
    not utilities, and no impressions are involved, so counts are 0."""
    values = np.stack([retriever.score_all(q) for q in memset.queries])
    return EstimatedUtility("far_lite", memset.query_ids(), memset.memory_ids(), values,
                            np.zeros(values.shape, dtype=int), source=memset.source)


def evaluate(bundle, retriever, oracle) -> dict:
    k = bundle.cfg["eval"]["k"]
    rng = np.random.default_rng([bundle.seed, 27])
    memories = bundle.memset.memories
    methods = {
        "random": lambda q: rng.permutation(oracle.memory_ids),
        "cosine": lambda q: cosine_ids(q, memories),
        "far_lite": lambda q: retriever.retrieve(q, len(memories)).memory_ids,
        "oracle": lambda q: oracle.ideal_ranking(q.query_id),
    }
    out = {}
    for name, rank in methods.items():
        ndcg, err = [], []
        for q in bundle.memset.queries:
            ids = np.asarray(rank(q))
            ndcg.append(ndcg_at_k(ids, oracle.row(q.query_id), oracle.memory_ids, k))
            err.append(prediction_error(q, ids, k))
        out[name] = (float(np.nanmean(ndcg)), float(np.mean(err)))
    return out


def main() -> None:
    cfg = cli_config()
    b = build(cfg)
    oracle = make_oracle(b.memset, b.seed)
    retriever = FarLiteRetriever()
    retriever.fit(b.memset)
    results = evaluate(b, retriever, oracle)
    k = cfg["eval"]["k"]
    lines = [f"# FAR-lite on held-out queries (source: {oracle.source}, seed {b.seed})", "",
             f"candidate_mode = {cfg['far']['candidate_mode']}", "",
             f"| ranking | NDCG@{k} | mean latent error |", "|---|---|---|"]
    lines += [f"| {n} | {v[0]:.3f} | {v[1]:.4f} |" for n, v in results.items()]
    report = "\n".join(lines) + "\n"
    with open(output_path(cfg, oracle.source, "far_lite.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
