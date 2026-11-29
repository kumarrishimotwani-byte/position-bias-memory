"""The live demo's simulation: one rover step at a time, computed by the project code.

Nothing is invented here. The map and hazards come from the simulator, memories,
world model and utility from worldmodel/, ranking, exposure and learners from
retrieval/ (one step is retrieval.loop.run_session, the same code the
experiments use), the Cascade learner from evaluation/. Three agents, naive,
PBM and Cascade, learn side by side from their own clicks and share the random
streams.

A "situation" is (cell, move, regime). The learners keep one estimate per
situation and memory, so they improve only where the rover has been before.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from contracts import FeedbackLog, MemorySet, OracleUtility, Query
from contracts.feedback import COLUMNS
from evaluation.cascade import cascade_learner
from evaluation.metrics import gini, ndcg_at_k
from retrieval.exposure import EXPOSURE_MODELS, attractiveness
from retrieval.learners import naive_learner, pbm_learner
from retrieval.loop import (DTYPES, EXPLORE_STREAM, STREAM, _rank_indices, prior_scores,
                            ranking_scores, run_session)
from retrieval.retrievers import CosineRetriever
from sim.episodes import SimulationConfig, generate_episodes
from sim.terrain import MOVES, REGIME_NAMES, TERRAIN_CODES, generate_terrain, hazard_cells, neighbors
from worldmodel.error import decoded_prediction
from worldmodel.memory import build, load_config
from worldmodel.oracle import utility_matrix
from worldmodel.predictor import get_model

LEARNERS = {"naive": naive_learner, "pbm": pbm_learner, "cascade": cascade_learner}
SETTINGS = ROOT / "experiments/rq2/learners_mixed.yaml"  # RQ2's main setting
LIMITS = {"eta": (0.0, 2.0), "explore_prob": (0.0, 0.5)}
MAX_PRACTICE, MAX_ROUTE = 100, 60


class Agent:
    """One learner and everything it has seen."""

    def __init__(self, learner):
        self.learner = learner
        self.rows = {c: [] for c in COLUMNS}
        self.visits: dict[int, int] = {}
        self.counts: np.ndarray | None = None
        self.clicks = 0

    def log(self, browse: str) -> FeedbackLog:
        return FeedbackLog(**{c: (np.concatenate(v) if v else np.empty(0, DTYPES[c])).astype(DTYPES[c])
                              for c, v in self.rows.items()},
                           exposure_model=browse, retriever="cosine", source="real")


class LiveDemo:
    def __init__(self):
        sim = SimulationConfig.from_json(ROOT / "experiments/member1-simulator.json")
        cfg = load_config(str(ROOT / "experiments/rq1/worldmodel.yaml"))
        cfg["cache_dir"] = str(ROOT / cfg["cache_dir"])
        self.bundle = build(cfg, episodes=generate_episodes(sim))
        get_model(self.bundle)  # trains once, then loads from the cache
        self.k, self.seed = cfg["eval"]["k"], self.bundle.seed
        self.terrain = generate_terrain(sim.seed, sim.width, sim.height)
        self.memories = self.bundle.memset.memories
        self.memory_ids = self.bundle.memset.memory_ids()
        self.retriever = CosineRetriever()
        self.retriever.fit(self.bundle.memset)
        loop = yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))["loop"]
        self.ranking = {name: loop[name] for name in ("rule", "n0", "weight", "mix")}
        self.swap_prob, self.min_best = loop["swap_prob"], loop["min_best"]
        self.defaults = {name: float(loop[name]) for name in LIMITS}  # the two sliders
        self.defaults["browse"] = "pbm"  # how the simulated user reads a ranking
        self.regime = 0
        self.settings = dict(self.defaults)
        self.cache: dict = {}  # (x, y, dx, dy, regime) -> situation; survives resets
        self.pos = self.start_cell()
        self.reset()

    # ------------------------------------------------------------ the map
    def passable(self, cell) -> bool:
        x, y = cell
        return (0 <= y < len(self.terrain) and 0 <= x < len(self.terrain[0])
                and self.terrain[y][x] != "rock")

    def start_cell(self):
        """The reachable plain cell nearest the middle of the map."""
        cells = [(x, y) for x in range(len(self.terrain[0])) for y in range(len(self.terrain))
                 if self.terrain[y][x] == "plain"]
        mid = ((len(self.terrain[0]) - 1) / 2, (len(self.terrain) - 1) / 2)
        largest = max(len(self.path(c, None)) for c in cells)
        return min((c for c in cells if len(self.path(c, None)) == largest),
                   key=lambda c: (abs(c[0] - mid[0]) + abs(c[1] - mid[1]), c))

    def path(self, start, goal):
        """Breadth-first search. With goal=None, every reachable cell."""
        parent = {start: None}
        pending = deque([start])
        while pending:
            current = pending.popleft()
            if current == goal:
                cells = [current]
                while parent[cells[-1]] is not None:
                    cells.append(parent[cells[-1]])
                return cells[::-1]
            for near in neighbors(self.terrain, current):
                if near not in parent:
                    parent[near] = current
                    pending.append(near)
        return parent if goal is None else None

    # ------------------------------------------------------------ situations
    def situation(self, cell, move) -> dict:
        key = (*cell, *move, self.regime)
        if key not in self.cache:
            hazards = hazard_cells(self.terrain, self.regime)
            x, y = cell
            nx, ny = x + move[0], y + move[1]
            state, after = (np.asarray((px, py, TERRAIN_CODES[self.terrain[py][px]], (px, py) in hazards),
                                       dtype=np.float32) for px, py in ((x, y), (nx, ny)))
            action = np.asarray(move, dtype=np.float32)
            qid = len(self.cache)
            query = Query(qid, -1, self.regime, 0, state, action,
                          self.bundle.embedder(state, action), after)
            query.bundle = self.bundle
            utility = utility_matrix(self.bundle, [query])
            oracle = OracleUtility(np.asarray([qid]), self.memory_ids, utility,
                                   "error_drop_vs_empty", self.seed, "real")
            one = MemorySet(self.memories, [query], self.bundle.memset.embed_dim, "real")
            self.cache[key] = {
                "id": qid, "query": query, "utility": utility[0],
                "alpha": attractiveness(oracle, "query", self.min_best)[0],
                "prior": prior_scores(self.retriever, one)[0],
                "pred_none": self.predict(query, []),
            }
        return self.cache[key]

    def predict(self, query, ids) -> list[float]:
        xy = decoded_prediction(self.bundle, query, [int(i) for i in ids])[:2]
        return [round(float(xy[0]), 3), round(float(xy[1]), 3)]

    # ------------------------------------------------------------ learning
    def estimates(self, agent: Agent, situations: list[dict]):
        """The agent's ranking scores for some situations, from its own log."""
        prior = np.stack([s["prior"] for s in situations])
        if not agent.rows["round"]:
            return prior, None
        ids = np.arange(len(self.cache))  # every situation the log can mention
        estimate = agent.learner(agent.log(self.settings["browse"]), ids, self.memory_ids)
        pick = [s["id"] for s in situations]
        gamma = getattr(estimate, "gamma", None)
        estimate.values, estimate.counts = estimate.values[pick], estimate.counts[pick]
        if hasattr(estimate, "evidence"):  # else the loop weighs by counts (D-026)
            estimate.evidence = estimate.evidence[pick]
        return ranking_scores(prior, estimate, **self.ranking), gamma

    def visit(self, agent: Agent, situation: dict, scores: np.ndarray) -> list[dict]:
        """Show one ranking to the simulated user and log the feedback."""
        qid = situation["id"]
        r = agent.visits.get(qid, 0)
        agent.visits[qid] = r + 1
        rng = np.random.default_rng([self.seed, STREAM, r, qid])
        extra = np.random.default_rng([self.seed, EXPLORE_STREAM, r, qid])
        order, swapped, examined, click = run_session(
            _rank_indices(self.memory_ids, scores), situation["alpha"], self.k, rng, extra,
            explore_prob=self.settings["explore_prob"], swap_prob=self.swap_prob,
            exposure_model=self.settings["browse"], eta=self.settings["eta"])
        n = len(order)
        for name, value in (("round", np.full(n, r)), ("query_id", np.full(n, qid)),
                            ("rank", np.arange(1, n + 1)), ("memory_id", self.memory_ids[order]),
                            ("examined", examined), ("click", click), ("swapped", swapped)):
            agent.rows[name].append(value)
        agent.counts[order] += 1
        agent.clicks += int(click.sum())
        return [{"id": int(self.memory_ids[j]), "examined": bool(e), "click": bool(c),
                 "swapped": bool(w), "useful": round(float(situation["utility"][j]), 4)}
                for j, e, c, w in zip(order, examined, click, swapped)]

    def quality(self) -> dict:
        """Mean NDCG@k over the route of the ranking each agent holds now (no exploration)."""
        situations = [s for _, s in self.route]

        def mean_ndcg(scores):
            values = [ndcg_at_k(self.memory_ids[_rank_indices(self.memory_ids, row)], s["utility"],
                                self.memory_ids, self.k) for s, row in zip(situations, scores)]
            values = [v for v in values if np.isfinite(v)]
            return round(float(np.mean(values)), 4) if values else None

        if not situations:
            return {"none": None, **{name: None for name in LEARNERS}, "steps": 0, "useful": 0}
        out = {"none": mean_ndcg([s["prior"] for s in situations]), "steps": len(situations),
               # steps where some memory is useful enough ever to be clicked
               "useful": sum(bool(s["alpha"].any()) for s in situations)}
        for name, agent in self.agents.items():
            out[name] = mean_ndcg(self.estimates(agent, situations)[0])
        return out

    def record(self, practice: bool) -> None:
        point = self.quality()
        point["gini"] = {n: round(float(gini(a.counts)), 4) for n, a in self.agents.items()}
        point["practice"] = practice
        self.history.append(point)

    # ------------------------------------------------------------ commands
    def reset(self) -> None:
        self.agents = {name: Agent(learner) for name, learner in LEARNERS.items()}
        for agent in self.agents.values():
            agent.counts = np.zeros(len(self.memory_ids), dtype=np.int64)
        self.new_route()

    def new_route(self, signature=None) -> None:
        self.route: list = []  # [((cell, move), situation)]
        self.signature = signature
        self.history: list = []

    def set_regime(self, regime: int) -> None:
        if not 0 <= regime < len(REGIME_NAMES):
            raise ValueError("unknown weather")
        self.regime = regime
        self.new_route()

    def set_settings(self, **values) -> None:
        new = dict(self.settings)
        for name, value in values.items():
            if name == "browse":
                if value not in EXPOSURE_MODELS:
                    raise ValueError(f"browse must be one of {EXPOSURE_MODELS}")
                new[name] = value
                continue
            low, high = LIMITS[name]
            if not low <= float(value) <= high:
                raise ValueError(f"{name} must lie between {low} and {high}")
            new[name] = float(value)
        changed = any(new[name] != self.settings[name] for name in ("eta", "browse"))
        self.settings = new
        if changed:  # clicks gathered under another way of browsing would be mixed in
            self.reset()

    def plan(self, goal) -> list[list[int]]:
        """Moves from the rover to goal. The same route again keeps its chart."""
        goal = (int(goal[0]), int(goal[1]))
        if not self.passable(goal):
            raise ValueError("The rover cannot drive onto a rock.")
        if goal == self.pos:
            raise ValueError("The rover is already there.")
        cells = self.path(self.pos, goal)
        if cells is None:
            raise ValueError("Rocks cut that cell off.")
        moves = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(cells, cells[1:])]
        signature = (self.regime, self.pos, tuple(moves))
        if signature != self.signature:
            self.new_route(signature)
            self.route = [((a, m), self.situation(a, m)) for a, m in zip(cells, moves)]
        return [list(m) for m in moves]

    def step(self, move) -> dict:
        move = (int(move[0]), int(move[1]))
        target = (self.pos[0] + move[0], self.pos[1] + move[1])
        if move not in MOVES or not self.passable(target):
            raise ValueError("The rover cannot move that way.")
        here = (self.pos, move)
        situation = self.situation(self.pos, move)
        if here not in [h for h, _ in self.route]:  # steering off the planned route
            if self.signature is not None or len(self.route) >= MAX_ROUTE:
                self.new_route()
            self.route.append((here, situation))
        rounds, ids = {}, set()
        for name, agent in self.agents.items():
            scores, gamma = self.estimates(agent, [situation])
            shown = self.visit(agent, situation, scores[0])
            ids.update(s["id"] for s in shown)
            rounds[name] = self.round_view(agent, situation, shown, gamma)
        start, self.pos = self.pos, target
        self.record(practice=False)
        return self.reply(ids, situation, rounds, start=list(start), to=list(target),
                          hit=target in hazard_cells(self.terrain, self.regime),
                          visits=self.agents["naive"].visits[situation["id"]])

    def practise(self, rounds: int) -> dict:
        """Show every situation of the route `rounds` more times, then go back to its start."""
        if not self.route:
            raise ValueError("Drive somewhere first, then practise that route.")
        if not 1 <= rounds <= MAX_PRACTICE:
            raise ValueError(f"rounds must lie between 1 and {MAX_PRACTICE}")
        situations = [s for _, s in self.route]
        if not self.history:
            self.record(practice=False)
        for _ in range(rounds):
            for agent in self.agents.values():
                # as in run_loop: one estimate per round, then every query is shown
                scores = self.estimates(agent, situations)[0]
                for situation, row in zip(situations, scores):
                    self.visit(agent, situation, row)
            self.record(practice=True)
        self.pos = self.route[0][0][0]
        return {**self.preview(), "moves": [list(m) for (_, m), _ in self.route]}

    def preview(self) -> dict:
        """What each agent would show now at the start of the route. Nothing is logged."""
        situation = self.route[0][1] if self.route else None
        rounds, ids = {}, set()
        if situation is not None:
            for name, agent in self.agents.items():
                scores, gamma = self.estimates(agent, [situation])
                order = _rank_indices(self.memory_ids, scores[0])[:self.k]
                shown = [{"id": int(self.memory_ids[j]), "examined": False, "click": False,
                          "swapped": False, "preview": True,
                          "useful": round(float(situation["utility"][j]), 4)} for j in order]
                ids.update(s["id"] for s in shown)
                rounds[name] = self.round_view(agent, situation, shown, gamma)
        return self.reply(ids, situation, rounds, start=list(self.pos))

    def round_view(self, agent, situation, shown, gamma) -> dict:
        return {"shown": shown, "clicks": agent.clicks,
                "pred": self.predict(situation["query"], [s["id"] for s in shown]),
                "gamma": None if gamma is None else [round(float(g), 3) for g in gamma[:self.k]]}

    def reply(self, ids, situation, rounds, **extra) -> dict:
        memories = {}
        for i in sorted(ids):
            m = self.bundle.memset.get_memory(i)
            memories[i] = {"at": [float(v) for v in m.window_states[0][:2]], "drive": int(m.episode_id),
                           "regime": REGIME_NAMES[m.regime_id]}
        return {"rounds": rounds, "memories": memories, "history": self.history,
                "predNone": situation["pred_none"] if situation else None, **extra}

    def state(self) -> dict:
        return {"k": self.k, "terrain": [list(row) for row in self.terrain], "pos": list(self.pos),
                "regime": self.regime, "regimes": list(REGIME_NAMES), "settings": self.settings,
                "hazards": [sorted([list(c) for c in hazard_cells(self.terrain, r)])
                            for r in range(len(REGIME_NAMES))]}
