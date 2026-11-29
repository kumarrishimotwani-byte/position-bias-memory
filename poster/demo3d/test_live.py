"""Checks for the live demo's simulation (needs PyTorch; trains the model once)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import LiveDemo  # noqa: E402


@pytest.fixture(scope="module")
def shared():
    return LiveDemo()


@pytest.fixture
def demo(shared):
    shared.regime = 0
    shared.settings = dict(shared.defaults)
    shared.pos = shared.start_cell()
    shared.reset()
    return shared


def far_goal(demo):
    return max(demo.path(demo.pos, None), key=lambda c: (len(demo.path(demo.pos, c)), c))


def drive(demo, goal):
    return [demo.step(move) for move in demo.plan(goal)]


def test_route_stays_off_rocks_and_ends_at_the_goal(demo):
    goal = far_goal(demo)
    replies = drive(demo, goal)
    assert demo.pos == goal
    assert all(demo.passable(tuple(r["to"])) for r in replies)
    json.dumps(replies[-1], allow_nan=False)  # what the page receives


def test_each_step_logs_one_valid_ranking_per_agent(demo):
    replies = drive(demo, far_goal(demo))
    for agent in demo.agents.values():
        log = agent.log("pbm")
        log.validate()
        assert len(log) == len(replies) * demo.k
        assert not np.any(log.click[~log.examined])  # no click without examination
    shown = replies[0]["rounds"]["pbm"]["shown"]
    assert len({s["id"] for s in shown}) == demo.k


def test_all_agents_start_from_the_retriever_ranking(demo):
    rounds = drive(demo, far_goal(demo))[0]["rounds"]
    assert set(rounds) == {"naive", "pbm", "cascade"}
    assert rounds["naive"]["shown"] == rounds["pbm"]["shown"] == rounds["cascade"]["shown"]


def test_cascade_browsing_stops_at_the_first_click(demo):
    drive(demo, far_goal(demo))
    demo.set_settings(browse="cascade")
    assert not demo.agents["cascade"].rows["round"]  # a new way of reading resets learning
    drive(demo, far_goal(demo))
    demo.practise(3)
    log = demo.agents["cascade"].log("cascade")
    log.validate()
    for r, q in {(int(r), int(q)) for r, q in zip(log.round, log.query_id)}:
        rows = np.flatnonzero((log.round == r) & (log.query_id == q))
        rows = rows[np.argsort(log.rank[rows])]
        clicked = np.flatnonzero(log.click[rows])
        read = clicked[0] + 1 if len(clicked) else len(rows)
        assert log.examined[rows].tolist() == [True] * read + [False] * (len(rows) - read)


def test_saved_results_cover_every_setting():
    from results import METHODS, load_results

    rows = load_results()
    assert len(rows) == 6 and all(set(r["values"]) == set(METHODS) for r in rows)


def test_practice_adds_evidence_and_returns_to_the_start(demo):
    start = demo.pos
    steps = len(drive(demo, far_goal(demo)))
    reply = demo.practise(5)
    assert demo.pos == start and len(reply["moves"]) == steps
    assert len(demo.agents["pbm"].log("pbm")) == 6 * steps * demo.k
    assert sum(point["practice"] for point in demo.history) == 5
    assert all(s["preview"] and not s["click"] for s in reply["rounds"]["pbm"]["shown"])
    json.dumps(reply, allow_nan=False)


def test_same_commands_give_the_same_results(demo):
    goal, start = far_goal(demo), demo.pos
    first = [r["rounds"] for r in drive(demo, goal)]
    demo.pos = start
    demo.reset()
    assert [r["rounds"] for r in drive(demo, goal)] == first


def test_bad_commands_are_refused(demo):
    rock = next((x, y) for y, row in enumerate(demo.terrain)
                for x, tile in enumerate(row) if tile == "rock")
    for call in (lambda: demo.plan(rock), lambda: demo.plan(demo.pos), lambda: demo.step((5, 5)),
                 lambda: demo.practise(3), lambda: demo.set_regime(9),
                 lambda: demo.set_settings(eta=99),
                 lambda: demo.set_settings(browse="sideways")):
        with pytest.raises(ValueError):
            call()


def test_changing_the_bias_resets_learning_but_exploration_does_not(demo):
    drive(demo, far_goal(demo))
    demo.set_settings(explore_prob=0.3)
    assert demo.agents["naive"].rows["round"]
    demo.set_settings(eta=1.5)
    assert not demo.agents["naive"].rows["round"]
