from worldmodel.integrate import check_episodes
from worldmodel.memory import read_episodes


def test_good_and_bad_episodes(cfg):
    episodes = read_episodes(cfg)
    assert check_episodes(episodes, cfg["memory"]["window"])[0] == []
    episodes[0].states = episodes[0].states[:-1]
    assert check_episodes(episodes, cfg["memory"]["window"])[0]
