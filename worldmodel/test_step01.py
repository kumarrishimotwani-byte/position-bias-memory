import numpy as np

from worldmodel.memory import build


def test_memories_follow_the_contract_and_match_their_episode(bundle):
    bundle.memset.validate()
    assert bundle.memset.source == "stub"
    episodes = {e.episode_id: e for e in bundle.splits["memory"]}
    for m in bundle.memset.memories[:20]:
        e, w = episodes[m.episode_id], len(m.window_actions)
        assert np.array_equal(m.window_states, e.states[m.t_start:m.t_start + w + 1])
        assert np.array_equal(m.window_actions, e.actions[m.t_start:m.t_start + w])
        assert abs(np.linalg.norm(m.embedding) - 1) < 1e-5


def test_splits_do_not_share_episodes(bundle):
    ids = [e.episode_id for part in bundle.splits.values() for e in part]
    assert len(ids) == len(set(ids))


def test_same_seed_same_data(cfg, bundle):
    assert np.array_equal(build(cfg).memset.queries[3].embedding,
                          bundle.memset.queries[3].embedding)
