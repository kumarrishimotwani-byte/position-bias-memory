from worldmodel.memory import phases_of


def test_a_returning_regime_is_a_new_phase():
    class E:
        def __init__(self, i, r):
            self.episode_id, self.regime_id = i, r

    _, regimes = phases_of([E(i, r) for i, r in enumerate([0, 0, 1, 2, 2, 0])])
    assert regimes == [0, 1, 2, 0]
