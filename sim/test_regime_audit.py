import numpy as np

from contracts import Episode
from sim.regime_audit import audit_regime_signal


def test_audit_compares_only_matching_observations_on_the_same_terrain():
    def episode(episode_id, regime, terrain, hit, current_hazard=0):
        return Episode(
            episode_id=episode_id, regime_id=regime, terrain_seed=terrain,
            states=np.array([[0, 0, 0, current_hazard], [1, 0, 1, hit]], dtype=np.float32),
            actions=np.array([[1, 0]], dtype=np.float32),
            hazard_hits=np.array([hit], dtype=bool), goal_reached=False, source="real",
        )

    report = audit_regime_signal([
        episode(0, 0, 469, 0),
        episode(1, 1, 469, 1),
        episode(2, 0, 469, 0),
        episode(3, 1, 470, 1),
        episode(4, 1, 469, 1, current_hazard=1),
    ])
    assert report == {
        "transitions": 5,
        "distinct_inputs": 3,
        "inputs_seen_in_multiple_regimes": 1,
        "inputs_with_cross_regime_hazard_changes": 1,
        "transitions_on_those_inputs": 3,
    }
