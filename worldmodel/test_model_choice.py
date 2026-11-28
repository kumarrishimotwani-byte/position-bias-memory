from worldmodel.model_choice import decide


def test_rule_needs_every_seed_positive_and_a_higher_mean():
    assert decide([0.0, 0.0, 0.0], [0.01, 0.02, 0.03])
    assert not decide([0.0, 0.0, 0.0], [0.05, 0.05, -0.001])
    assert not decide([0.1, 0.1, 0.1], [0.01, 0.02, 0.03])
