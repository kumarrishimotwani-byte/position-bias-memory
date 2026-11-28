from contracts import OracleUtility
from worldmodel.error import prediction_error
from worldmodel.oracle import make_oracle


def test_table_matches_pairs_computed_one_at_a_time(bundle, tmp_path):
    oracle, memset = make_oracle(bundle.memset), bundle.memset
    assert oracle.utility.shape == (len(memset.queries), len(memset.memories))
    for i, j in [(0, 0), (1, 5), (2, 7)]:
        q, m = memset.queries[i], memset.memories[j]
        by_hand = prediction_error(q, [], 1) - prediction_error(q, [m.memory_id], 1)
        assert abs(oracle.utility[i, j] - by_hand) < 1e-4
    oracle.save(tmp_path / "o.npz")
    assert OracleUtility.load(tmp_path / "o.npz").source == "stub"
