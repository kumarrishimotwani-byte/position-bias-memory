"""Member 4 step 10: RQ4 damage rows carry the provenance of both sides."""
from contracts import MetricsRecord
from evaluation.rq4 import damage_table


def _rec(method, cond, value, source, seed=0):
    return MetricsRecord(method, 9, 5, {"ndcg@k": value}, f"rq4:{cond}", seed, source)


def test_damage_row_is_stub_if_either_side_is_stub():
    """PR #9 review: a real record first must not make a stub row look real."""
    records = [_rec("oracle", "no_bias", 1.0, "real"), _rec("oracle", "both", 1.0, "real"),
               _rec("naive", "no_bias", 0.8, "real"), _rec("naive", "both", 0.6, "stub")]
    rows = {(r["condition"], r["method"]): r for r in damage_table(records)}
    assert rows[("both", "oracle")]["source"] == "real"
    assert rows[("both", "naive")]["source"] == "stub"     # condition side is stub
    assert rows[("no_bias", "naive")]["source"] == "real"
    assert abs(rows[("both", "naive")]["damage_mean"] - 0.2) < 1e-12
