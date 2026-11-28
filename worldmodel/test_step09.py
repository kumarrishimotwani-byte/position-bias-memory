import numpy as np

from worldmodel.rq1 import MockLoop


def test_feedback_only_where_examined(cfg):
    loop = MockLoop(np.arange(10), cfg, seed=0)
    for r in range(50):
        loop.feedback(r, 0, np.arange(10), np.ones(10))
    log = loop.log()  # validate() rejects a click on an unexamined memory
    k = cfg["rq1"]["k"]
    assert loop.clicks[0] == 50 and 0 < loop.clicks[k - 1] < 50
    assert log.rank.max() == k and loop.clicks[k:].sum() == 0
