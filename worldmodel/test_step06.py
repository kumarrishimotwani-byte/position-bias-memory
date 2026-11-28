from contracts import Retriever
from worldmodel.far_lite import FarLiteRetriever, far_estimate


def test_far_lite_obeys_the_retriever_contract(bundle):
    r = FarLiteRetriever()
    assert isinstance(r, Retriever)
    r.fit(bundle.memset)
    ranking = r.retrieve(bundle.memset.queries[0], 5)
    ranking.validate()
    assert len(ranking.memory_ids) == 5
    far_estimate(r, bundle.memset).validate()
