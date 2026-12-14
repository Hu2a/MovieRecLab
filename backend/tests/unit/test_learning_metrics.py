import pytest
from moviereclab.recsys.evaluation.metrics import ndcg_at_k, recall_at_k

pytestmark = pytest.mark.learning


@pytest.mark.parametrize(
    ("recommended", "relevant", "k", "recall", "ndcg"),
    [
        ([1, 2, 3], {1, 3}, 2, 0.5, 0.6131471927654584),
        ([8, 9], {1}, 2, 0.0, 0.0),
        ([1, 3], {1, 3}, 20, 1.0, 1.0),
        ([1], {1, 3}, 2, 0.5, 0.6131471927654584),
        ([], {1}, 2, 0.0, 0.0),
    ],
)
def test_hand_computed(recommended, relevant, k, recall, ndcg):
    assert recall_at_k(recommended, relevant, k) == pytest.approx(recall)
    assert ndcg_at_k(recommended, relevant, k) == pytest.approx(ndcg)


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k])
def test_empty_relevance(metric):
    assert metric([1], set(), 2) is None


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k])
@pytest.mark.parametrize(("recommended", "k"), [([1, 1], 2), ([1, 2, 2], 1), ([1], 0), ([1], -1)])
def test_invalid_input(metric, recommended, k):
    with pytest.raises(ValueError):
        metric(recommended, {1}, k)
