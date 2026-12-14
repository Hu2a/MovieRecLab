"""Independent Day03 acceptance; expected values are hand-calculated, no solution."""

import copy
import math

import pandas as pd
import pytest
from moviereclab.recsys.contracts import RATING_COLUMNS, UserContext
from moviereclab.recsys.recall.itemcf import (
    CandidateScore,
    Contribution,
    ItemCF,
    Seed,
    build_neighbors,
    build_positive_histories,
    score_history,
    select_seeds,
)

pytestmark = [pytest.mark.learning, pytest.mark.day03]


def ratings(rows):
    return pd.DataFrame([["ml-1m", *row, i] for i, row in enumerate(rows, 1)],
                        columns=RATING_COLUMNS)


def test_positive_latest_state_and_binary_counts():
    a = ratings([[1, 10, 5., 10], [1, 10, 2., 20], [1, 20, 4., 20],
                 [2, 10, 4., 10], [2, 10, 5., 10], [3, 30, 2., 10]])
    before = a.copy(deep=True)
    assert build_positive_histories(a) == {1: frozenset({20}), 2: frozenset({10})}
    pd.testing.assert_frame_equal(a, before)
    assert build_positive_histories(a.iloc[::-1]) == build_positive_histories(a)


def test_positive_empty_and_custom_threshold():
    a = ratings([[1, 10, 4., 10], [2, 20, 5., 10]])
    assert build_positive_histories(a, 5.) == {2: frozenset({20})}
    assert build_positive_histories(a.iloc[:0]) == {}


def test_neighbors_hand_cosine_symmetry_zero_diagonal_and_isolated():
    histories = {1: frozenset({10, 20}), 2: frozenset({10, 9000})}
    before = copy.deepcopy(histories)
    result = build_neighbors(histories, {10, 20, 9000, 99}, 100)
    expected = 1 / math.sqrt(2)
    assert set(result) == {10, 20, 9000, 99}
    assert result[10] == [(20, pytest.approx(expected)), (9000, pytest.approx(expected))]
    assert result[20] == [(10, pytest.approx(expected))]
    assert result[9000] == [(10, pytest.approx(expected))]
    assert result[99] == []
    assert histories == before
    assert all(mid != other for mid, row in result.items() for other, _ in row)


def test_neighbors_topl_tie_stable_and_not_forced_symmetric():
    h = {1: frozenset({10, 20}), 2: frozenset({10, 30})}
    result = build_neighbors(h, {10, 20, 30}, 1)
    assert [mid for mid, _ in result[10]] == [20]
    assert [mid for mid, _ in result[30]] == [10]  # TopL后可以非对称
    assert result == build_neighbors(dict(reversed(list(h.items()))), {30, 20, 10}, 1)


def test_neighbors_binary_cosine_and_empty():
    result = build_neighbors({1: frozenset({10, 20}), 2: frozenset({10, 20})}, {10, 20}, 10)
    assert result == {10: [(20, 1.)], 20: [(10, 1.)]}
    assert build_neighbors({}, {10}, 10) == {10: []}
    assert build_neighbors({}, set(), 10) == {}


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_neighbors_invalid_limit_even_empty(limit):
    with pytest.raises(ValueError):
        build_neighbors({}, set(), limit)


def test_neighbors_rejects_outside_training_catalog():
    with pytest.raises(ValueError):
        build_neighbors({1: frozenset({999})}, {10})


def test_seeds_strict_boundary_latest_negative_recent_and_weights():
    h = ratings([[1, 10, 5., 10], [1, 10, 2., 20], [1, 20, 4., 30],
                 [1, 30, 5., 30], [1, 40, 5., 40], [1, 50, 5., 50]])
    before = h.copy(deep=True)
    assert select_seeds(h, 40, history_limit=1) == [Seed(30, 2.)]
    assert select_seeds(h, 40) == [Seed(30, 2.), Seed(20, 1.)]
    assert select_seeds(h, 40, positive_threshold=5.) == [Seed(30, 1.)]
    pd.testing.assert_frame_equal(h, before)
    assert select_seeds(h.iloc[::-1], 40) == select_seeds(h, 40)


def test_seeds_same_second_latest_low_rating_and_future_do_not_override():
    h = ratings([[1, 10, 5., 10], [1, 10, 1., 10],
                 [1, 20, 4., 10], [1, 20, 1., 30]])
    assert select_seeds(h, 20) == [Seed(20, 1.)]
    assert select_seeds(h.iloc[:0], 20) == []


@pytest.mark.parametrize("limit", [0, -2, False, 1.5])
def test_seeds_invalid_limit_even_empty(limit):
    with pytest.raises(ValueError):
        select_seeds(ratings([]), 20, history_limit=limit)


def test_score_hand_sum_and_every_contribution():
    neighbors = {10: [(30, .5), (40, .25)], 20: [(30, .25)], 30: [], 40: []}
    before = copy.deepcopy(neighbors)
    result = score_history([Seed(10, 2.), Seed(20, 1.), Seed(999, 1.)], neighbors)
    assert result == {
        30: CandidateScore(1.25, (Contribution(10, .5, 2., 1.), Contribution(20, .25, 1., .25))),
        40: CandidateScore(.5, (Contribution(10, .25, 2., .5),)),
    }
    for candidate in result.values():
        assert candidate.score == pytest.approx(sum(e.contribution for e in candidate.evidence))
    assert neighbors == before
    assert score_history([], neighbors) == {}
    assert score_history([Seed(999, 1.)], neighbors) == {}


def test_score_duplicate_seed_rejected():
    with pytest.raises(ValueError):
        score_history([Seed(10, 1.), Seed(10, 2.)], {10: []})


def test_itemcf_wrapper_filters_all_seen_ties_and_keeps_evidence():
    model = ItemCF({10: [(20, .5), (30, .5), (40, .5)], 20: [], 30: [], 40: []})
    history = ratings([[1, 10, 4., 10], [1, 20, 1., 20]])
    context = UserContext(None, 1, history, 30)
    hits = model.recall(context, 10, 30)
    assert [hit.movie_id for hit in hits] == [30, 40]
    assert [hit.source_rank for hit in hits] == [1, 2]
    assert all(hit.source == "itemcf" and hit.raw_score == .5 and hit.evidence for hit in hits)
    assert model.recall(UserContext(None, None, ratings([]), 30), 10, 30) == []


def test_itemcf_wrapper_asof_and_invalid_limit():
    model = ItemCF({})
    context = UserContext(None, None, ratings([]), 30)
    with pytest.raises(ValueError):
        model.recall(context, 10, 31)
    with pytest.raises(ValueError):
        model.recall(context, 0, 30)
