"""Independent Day02 hand calculations. Expected to fail until learner implements TODOs."""

import pandas as pd
import pytest
from moviereclab.recsys.contracts import RATING_COLUMNS, UserContext
from moviereclab.recsys.recall.popularity import (
    Popularity,
    build_seen,
    fit_counts,
    rank_movies,
    select_candidates,
)

pytestmark = [pytest.mark.learning, pytest.mark.day02]


@pytest.fixture
def a():
    return pd.DataFrame([
        ["ml-1m", 1, 10, 5., 10, 1], ["ml-1m", 1, 10, 2., 20, 2],
        ["ml-1m", 2, 10, 4., 15, 3], ["ml-1m", 1, 20, 4., 11, 4],
        ["ml-1m", 2, 20, 4., 12, 5], ["ml-1m", 3, 30, 2., 10, 6],
        ["ml-1m", 3, 40, 4., 10, 7],
    ], columns=RATING_COLUMNS)


def test_fit_latest_state_unique_users_and_zero(a):
    before = a.copy(deep=True)
    assert fit_counts(a) == {10: 1, 20: 2, 30: 0, 40: 1}
    assert fit_counts(a.iloc[::-1]) == {10: 1, 20: 2, 30: 0, 40: 1}
    pd.testing.assert_frame_equal(a, before)


def test_fit_same_second_source_row_tie(a):
    a.loc[1, "event_time_utc"] = 10
    assert fit_counts(a)[10] == 1


def test_fit_does_not_count_repeated_positive_twice(a):
    extra = a.iloc[[3]].copy()
    extra["source_row"] = 8
    assert fit_counts(pd.concat([a, extra]))[20] == 2


def test_fit_empty_and_threshold(a):
    assert fit_counts(a.iloc[:0]) == {}
    assert fit_counts(a, 5.) == {10: 0, 20: 0, 30: 0, 40: 0}


def test_rank_stable_ties_zero_and_empty():
    counts = {40: 1, 30: 0, 20: 2, 10: 1}
    assert rank_movies(counts) == [20, 10, 40, 30]
    assert counts == {40: 1, 30: 0, 20: 2, 10: 1}
    assert rank_movies({}) == []


def test_seen_uses_all_ratings_strict_cutoff(a):
    history = a[a.user_raw_id == 1]
    assert build_seen(history, 11) == {10}
    assert build_seen(history, 21) == {10, 20}
    assert build_seen(a.iloc[:0], 100) == set()


def test_filter_scans_past_seen_duplicates_and_invalid():
    ids = [10, 999, 10, 20, 30, 40]
    allowed, seen = {10, 20, 30, 40}, {10}
    assert select_candidates(ids, allowed, seen, 2) == [20, 30]
    assert ids == [10, 999, 10, 20, 30, 40]
    assert allowed == {10, 20, 30, 40} and seen == {10}


def test_short_empty_and_no_padding():
    assert select_candidates([10, 10], {10}, set(), 20) == [10]
    assert select_candidates([10], {10}, {10}, 20) == []
    assert select_candidates([], set(), set(), 1) == []


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_limit(limit):
    with pytest.raises(ValueError):
        select_candidates([], set(), set(), limit)


def test_wrapper_preserves_scores_ranks_and_filters(a):
    model = Popularity({10: 1, 20: 2, 30: 0, 40: 1}, [20, 10, 40, 30])
    context = UserContext(None, 1, a[a.user_raw_id == 1], 30)
    hits = model.recall(context, 20, 30)
    assert [(h.movie_id, h.raw_score, h.source_rank) for h in hits] == [(40, 1., 1), (30, 0., 2)]
    assert all(h.source == "popularity" for h in hits)
