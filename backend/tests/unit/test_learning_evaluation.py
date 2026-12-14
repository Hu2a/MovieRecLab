"""Day02 fixed query and aggregation answers, independent of the implementation."""

import pandas as pd
import pytest
from moviereclab.recsys.contracts import RATING_COLUMNS, TimeSplit
from moviereclab.recsys.evaluation.protocol import build_queries, summarize

pytestmark = [pytest.mark.learning, pytest.mark.day02]


def frame(rows):
    return pd.DataFrame([["ml-1m", *row, i] for i, row in enumerate(rows, 1)],
                        columns=RATING_COLUMNS)


def test_queries_history_catalog_denominator_and_cold():
    a = frame([[1, 10, 4., 10], [1, 20, 2., 11], [2, 30, 4., 12]])
    b = frame([[1, 40, 4., 20], [2, 10, 2., 21]])
    c = frame([[1, 10, 5., 30], [1, 30, 4., 31], [1, 50, 5., 32],
               [1, 30, 4., 33], [3, 20, 4., 34], [4, 10, 2., 35]])
    d = frame([[1, 999, 5., 40]])
    split = TimeSplit(dict(A=a, B=b, C=c, D=d), (20, 30, 40), "synthetic")
    queries = build_queries(split)
    assert [q.context.dataset_user_id for q in queries] == [1, 3, 4]
    first, cold, empty = queries
    assert first.relevant == {30}  # 10 seen; 50 outside I_A; repeated30 only once
    assert first.candidate_count == 1
    assert first.unavailable_positive_count == 1
    assert not first.cold_user and first.context.as_of == 30
    assert set(first.context.history.movie_raw_id) == {10, 20, 40}
    assert first.context.history.event_time_utc.max() < 30
    assert cold.relevant == {20} and cold.cold_user and cold.candidate_count == 3
    assert empty.relevant == set()
    split.windows["D"] = d.iloc[:0]
    assert [q.relevant for q in build_queries(split)] == [{30}, {20}, set()]


def test_empty_validation_window():
    empty = frame([])
    assert build_queries(TimeSplit({n: empty for n in "ABCD"}, (20, 30, 40), "empty")) == []


def test_macro_mean_excludes_empty_truth_but_includes_misses():
    rows = [
        dict(user_id=1, relevant_count=2, candidate_count=3, unavailable_positive_count=1,
             cold_user=False, **{"recall@2": .5, "ndcg@2": .6131471927654584}),
        dict(user_id=2, relevant_count=1, candidate_count=2, unavailable_positive_count=0,
             cold_user=True, **{"recall@2": 0., "ndcg@2": 0.}),
        dict(user_id=3, relevant_count=0, candidate_count=1, unavailable_positive_count=2,
             cold_user=True, **{"recall@2": None, "ndcg@2": None}),
    ]
    result = summarize(rows, (2,))
    assert result["queries"] == 3 and result["eligible_users"] == 2
    assert result["excluded_users"] == 1 and result["cold_users"] == 2
    assert result["unavailable_positive_count"] == 3
    assert result["mean_candidate_count"] == 2
    assert result["recall@2"] == .25
    assert result["ndcg@2"] == pytest.approx(.3065735963827292)


def test_empty_aggregation_na():
    result = summarize([])
    assert result["queries"] == result["eligible_users"] == result["excluded_users"] == 0
    assert result["mean_candidate_count"] is None
    assert result["recall@10"] is None and result["ndcg@20"] is None


def test_no_eligible_users_is_na():
    result = summarize([dict(user_id=1, relevant_count=0, candidate_count=1,
                             unavailable_positive_count=0, cold_user=False,
                             **{"recall@10": None, "recall@20": None,
                                "ndcg@10": None, "ndcg@20": None})])
    assert result["eligible_users"] == 0 and result["excluded_users"] == 1
    assert result["recall@20"] is None
