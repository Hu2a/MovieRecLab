import hashlib
import json

import pandas as pd
import pytest
from moviereclab.recsys.contracts import RATING_COLUMNS, DatasetFrames
from moviereclab.recsys.data.load import load_dataset
from moviereclab.recsys.data.mapping import build_mappings, encode_ids
from moviereclab.recsys.data.quality import inspect_quality
from moviereclab.recsys.data.split import split_by_time

pytestmark = pytest.mark.learning


@pytest.mark.parametrize("dataset_id", ["ml-1m", "ml-latest-small"])
def test_loader_on_synthetic_files(tmp_path, dataset_id):
    folder = tmp_path / dataset_id
    folder.mkdir()
    if dataset_id == "ml-1m":
        (folder / "ratings.dat").write_text("9::42::4::100\n", encoding="ascii")
        (folder / "movies.dat").write_bytes("42::Café (2000)::Drama\n".encode("latin-1"))
    else:
        (folder / "ratings.csv").write_text(
            "userId,movieId,rating,timestamp\n9,42,4.5,100\n", encoding="utf-8"
        )
        (folder / "movies.csv").write_text(
            'movieId,title,genres\n42,"Café, example (2000)",Drama\n', encoding="utf-8"
        )
    frames = load_dataset(tmp_path, dataset_id)
    assert tuple(frames.ratings.columns) == RATING_COLUMNS
    row = frames.ratings.iloc[0]
    assert (row.user_raw_id, row.movie_raw_id, row.event_time_utc, row.source_row) == (
        9,
        42,
        100,
        1,
    )
    assert row.rating == (4 if dataset_id == "ml-1m" else 4.5)
    assert "Café" in frames.movies.iloc[0].title


def test_quality_valid(tiny_frames):
    report = inspect_quality(tiny_frames)
    assert report.issues == []
    assert {
        k: report.summary[k] for k in ["users", "catalog_movies", "rated_movies", "ratings"]
    } == {"users": 2, "catalog_movies": 10, "rated_movies": 10, "ratings": 10}
    assert report.summary["min_time"] == 10
    assert report.summary["max_time"] == 100


@pytest.mark.parametrize(
    ("column", "value", "kind"),
    [
        ("rating", 7, "invalid_rating"),
        ("rating", 4.5, "invalid_rating"),
        ("movie_raw_id", 999, "unknown_movie"),
        ("event_time_utc", -1, "invalid_timestamp"),
        ("rating", None, "missing_value"),
    ],
)
def test_quality_bad_values(tiny_frames, column, value, kind):
    ratings = tiny_frames.ratings.copy()
    ratings.loc[0, column] = value
    before = ratings.copy(deep=True)
    report = inspect_quality(DatasetFrames(ratings, tiny_frames.movies))
    assert any(i["kind"] == kind and i["count"] >= 1 for i in report.issues)
    pd.testing.assert_frame_equal(ratings, before)


def test_duplicate_event_is_not_silently_removed(tiny_frames):
    ratings = pd.concat([tiny_frames.ratings, tiny_frames.ratings.iloc[[0]]], ignore_index=True)
    ratings.loc[10, "source_row"] = 11
    report = inspect_quality(DatasetFrames(ratings, tiny_frames.movies))
    assert report.summary["ratings"] == 11
    assert any(i["kind"] == "exact_duplicate" and i["count"] == 1 for i in report.issues)
    assert any(i["kind"] == "repeated_pair" and i["count"] == 1 for i in report.issues)


def test_mapping_is_A_only_and_stable(tiny_frames):
    a = tiny_frames.ratings.iloc[:6]
    mapping = build_mappings(a)
    assert mapping.user_to_index == {1: 1}
    assert mapping.movie_to_index == {i: i - 9 for i in range(10, 16)}
    assert mapping.mapping_hash == build_mappings(a.iloc[::-1]).mapping_hash
    expected = hashlib.sha256(
        json.dumps({"users": [1], "movies": list(range(10, 16))}, separators=(",", ":")).encode()
    ).hexdigest()
    assert mapping.mapping_hash == expected
    assert mapping.unknown_index == 0
    assert encode_ids([1, 9], mapping.user_to_index) == ([1, 0], [False, True])


def test_split_chronology(tiny_frames):
    ratings = tiny_frames.ratings
    before = ratings.copy(deep=True)
    result = split_by_time(ratings)
    assert result.boundaries == (70, 90, 100)
    assert [len(result.windows[k]) for k in "ABCD"] == [6, 2, 1, 1]
    sets = [set(result.windows[k].source_row) for k in "ABCD"]
    assert set.union(*sets) == set(range(1, 11))
    assert all(not sets[i] & sets[j] for i in range(4) for j in range(i + 1, 4))
    assert result.split_id == split_by_time(ratings.iloc[::-1]).split_id
    pd.testing.assert_frame_equal(ratings, before)


def test_same_second_stays_together(tiny_frames):
    ratings = tiny_frames.ratings.copy()
    ratings["event_time_utc"] = [10, 20, 30, 40, 50, 60, 60, 60, 90, 100]
    result = split_by_time(ratings)
    assert result.boundaries == (60, 90, 100)
    assert [len(result.windows[k]) for k in "ABCD"] == [5, 3, 1, 1]
    assert set(result.windows["B"].event_time_utc) == {60}


def test_all_same_second_and_empty_input(tiny_frames):
    ratings = tiny_frames.ratings.copy()
    ratings["event_time_utc"] = 10
    result = split_by_time(ratings)
    assert [len(result.windows[k]) for k in "ABCD"] == [0, 0, 0, 10]
    with pytest.raises(ValueError):
        split_by_time(ratings.iloc[:0])


def test_invalid_quantiles_rejected(tiny_frames):
    with pytest.raises(ValueError):
        split_by_time(tiny_frames.ratings, (0.9, 0.6, 0.8))
