"""Day08 独立手算与下游契约。留白源码失败是预期；不跳过学习检查。"""

from dataclasses import asdict

import pandas as pd
import pytest
import torch
from moviereclab.db.models import MovieState
from moviereclab.recsys.contracts import RATING_COLUMNS, UserContext
from moviereclab.recsys.features.builder import build_user_profile
from moviereclab.recsys.recall.itemcf import score_history, select_seeds
from moviereclab.recsys.recall.mf import MF, MFRecall
from moviereclab.recsys.recall.popularity import build_seen
from moviereclab.services.profile import (
    compare_lists,
    effective_weight,
    merge_history,
    reduce_state,
)

pytestmark = [pytest.mark.learning, pytest.mark.day08]


@pytest.mark.parametrize('state,base,expected', [
    (MovieState(), None, 0.), (MovieState(True), None, 1.),
    (MovieState(True, True), None, 1.5), (MovieState(True, True, 5.), None, 2.),
    (MovieState(True, True, 2.), 5., 0.), (MovieState(True, True, 3.), 5., 1.5),
    (MovieState(), 5., 2.), (MovieState(True, True), 1., 0.),
    (MovieState(False, True, 4.5), None, 1.5),
])
def test_weight_hand_calculation(state, base, expected):
    before = asdict(state)
    assert effective_weight(state, base) == expected
    assert asdict(state) == before


def test_reduce_absolute_sets_and_independent_cancel():
    start = MovieState(True, True, 5.)
    assert reduce_state(start, 'favorite', False) == MovieState(True, False, 5.)
    assert reduce_state(start, 'rating', None) == MovieState(True, True)
    assert reduce_state(start, 'like', True) == start
    assert reduce_state(start, 'rating', 1.) == MovieState(True, True, 1.)
    assert reduce_state(start, 'click', None) == start
    assert start == MovieState(True, True, 5.)


@pytest.mark.parametrize('kind,value', [('like', 1), ('favorite', None), ('rating', True),
    ('rating', 4.2), ('rating', float('nan')), ('rating', 0), ('click', True), ('bad', None)])
def test_reduce_rejects_invalid(kind, value):
    with pytest.raises(ValueError):
        reduce_state(MovieState(), kind, value)


def base_frame():
    return pd.DataFrame([
        ['ml-1m', 7, 10, 5., 10, 1], ['ml-1m', 7, 11, 2., 20, 2],
        ['ml-1m', 7, 10, 1., 200, 3],
    ], columns=RATING_COLUMNS)


def test_merge_boundary_inheritance_restoration_and_no_mutation():
    base = base_frame()
    original = base.copy(deep=True)
    overlays = [{'movie_raw_id': 10, 'state': MovieState(True, True, 1.), 'updated_at': 90},
                {'movie_raw_id': 12, 'state': MovieState(False, True), 'updated_at': 90}]
    result = merge_history(base, overlays, 100, 'ml-1m', 7)
    assert list(result.columns) == list(RATING_COLUMNS)
    assert result.set_index('movie_raw_id').rating.to_dict() == {11: 2., 10: 3., 12: 4.5}
    assert {s.movie_id: s.weight for s in select_seeds(result, 100)} == {12: 1.5}
    assert build_seen(result, 100) == {10, 11, 12}
    restored = merge_history(base, [{'movie_raw_id': 10, 'state': MovieState(),
                                     'updated_at': 90}], 100, 'ml-1m', 7)
    assert restored.set_index('movie_raw_id').rating[10] == 5.
    pd.testing.assert_frame_equal(original, base)
    assert overlays[0]['state'].rating == 1.


def test_merge_inherited_low_rating_blocks_like_until_website_rating_overrides():
    overlay = [{'movie_raw_id': 11, 'state': MovieState(True, True), 'updated_at': 90}]
    result = merge_history(base_frame(), overlay, 100, 'ml-1m', 7)
    assert 11 not in {s.movie_id for s in select_seeds(result, 100)}
    overlay[0]['state'] = MovieState(True, True, 4.)
    result = merge_history(base_frame(), overlay, 100, 'ml-1m', 7)
    assert {s.movie_id: s.weight for s in select_seeds(result, 100)}[11] == 1.5


def test_merge_empty_cold_ids_and_timestamp_validation():
    empty = pd.DataFrame(columns=RATING_COLUMNS)
    assert list(merge_history(empty, [], 100, 'ml-1m', None).columns) == list(RATING_COLUMNS)
    overlay = [{'movie_raw_id': 12, 'state': MovieState(True), 'updated_at': 99}]
    result = merge_history(empty, overlay, 100, 'ml-1m', None)
    assert result.user_raw_id.tolist() == [0]  # 不是账户主键，也不是已知MF用户0
    assert result.rating.tolist() == [4.]
    overlay[0]['updated_at'] = 100
    with pytest.raises(ValueError):
        merge_history(empty, overlay, 100, 'ml-1m', None)


def test_feedback_reaches_itemcf_genres_and_cold_mf_without_training():
    base = pd.DataFrame(columns=RATING_COLUMNS)
    history = merge_history(base, [
        {'movie_raw_id': 10, 'state': MovieState(False, True), 'updated_at': 90}],
        100, 'ml-1m', None)
    seeds = select_seeds(history, 100)
    assert seeds[0].weight == 1.5
    assert score_history(seeds, {10: [(11, .5)]})[11].score == .75
    movies = pd.DataFrame([{'movie_raw_id': 10, 'genres': 'Drama'}])
    assert build_user_profile(history, movies, 100)['positive_count'] == 1
    model = MF(1, 3, 2)
    with torch.no_grad():
        model.item_vectors.weight.copy_(torch.tensor([[1., 0.], [2., 0.], [0., 1.]]))
        model.item_bias.weight.zero_()
    frozen = {k: v.clone() for k, v in model.state_dict().items()}
    recall = MFRecall(model, [7], [10, 11, 12])
    context = UserContext(999, None, history, 100, 1)
    hits = recall.recall(context, 2, 100)
    assert [h.movie_id for h in hits] == [11, 12]
    assert all(h.source == 'history_embedding' for h in hits)
    assert all(torch.equal(frozen[k], v) for k, v in model.state_dict().items())


@pytest.mark.parametrize('before,after,expected', [
    ([10, 11], [11, 12], {'added': [12], 'removed': [10], 'kept': [11], 'changed': True}),
    ([10, 11], [11, 10], {'added': [], 'removed': [], 'kept': [11, 10], 'changed': True}),
    ([], [], {'added': [], 'removed': [], 'kept': [], 'changed': False}),
    ([10], [10], {'added': [], 'removed': [], 'kept': [10], 'changed': False}),
])
def test_compare_ids_and_order(before, after, expected):
    original = before[:], after[:]
    assert compare_lists(before, after) == expected
    assert (before, after) == original


@pytest.mark.parametrize('invalid', [[1, 1], [True], [0], [-1], ['1']])
def test_compare_rejects_bad_ids(invalid):
    with pytest.raises(ValueError):
        compare_lists(invalid, [])
