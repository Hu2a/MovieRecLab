"""独立手算验收；不会替换Day05核心实现，初始失败是预期状态。"""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from moviereclab.recsys.contracts import RATING_COLUMNS, RecallHit, UserContext
from moviereclab.recsys.data.ranking_samples import SAMPLE_COLUMNS, build_ranking_samples
from moviereclab.recsys.features.builder import (
    FeatureBuilder,
    build_user_profile,
    fit_item_stats,
)
from moviereclab.recsys.features.schema import FEATURE_COLUMNS, GENRES
from moviereclab.recsys.pipeline import Candidate, fuse_rrf
from moviereclab.recsys.recall.itemcf import ItemCF
from moviereclab.recsys.recall.mf import MF, MFRecall
from moviereclab.recsys.recall.popularity import Popularity

pytestmark = [pytest.mark.learning, pytest.mark.day05]


def frame(rows):
    return pd.DataFrame([["ml-1m", *r, i] for i, r in enumerate(rows, 1)], columns=RATING_COLUMNS)


def test_rrf_hand_scores_missing_zero_and_evidence():
    routes = {'popularity': [RecallHit(10, 'popularity', 999., 1),
                             RecallHit(20, 'popularity', 0., 2)],
              'mf': [RecallHit(20, 'history_embedding', -.5, 1)]}
    before = deepcopy(routes)
    result = fuse_rrf(routes, 4)
    assert [c.movie_id for c in result] == [20, 10]
    assert result[0].rrf_score == pytest.approx(1/62+1/61)
    assert result[0].source_scores == {'popularity': 0., 'mf': -.5}
    assert result[0].source_ranks == {'popularity': 2, 'mf': 1}
    assert result[0].sources == ('mf', 'popularity')
    assert 'mf' not in result[1].source_scores and routes == before


def test_rrf_ties_weights_and_no_raw_score_addition():
    routes = {'a': [RecallHit(20, 'a', 1e6, 1)], 'b': [RecallHit(10, 'b', -1e6, 1)]}
    assert [c.movie_id for c in fuse_rrf(routes)] == [10, 20]
    assert fuse_rrf(routes, weights={'a': 2., 'b': 1.})[0].movie_id == 20
    assert fuse_rrf({}) == []


@pytest.mark.parametrize('hits', [
    [RecallHit(10, 'a', 1., 1), RecallHit(10, 'a', 2., 2)],
    [RecallHit(10, 'a', 1., 1), RecallHit(20, 'a', 2., 1)],
    [RecallHit(10, 'a', float('nan'), 1)], [RecallHit(10, 'a', 1., 0)]])
def test_rrf_invalid_route(hits):
    with pytest.raises(ValueError):
        fuse_rrf({'a': hits})


@pytest.mark.parametrize('kwargs', [{'limit': True}, {'limit': 0}, {'constant': float('inf')},
    {'constant': 0}, {'weights': {'a': -1.}}, {'weights': {}}])
def test_rrf_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        fuse_rrf({'a': []}, **kwargs)


def test_ranking_samples_latest_neutral_seen_and_pool_shortage():
    a = frame([[1, 10, 5., 1], [2, 20, 2., 2], [2, 30, 4., 3],
               [2, 40, 4., 4], [2, 50, 4., 5], [2, 60, 4., 6]])
    b = frame([[1, 20, 5., 10], [1, 30, 5., 11], [1, 30, 1., 12],
               [1, 40, 3., 13], [1, 99, 5., 14], [1, 10, 5., 15]])
    before = b.copy(deep=True)
    result = build_ranking_samples(a, b)
    assert list(result.columns) == SAMPLE_COLUMNS
    assert result.movie_raw_id.tolist() == [20, 30, 50, 60]
    assert result.label.tolist() == [1, 0, 0, 0]
    assert result.sample_weight.tolist() == [1., 1., .25, .25]
    assert result.sampled_negative.tolist() == [False, False, True, True]
    pd.testing.assert_frame_equal(result, build_ranking_samples(a, b))
    pd.testing.assert_frame_equal(b, before)


def test_ranking_samples_explicit_only_empty_and_seed():
    a = frame([[2, m, 4., m] for m in range(1, 21)])
    b = frame([[1, 1, 1., 30]])
    result = build_ranking_samples(a, b)
    assert result.movie_raw_id.tolist() == [1] and not result.sampled_negative.any()
    assert list(build_ranking_samples(a, b.iloc[:0]).columns) == SAMPLE_COLUMNS
    positives = frame([[1, 1, 4., 30]])
    x = build_ranking_samples(a, positives, seed=42)
    y = build_ranking_samples(a, positives, seed=7)
    assert len(x) == 5 and set(x.movie_raw_id) != set(y.movie_raw_id)
    assert x.movie_raw_id.is_unique


def test_item_stats_latest_and_smoothing():
    a = frame([[1, 10, 5., 1], [1, 10, 1., 2], [2, 10, 4., 3], [2, 20, 2., 4]])
    before = a.copy(deep=True)
    assert fit_item_stats(a) == {10: {'rating_count': 2, 'positive_rate': .5},
                                 20: {'rating_count': 1, 'positive_rate': 1/3}}
    assert fit_item_stats(a.iloc[:0]) == {}
    pd.testing.assert_frame_equal(a, before)


def test_ranking_samples_retains_all_users_and_empty_catalog():
    # 第一位用户只有中性标签，不能提前返回空结果而漏掉后续两位用户。
    a = frame([[9, 10, 4., 1], [9, 20, 2., 2], [9, 30, 4., 3]])
    b = frame([[1, 10, 3., 10], [2, 20, 5., 11], [3, 30, 1., 12]])
    result = build_ranking_samples(a, b, negative_ratio=1)
    assert set(result.user_raw_id) == {2, 3}
    assert result.loc[(result.user_raw_id == 2) & (result.movie_raw_id == 20), 'label'].item() == 1
    assert result.loc[(result.user_raw_id == 3) & (result.movie_raw_id == 30), 'label'].item() == 0
    assert len(result.loc[result.user_raw_id == 2]) == 2
    empty = build_ranking_samples(a.iloc[:0], b)
    assert empty.empty and list(empty.columns) == SAMPLE_COLUMNS
    assert empty.sampled_negative.dtype == np.dtype('bool')


def test_profile_boundary_latest_and_genre_normalization():
    history = frame([[1, 10, 4., 1], [1, 20, 5., 2], [1, 10, 1., 10], [1, 20, 1., 11]])
    movies = pd.DataFrame({'movie_raw_id': [10, 20], 'genres': ['Drama', 'Drama|Comedy']})
    profile = build_user_profile(history, movies, 10)
    assert (profile['positive_count'], profile['recent_length']) == (2, 2)
    assert profile['genre_vector'][GENRES.index('Drama')] == pytest.approx(2/np.sqrt(5))
    assert profile['genre_vector'][GENRES.index('Comedy')] == pytest.approx(1/np.sqrt(5))
    empty = build_user_profile(history.iloc[:0], movies, 10)
    assert empty['positive_count'] == 0 and not any(empty['genre_vector'])


def test_profile_recent_100():
    history = frame([[1, m, 4., m] for m in range(1, 102)])
    movies = pd.DataFrame({'movie_raw_id': list(range(1, 102)),
                           'genres': ['Comedy']+['Drama']*100})
    profile = build_user_profile(history, movies, 200)
    assert (profile['positive_count'], profile['recent_length']) == (101, 100)
    assert profile['genre_vector'][GENRES.index('Comedy')] == 0


def test_features_fixed_order_full_scores_and_boundary_invariance():
    import torch
    a = frame([[1, 10, 4., 1], [2, 20, 4., 2], [2, 30, 2., 3]])
    movies = pd.DataFrame({'movie_raw_id': [10, 20, 30],
        'genres': ['Drama', 'Drama|Comedy', '(no genres listed)'],
        'title': ['A (2000)', 'B (2001)', 'C']})
    mf = MFRecall(MF(1, 3, 2), [1], [10, 20, 30])
    with torch.no_grad():
        mf.model.user_vectors.weight.fill_(1.)
        mf.model.item_vectors.weight.fill_(2.)
        mf.model.item_bias.weight.zero_()
    routes = {'popularity': Popularity({10: 1, 20: 1, 30: 0}, [10, 20, 30]),
              'itemcf': ItemCF({10: [(20, .5)], 20: [], 30: []}), 'mf': mf}
    builder = FeatureBuilder(a, movies, routes, 10, 'synthetic')
    candidate = Candidate(20, (), {}, {}, 0.)  # 未召回，不等于分数不可计算
    context = UserContext(None, 1, a[a.user_raw_id == 1], 10)
    features = builder.transform(context, [candidate], model_version='synthetic')
    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert all(d == np.dtype('float32') for d in features.dtypes)
    row = features.iloc[0]
    assert row.itemcf_score == .5 and row.mf_score == 4.
    assert row.itemcf_missing == 1 and row.mf_missing == 0 and row.mf_rank == 0
    assert row.item_rating_count == 1 and row.item_positive_rate == pytest.approx(2/3)
    assert row.genre_cosine == pytest.approx(1/np.sqrt(2))
    future = frame([[1, 10, 1., 10], [1, 30, 5., 100]])
    changed = UserContext(None, 1, pd.concat([context.history, future]), 10)
    pd.testing.assert_frame_equal(features, builder.transform(changed, [candidate],
                                                              model_version='synthetic'))
    assert builder.transform(context, [], model_version='synthetic').shape == (0, len(FEATURE_COLUMNS))


def test_features_cold_missing_zero_sources_and_unknown_item():
    a = frame([[1, 10, 4., 1], [2, 20, 2., 2]])
    movies = pd.DataFrame({'movie_raw_id': [10, 20], 'genres': ['Drama', '(no genres listed)'],
                           'title': ['A (2000)', 'Unknown year']})
    mf = MFRecall(MF(1, 2, 2), [1], [10, 20])
    routes = {'popularity': Popularity({10: 1, 20: 0}, [10, 20]),
              'itemcf': ItemCF({10: [], 20: []}), 'mf': mf}
    builder = FeatureBuilder(a, movies, routes, 10, 'synthetic')
    context = UserContext(None, None, a.iloc[:0], 10)
    candidates = [Candidate(20, ('itemcf', 'popularity'), {'itemcf': 0., 'popularity': 0.},
                            {'itemcf': 1, 'popularity': 2}, 1/61+1/62),
                  Candidate(999, (), {}, {}, 0.)]
    result = builder.transform(context, candidates, model_version='synthetic')
    row = result.iloc[0]
    assert row.user_cold == 1 and row.mf_missing == 1 and row.mf_score == 0
    assert row.itemcf_score == 0 and row.itemcf_missing == 0
    assert row.source_count == 2 and row.source_mask == 3
    assert row.genre_missing == 1 and row.item_year_missing == 1
    assert result.iloc[1].item_unknown == 1 and result.iloc[1].item_rating_count == 0
    assert result.iloc[1].mf_missing == 1 and result.iloc[1].itemcf_missing == 1
    with pytest.raises(ValueError, match='version'):
        builder.transform(context, candidates, model_version='wrong')
