"""独立手算与行为验收；不会向学习源码写参考答案。"""

import numpy as np
import pandas as pd
import pytest
from moviereclab.recsys.features.schema import FEATURE_COLUMNS
from moviereclab.recsys.pipeline import Candidate
from moviereclab.recsys.ranking.coarse_lr import CoarseLR
from moviereclab.recsys.ranking.features import COARSE_COLUMNS, FINE_COLUMNS, select_features
from moviereclab.recsys.ranking.fine_lgbm import FineLGBM
from moviereclab.recsys.ranking.pipeline import rank_candidates
from scipy.special import expit

pytestmark = [pytest.mark.learning, pytest.mark.day06]


def frame(n=8):
    base = pd.DataFrame(np.zeros((n, len(FEATURE_COLUMNS)), dtype=np.float32),
                        columns=FEATURE_COLUMNS)
    base['genre_cosine'] = np.asarray(([0., 1.] * n)[:n], dtype=np.float32)
    base['mf_score'] = np.float32(2.)
    base['user_positive_count'] = np.float32(3.)
    return base


def test_feature_subset_and_crosses():
    base = frame(2)
    original = base.copy(deep=True)
    coarse = select_features(base, 'coarse')
    fine = select_features(base, 'fine', np.array([4., 6.]))
    assert list(coarse) == list(COARSE_COLUMNS) and list(fine) == list(FINE_COLUMNS)
    assert fine.genre_mf_cross.tolist() == [0., 2.]
    np.testing.assert_allclose(fine.activity_genre_cross, [0., np.log(4)])
    assert fine.history_embedding_score.tolist() == [4., 6.]
    assert all(d == np.float32 for d in fine.dtypes)
    pd.testing.assert_frame_equal(base, original)
    assert select_features(base.iloc[:0], 'fine', np.array([])).shape == (0, len(FINE_COLUMNS))


@pytest.mark.parametrize('stage,scores', [('wrong', None), ('fine', None),
    ('fine', [1.]), ('fine', [np.nan, 1.])])
def test_feature_subset_bad_inputs(stage, scores):
    with pytest.raises(ValueError):
        select_features(frame(2), stage, scores)


def test_lr_frozen_score_hand_calculation_and_extremes():
    n = len(COARSE_COLUMNS)
    coef = np.zeros(n)
    coef[0] = 2.
    model = CoarseLR(np.full(n, 2.), np.full(n, 2.), coef, -1.)
    x = pd.DataFrame(np.full((3, n), 2., dtype=np.float32), columns=COARSE_COLUMNS)
    x.iloc[:, 0] = [0., 2., 4.]
    snapshot = model.mean.copy()
    np.testing.assert_allclose(model.score(x), expit([-3., -1., 1.]))
    assert model.score(x.iloc[:0]).shape == (0,)
    x.iloc[:, 0] = [-1e6, 0., 1e6]
    assert np.isfinite(model.score(x)).all()
    np.testing.assert_array_equal(model.mean, snapshot)


def test_lr_fit_weights_and_training_only_scaler():
    # 同一个点两正两负：截距概率应为加权正例占比9/10，而非1/2。
    x = pd.DataFrame(np.zeros((4, len(COARSE_COLUMNS)), dtype=np.float32), columns=COARSE_COLUMNS)
    y = np.array([0, 0, 1, 1])
    model = CoarseLR.fit(x, y, np.array([1., 1., 9., 9.]))
    np.testing.assert_allclose(model.score(x), .9, atol=.01)
    np.testing.assert_array_equal(model.scale, np.ones(len(COARSE_COLUMNS)))
    x.iloc[:, 0] = [0., 2., 4., 6.]
    model = CoarseLR.fit(x, y, np.ones(4))
    assert model.mean[0] == 3.
    np.testing.assert_allclose(model.scale[0], np.sqrt(5))
    before = model.mean.copy()
    model.score(x * 100)
    np.testing.assert_array_equal(before, model.mean)


def test_tree_weighted_fit_score_and_roundtrip(tmp_path):
    from lightgbm import Booster
    x = pd.DataFrame(np.zeros((4, len(FINE_COLUMNS)), dtype=np.float32), columns=FINE_COLUMNS)
    model = FineLGBM.fit(x, np.array([0, 0, 1, 1]), np.array([1., 1., 9., 9.]),
        n_estimators=4, num_leaves=3, max_depth=2, min_child_samples=1)
    np.testing.assert_allclose(model.score(x), .9, atol=.01)
    assert model.score(x.iloc[:0]).shape == (0,)
    model.booster.save_model(str(tmp_path/'model.txt'))
    loaded = FineLGBM(Booster(model_file=str(tmp_path/'model.txt')))
    np.testing.assert_allclose(model.score(x), loaded.score(x))


def test_stable_truncation_preserves_sources():
    candidates = [Candidate(mid, ('mf',), {'mf': 4.}, {'mf': 1}, .01) for mid in (30, 10, 20)]
    result = rank_candidates(candidates, np.array([.5, .5, .9]), 2)
    assert [r.candidate.movie_id for r in result] == [20, 10]
    assert [r.rank for r in result] == [1, 2]
    assert result[1].candidate is candidates[1]
    assert [c.movie_id for c in candidates] == [30, 10, 20]
    assert len(rank_candidates(candidates, [.5, .5, .9], 80)) == 3
    assert rank_candidates([], [], 80) == []


@pytest.mark.parametrize('scores,limit,duplicate', [([.2], 2, False),
    ([np.nan, .5], 2, False), ([1.2, .5], 2, False), ([.5, .5], True, False),
    ([.5, .5], 0, False), ([.5, .5], 2, True), ([[.5], [.5]], 2, False)])
def test_truncation_bad_inputs(scores, limit, duplicate):
    candidates = [Candidate(m, (), {}, {}, 0.) for m in (10, 10 if duplicate else 20)]
    with pytest.raises(ValueError):
        rank_candidates(candidates, scores, limit)
