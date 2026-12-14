"""独立手算期望；不导入私人答案，不以工程替身代替学习验收。"""

import copy

import numpy as np
import pytest
from moviereclab.recsys.evaluation.diversity import genre_coverage_at_k, ild_at_k
from moviereclab.recsys.pipeline import Candidate
from moviereclab.recsys.rerank.mmr import genre_cosine, percentile_relevance, rerank

pytestmark = [pytest.mark.learning, pytest.mark.day07]


def candidates(ids=(10, 20, 30)):
    return [Candidate(mid, ('mf',), {'mf': .8}, {'mf': rank}, .01,
                      evidence=('kept',), fallback=mid == 30)
            for rank, mid in enumerate(ids, 1)]


def test_cosine_hand_zero_symmetry_and_input_unchanged():
    x, y = np.array([1., 1., 0.]), np.array([1., 0., 0.])
    before = x.copy()
    assert genre_cosine(x, y) == pytest.approx(1/np.sqrt(2))
    assert genre_cosine(y, x) == pytest.approx(genre_cosine(x, y))
    assert genre_cosine(x, x) == pytest.approx(1.)
    assert genre_cosine(x, np.zeros(3)) == 0.
    assert genre_cosine(np.zeros(3), np.zeros(3)) == 0.
    np.testing.assert_array_equal(x, before)


def test_percentile_input_order_single_empty_no_probability():
    values = candidates((30, 10, 20))
    assert percentile_relevance(values) == {30: 1., 10: .5, 20: 0.}
    assert percentile_relevance(values[:1]) == {30: 1.}
    assert percentile_relevance([]) == {}
    assert [c.movie_id for c in values] == [30, 10, 20]


def test_greedy_hand_diversity_lambda1_and_sources():
    values = candidates()
    vectors = {10: [1, 0], 20: [1, 0], 30: [0, 1]}
    original = copy.deepcopy(vectors)
    baseline = rerank(values, 2, 1., vectors)
    assert [s.candidate.movie_id for s in baseline] == [10, 20]
    low = rerank(values, 2, .2, vectors)
    assert [s.candidate.movie_id for s in low] == [10, 30]
    assert [(s.relevance, s.redundancy, s.mmr_score) for s in low] == [(1., 0., .2), (0., 0., 0.)]
    assert low[1].candidate is values[2]
    assert low[1].candidate.evidence == ('kept',) and low[1].candidate.fallback
    assert low[1].original_rank == 3 and low[1].rank == 2
    assert vectors == original and len(values) == 3


def test_greedy_max_over_all_selected_not_only_last():
    values = candidates((10, 20, 30, 40))
    vectors = {10: [1, 0, 0], 20: [0, 1, 0], 30: [1, 0, 0], 40: [0, 0, 1]}
    steps = rerank(values, 4, .2, vectors)
    # 选10、20后，30虽与最近的20正交，仍与10完全重复，应让40提前。
    assert [s.candidate.movie_id for s in steps] == [10, 20, 40, 30]
    assert steps[-1].redundancy == 1.
    assert steps[-1].mmr_score == pytest.approx(.2/3-.8)


def test_greedy_exact_tie_negative_score_missing_short_empty():
    values = candidates()
    # lambda=.5时第二步：20=.5*.5-.5*1=-.25；30=0，选30。
    vectors = {10: [1, 0], 20: [1, 0], 30: [0, 0]}
    steps = rerank(values, 99, .5, vectors)
    assert [s.candidate.movie_id for s in steps] == [10, 30, 20]
    assert steps[1].genre_missing is True
    assert steps[-1].mmr_score == -.25
    # lambda=0，首步全部平局，按相关性选10；后续全同类型按相关性。
    same = dict.fromkeys((10, 20, 30), [1, 0])
    assert [s.candidate.movie_id for s in rerank(values, 3, 0., same)] == [10, 20, 30]
    assert rerank([], 20, .8, {}) == []
    assert rerank(values[:1], 20, .8, {10: [0, 0]})[0].relevance == 1.


@pytest.mark.parametrize('k,value', [(0, .8), (True, .8), (2, -.1), (2, 1.1),
    (2, float('nan')), (2, float('inf')), (2, True)])
def test_greedy_invalid_parameters_even_empty(k, value):
    with pytest.raises(ValueError):
        rerank([], k, value, {})


@pytest.mark.parametrize('vectors', [{10: [1, 0]}, {10: [1], 20: [0, 1], 30: [0, 0]},
    {10: [float('nan'), 0], 20: [1, 0], 30: [0, 0]},
    {10: [2, 0], 20: [1, 0], 30: [0, 0]}])
def test_greedy_reject_vectors(vectors):
    with pytest.raises(ValueError):
        rerank(candidates(), 2, .8, vectors)


def test_greedy_reject_duplicate_ids():
    with pytest.raises(ValueError):
        rerank(candidates((10, 10)), 2, .8, {10: [1, 0]})


def test_ild_hand_unordered_pairs_short_missing_and_k():
    vectors = {10: [1, 0], 20: [1, 0], 30: [0, 1], 40: [0, 0]}
    assert ild_at_k([10, 20, 30], vectors) == pytest.approx(2/3)
    assert ild_at_k([10, 20, 30], vectors, 2) == 0.
    assert ild_at_k([30, 10, 20], vectors) == pytest.approx(2/3)
    assert ild_at_k([10, 40], vectors) == 1.
    assert ild_at_k([10], vectors) is None
    assert ild_at_k([], vectors) is None


def test_genre_coverage_fixed_catalog_denominator_and_na():
    vectors = {10: [1, 0, 0], 20: [1, 0, 0], 30: [0, 1, 0], 40: [0, 0, 0]}
    # 第三列虽在向量空间中，却在I_A中从未出现，分母应为2而非3。
    assert genre_coverage_at_k([10, 20], vectors) == .5
    assert genre_coverage_at_k([10, 30], vectors) == 1.
    assert genre_coverage_at_k([], vectors) == 0.
    assert genre_coverage_at_k([40], {40: [0, 0, 0]}) is None
    assert genre_coverage_at_k([], {}) is None


@pytest.mark.parametrize('metric', [ild_at_k, genre_coverage_at_k])
def test_diversity_reject_duplicate_unknown_and_bool_k(metric):
    for ids, k in [([10, 10], 20), ([99], 20), ([], True)]:
        with pytest.raises(ValueError):
            metric(ids, {10: [1, 0]}, k)
