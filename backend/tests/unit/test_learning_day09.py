import numpy as np
import pandas as pd
import pytest
from moviereclab.recsys.contracts import TimeSplit
from moviereclab.recsys.evaluation.experiments import (
    activity_group,
    build_window_queries,
    paired_bootstrap,
    source_diagnostics,
    stage_positive_loss,
)

pytestmark = [pytest.mark.learning, pytest.mark.day09]


def test_window_queries():
    def frame(rows):
        return pd.DataFrame(rows, columns=['user_raw_id','movie_raw_id','rating','event_time_utc'])
    split = TimeSplit({'A': frame([(1, 10, 5, 1), (2, 20, 1, 2), (2, 30, 5, 3)]),
        'B': frame([(1, 20, 1, 11)]), 'C': frame([(1, 30, 5, 21)]),
        'D': frame([(1, 30, 5, 31), (1, 10, 5, 32), (3, 20, 5, 33)])}, (10,20,30), 's')
    c = build_window_queries(split, 4, 'C')
    assert c[0].context.as_of == 20 and c[0].relevant == {30}
    d = build_window_queries(split, 4, 'D')
    assert d[0].context.as_of == 30 and not d[0].relevant
    assert d[0].candidate_count == 0
    assert d[1].cold_user and d[1].relevant == {20}
    assert d[1].context.account_id is None
    with pytest.raises(ValueError):
        build_window_queries(split, 4, 'B')


def test_paired_bootstrap():
    a = [{'user_id': 1, 'value': 0.}, {'user_id': 2, 'value': .5}]
    b = [{'user_id': 2, 'value': .75}, {'user_id': 1, 'value': .25}]
    result = paired_bootstrap(a, b)
    assert result == {'users': 2, 'delta': .25, 'relative': 1., 'ci95': [.25, .25]}
    assert paired_bootstrap([], [])['ci95'] is None
    assert paired_bootstrap([{'user_id': 1, 'value': 0}],
                            [{'user_id': 1, 'value': .5}])['relative'] is None
    assert paired_bootstrap(a, b, seed=7) == paired_bootstrap(a, b, seed=7)


@pytest.mark.parametrize('case', ['duplicate', 'missing', 'nan', 'eligibility', 'repeats'])
def test_paired_reject(case):
    a = [{'user_id': 1, 'value': 0.}]
    b = [{'user_id': 1, 'value': 1.}]
    if case == 'duplicate':
        b *= 2
    if case == 'missing':
        b = []
    if case == 'nan':
        b[0]['value'] = np.nan
    if case == 'eligibility':
        b[0]['value'] = None
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, repeats=0 if case == 'repeats' else 1000)


@pytest.mark.parametrize(('n','group'), [(0,'zero'),(1,'low'),(10,'low'),(11,'medium'),
                                         (50,'medium'),(51,'high')])
def test_activity(n, group):
    a = pd.DataFrame([(1, m, 4) for m in range(n)] * 2 + [(1,999,1)],
                     columns=['user_raw_id','movie_raw_id','rating'])
    assert activity_group(a, 1) == group


def test_sources():
    result = source_diagnostics({'a': [1,1,2], 'b': [2,3]}, {1,2,4})
    assert result['a'] == {'hits': 2, 'unique_hits': 1, 'overlap': {'a': 2, 'b': 1}}
    assert result['b']['unique_hits'] == 0
    assert source_diagnostics({}, {1}) == {}


def test_stage_loss():
    assert stage_positive_loss([1,2,3], [3,2], {1,3,9}) == {
        'before_hits': 2, 'after_hits': 1, 'lost_ids': [1]}
    with pytest.raises(ValueError):
        stage_positive_loss([1], [2], {1})
