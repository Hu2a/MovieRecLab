"""Day07传输、权限、同池评估与失败记录；替身仅供合成工程检查。"""

from argparse import Namespace
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from moviereclab.artifacts import read_json, sha256, write_json
from moviereclab.day07 import CONTENT_FILES, LAMBDAS, compare_mmr, execute, load_comparison
from moviereclab.recsys.contracts import RATING_COLUMNS, TimeSplit
from moviereclab.recsys.pipeline import Candidate
from moviereclab.recsys.rerank.mmr import genre_vectors, rerank
from test_day02 import app as app
from test_day02 import login
from test_day02 import prepared as prepared


def test_genre_catalog_matches_day05_and_preserves_missing():
    frame = pd.DataFrame({'movie_raw_id': [1, 2, 3],
                          'genres': ['Children|Comedy', "Children's|Comedy", '(no genres listed)']})
    vectors = genre_vectors(frame)
    assert (vectors[1] == vectors[2]).all() and vectors[1].sum() == 2
    assert vectors[3].sum() == 0


def test_validated_catalog_is_independent_readonly_and_reused():
    import numpy as np
    from moviereclab.recsys.rerank.mmr import GenreCatalog, validate_vectors
    source = {10: np.array([1., 0.])}
    catalog = GenreCatalog(source)
    source[10][0] = 0.
    assert catalog[10][0] == 1.
    assert validate_vectors(catalog) is catalog
    with pytest.raises(ValueError):
        catalog[10][0] = 0.
    with pytest.raises(ValueError):
        catalog[10].setflags(write=True)
    with pytest.raises(TypeError):
        catalog[20] = np.array([0., 1.])


def test_validated_catalog_rejects_invalid_values_before_reuse():
    from moviereclab.recsys.rerank.mmr import GenreCatalog
    for vectors in ({10: [float('nan'), 0.]}, {10: [2., 0.]}, {10: [1.], 20: [1., 0.]}):
        with pytest.raises(ValueError):
            GenreCatalog(vectors)


def test_scaffold_keeps_explicit_learning_blocker():
    # 练习完成后这里也应通过；仅空输入无法决定是否整个算法正确。
    try:
        assert rerank([], 20, .8, {}) == []
    except NotImplementedError as exc:
        assert 'Day07 exercise3' in str(exc)


@pytest.mark.parametrize('query', ['mmr_lambda=-.1', 'mmr_lambda=1.1', 'mmr_lambda=nan',
    'mmr_lambda=inf', 'mmr_lambda=abc', 'coarse_enabled=false&fine_enabled=false'])
def test_mmr_invalid_api_422_before_model_load(app, query):
    with TestClient(app) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        assert client.get('/api/admin/stages?strategy=mmr&'+query).status_code == 422




def test_mmr_unavailable_and_learning_incomplete(app, monkeypatch):
    with TestClient(app) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        assert client.get('/api/admin/stages?strategy=mmr').status_code == 503
        assert client.get('/api/admin/stages?strategy=ranking&mmr_lambda=.8').status_code == 422
        def incomplete(*args, **kwargs):
            raise NotImplementedError('synthetic Day07 blocker')
        monkeypatch.setattr(app.state.recommendation, '_recommend_fusion', incomplete)
        response = client.get('/api/admin/stages?strategy=mmr')
        assert response.status_code == 503
        assert response.json()['code'] == 'learning_incomplete'




def test_mmr_http_service_parity_provenance_and_lambda_forwarding(app, monkeypatch):
    service = app.state.recommendation
    service.model = service.itemcf_model = service.mf_model = object()
    service.ranking_model_run = 'synthetic-ranking'
    candidate = Candidate(10, ('mf',), {'mf': 2.}, {'mf': 1}, .01)
    def run(*args):
        return [candidate], [], {'fallback_count': 0}, {10: {'fine': .9}}, 'fine_sampled_preference'
    service.ranking_pipeline = SimpleNamespace(run=run)
    calls = []
    def apply(pool, vectors, k, value):
        calls.append((k, value))
        assert pool == [candidate] and 10 in vectors
        detail = {'rank': 1, 'original_rank': 1, 'relevance': 1., 'redundancy': 0.,
                  'mmr_score': value, 'genre_missing': False}
        return pool, {'stage': 'mmr', 'source': 'synthetic', 'requested': k, 'returned': 1,
            'input_count': 1, 'elapsed_ms': 1., 'lambda_value': value,
            'genre_missing_count': 0, 'candidates': [{'movie_raw_id': 10, 'score': value,
                                                     **detail}]}, {10: detail}
    monkeypatch.setattr('moviereclab.recsys.rerank.mmr.apply_mmr', apply)
    with TestClient(app) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        data = client.get('/api/admin/stages?strategy=mmr&mmr_lambda=.2').json()
        direct = service.recommend(strategy='mmr', mmr_lambda=.2)
        assert data['items'] == direct['items'] and data['stages'] == direct['stages']
        assert data['items'][0]['raw_id'] == 10
        assert data['items'][0]['ranking_scores'] == {'fine': .9}
        assert data['items'][0]['source_scores'] == {'mf': 2.}
        assert data['items'][0]['rerank']['mmr_score'] == .2
        assert data['items'][0]['score_type'] == 'mmr_objective'
        assert calls == [(20, .2), (20, .2)]


def comparison_package(root, run_id='mmr-evaluation-synthetic'):
    path = root/'runs'/run_id
    path.mkdir(parents=True)
    summary = {f'lambda_{v:g}': {'lambda_value': v, 'ndcg@20': .2, 'recall@20': .1,
        'ild@20': .3, 'genre_coverage@20': .5} for v in LAMBDAS}
    write_json(path/'comparison.json', summary)
    for name in CONTENT_FILES-{'comparison.json'}:
        (path/name).write_text('{}', encoding='utf-8')
    record = dict.fromkeys(('dataset_id', 'prepare_run', 'ranking_model_run', 'code_hash',
        'lock_hash', 'split_id', 'selection', 'latency_protocol'), 'synthetic')
    record.update(status='success', kind='mmr_evaluation', run_id=run_id, label_window='C',
                  files={name: sha256(path/name) for name in CONTENT_FILES})
    write_json(path/'manifest.json', record)
    return path




def test_experiment_reader_checks_success_hashes_and_no_local_config(tmp_path):
    path = comparison_package(tmp_path)
    data = load_comparison(tmp_path, path.name)
    assert 'config' not in data['manifest'] and len(data['comparison']) == 4
    with pytest.raises(ValueError):
        load_comparison(tmp_path, '../bad')
    with (path/'comparison.json').open('a') as f:
        f.write('bad')
    with pytest.raises(ValueError, match='checksum'):
        load_comparison(tmp_path, path.name)


def test_admin_comparison_permissions_and_failure(app):
    with TestClient(app) as client:
        assert client.get('/api/admin/experiments?run_id=bad').status_code == 401
        login(client, 'day07qa')
        assert client.get('/api/admin/experiments?run_id=bad').status_code == 403
        with app.state.store.connect() as db:
            db.execute("UPDATE accounts SET role='admin' WHERE username_norm='day07qa'")
        path = comparison_package(app.state.recommendation.config.artifacts.root)
        assert client.get('/api/admin/experiments', params={'run_id': path.name}).status_code == 200
        record = read_json(path/'manifest.json')
        record['status'] = 'failed'
        write_json(path/'manifest.json', record)
        assert client.get('/api/admin/experiments', params={'run_id': path.name}).status_code == 422


def test_comparison_caches_same_pool_full_truth_and_all_query_diversity(monkeypatch):
    import moviereclab.day07 as day07
    a = pd.DataFrame([['ml-1m', 1, 10, 5., 1, 1], ['ml-1m', 2, 20, 5., 2, 2],
        ['ml-1m', 2, 30, 5., 3, 3]], columns=RATING_COLUMNS)
    c = pd.DataFrame([['ml-1m', 1, 20, 5., 25, 4], ['ml-1m', 3, 30, 2., 26, 5]],
                     columns=RATING_COLUMNS)
    split = TimeSplit({'A': a, 'B': a.iloc[:0], 'C': c}, (10, 20, 30), 'tiny')
    pool = [Candidate(30, ('mf',), {'mf': 1.}, {'mf': 1}, .1)]
    calls = []
    def run(context):
        calls.append(context.dataset_user_id)
        assert context.as_of == 20 and (context.history.event_time_utc < 20).all()
        return pool, [], {}, {}, ''
    def apply(values, vectors, k, value):
        assert values is pool
        return pool, {'elapsed_ms': 1., 'stage': 'mmr', 'candidates': [{'movie_raw_id': 30}]}, {
            30: {'genre_missing': False}}
    monkeypatch.setattr(day07, 'apply_mmr', apply)
    monkeypatch.setattr(day07, 'ild_at_k', lambda *args: None)
    monkeypatch.setattr(day07, 'genre_coverage_at_k', lambda *args: .5)
    summary, rows = compare_mmr(SimpleNamespace(run=run), split,
        {10: [1, 0], 20: [1, 0], 30: [0, 1]}, 4.)
    assert calls == [1, 3]  # 两个用户各完整排序一次，非四次。
    assert summary['lambda_1']['eligible_users'] == 1
    assert summary['lambda_1']['recall@20'] == 0.
    assert rows['lambda_1'][0]['relevant_count'] == 1  # 未召回正例20仍在分母。
    assert summary['lambda_1']['ild_users@20'] == 0
    assert summary['lambda_1']['genre_coverage_users@20'] == 2


def test_failed_evaluation_records_blocker_without_d(prepared, monkeypatch):
    import moviereclab.day07 as day07
    config, run = prepared
    accesses = []
    original = run.window
    def window(name):
        accesses.append(name)
        assert name != 'D'
        return original(name)
    monkeypatch.setattr(run, 'window', window)
    monkeypatch.setattr(day07, 'PreparedRun', lambda *args: run)
    monkeypatch.setattr(day07, 'load_routes', lambda *args: ({}, {}))
    monkeypatch.setattr(day07, 'load_ranking', lambda *args: (object(), object(), {}))
    monkeypatch.setattr(day07, 'make_pipeline', lambda *args: object())
    def incomplete(*args):
        raise NotImplementedError('synthetic Day07 blocker')
    monkeypatch.setattr(day07, 'compare_mmr', incomplete)
    args = Namespace(prepare_run=run.path.name, ranking_model_run='synthetic-ranking',
        model_run='p', itemcf_model_run='i', mf_model_run='m', disable_coarse=False, disable_fine=False)
    path = config.artifacts.root/'runs'/args.ranking_model_run
    path.mkdir()
    write_json(path/'manifest.json', {})
    with pytest.raises(NotImplementedError):
        execute(args, config)
    record_path = next(config.artifacts.root.glob('runs/mmr-evaluation-*/manifest.json'))
    record = read_json(record_path)
    assert record['status'] == 'failed' and record['error_code'] == 'learning_incomplete'
    assert read_json(record_path.parent/'resources.json')['status'] == 'failed'
    assert accesses == ['A', 'B', 'C']
    assert 'files' not in record


def test_successful_evaluation_finalizes_hashes_after_resources(prepared, monkeypatch):
    import moviereclab.day07 as day07
    config, run = prepared
    monkeypatch.setattr(day07, 'PreparedRun', lambda *args: run)
    monkeypatch.setattr(day07, 'load_routes', lambda *args: ({}, {}))
    monkeypatch.setattr(day07, 'load_ranking', lambda *args: (object(), object(), {}))
    monkeypatch.setattr(day07, 'make_pipeline', lambda *args: object())
    summary = {f'lambda_{v:g}': {'lambda_value': v, 'ndcg@20': None, 'recall@20': None,
        'ild@20': None, 'genre_coverage@20': None} for v in LAMBDAS}
    monkeypatch.setattr(day07, 'compare_mmr', lambda *args: (summary, {}))
    args = Namespace(prepare_run=run.path.name, ranking_model_run='synthetic-ranking',
        model_run='p', itemcf_model_run='i', mf_model_run='m', disable_coarse=False, disable_fine=False)
    path = config.artifacts.root/'runs'/args.ranking_model_run
    path.mkdir()
    write_json(path/'manifest.json', {})
    assert execute(args, config) == 0
    record_path = next(config.artifacts.root.glob('runs/mmr-evaluation-*/manifest.json'))
    record = read_json(record_path)
    assert record['status'] == 'success'
    assert set(record['files']) == CONTENT_FILES
    assert record['files']['resources.json'] == sha256(record_path.parent/'resources.json')
    data = load_comparison(config.artifacts.root, record_path.parent.name)
    assert data['comparison'] == summary
