"""Day05工程检查仅使用固定合成夹具；不会把TODO学习验收变绿。"""

from argparse import Namespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from moviereclab.artifacts import read_json, sha256, write_json
from moviereclab.day05 import execute
from moviereclab.feature_store import load_features, save_features
from moviereclab.recsys.contracts import RecallHit, UserContext
from moviereclab.recsys.data.ranking_samples import SAMPLE_COLUMNS
from moviereclab.recsys.features.schema import FEATURE_COLUMNS, validate_features
from moviereclab.recsys.pipeline import Candidate, RecallPipeline
from test_day02 import app as app
from test_day02 import prepared as prepared


def test_feature_package_repeatable_and_rejects_corruption(tmp_path):
    samples = pd.DataFrame([[1, 10, 1, 1., False]], columns=SAMPLE_COLUMNS)
    features = pd.DataFrame(np.zeros((1, len(FEATURE_COLUMNS)), dtype='float32'),
                            columns=FEATURE_COLUMNS)
    hashes = []
    for name in ('one', 'two'):
        path = tmp_path/name
        path.mkdir()
        save_features(path, samples, features, {}, [], {'code_hash': 'synthetic'})
        loaded, matrix, record = load_features(path, {'code_hash': 'synthetic'})
        pd.testing.assert_frame_equal(loaded, samples)
        pd.testing.assert_frame_equal(matrix, features)
        hashes.append(record['files'])
    assert hashes[0] == hashes[1]
    with pytest.raises(ValueError, match='version'):
        load_features(path, {'code_hash': 'wrong'})
    with (path/'features.npy').open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        load_features(path, {})


def test_schema_rejects_order_dtype_and_nan():
    frame = pd.DataFrame(np.zeros((1, len(FEATURE_COLUMNS)), dtype='float32'),
                         columns=FEATURE_COLUMNS)
    for bad in (frame[frame.columns[::-1]], frame.astype('float64'), frame.assign(rrf_score=np.nan)):
        with pytest.raises(ValueError):
            validate_features(bad)


def test_features_shape_checked_even_with_valid_checksum(tmp_path):
    samples = pd.DataFrame([[1, 10, 0, .25, True]], columns=SAMPLE_COLUMNS)
    features = pd.DataFrame(np.zeros((1, len(FEATURE_COLUMNS)), dtype='float32'),
                            columns=FEATURE_COLUMNS)
    save_features(tmp_path, samples, features, {}, [], {})
    np.save(tmp_path/'features.npy', np.zeros((2, len(FEATURE_COLUMNS)), dtype='float32'))
    record = read_json(tmp_path/'manifest.json')
    record['files']['features.npy'] = sha256(tmp_path/'features.npy')
    write_json(tmp_path/'manifest.json', record)
    with pytest.raises(ValueError, match='shape'):
        load_features(tmp_path, {})


def test_failure_is_learning_incomplete_and_b_only(prepared, monkeypatch):
    import moviereclab.day05 as day05
    config, run = prepared
    monkeypatch.setattr(day05, 'load_routes', lambda *args: ({}, {}))
    accessed = []
    original = run.window
    def window(name):
        accessed.append(name)
        assert name in ('A', 'B')
        return original(name)
    monkeypatch.setattr(day05, 'PreparedRun', lambda *args: run)
    monkeypatch.setattr(run, 'window', window)
    def incomplete(*args):
        raise NotImplementedError('synthetic learning blocker')
    monkeypatch.setattr(day05, 'build_ranking_samples', incomplete)
    args = Namespace(command='build-ranking', prepare_run=run.path.name,
                     model_run='p', itemcf_model_run='i', mf_model_run='m')
    with pytest.raises(NotImplementedError):
        execute(args, config)
    path = next(config.artifacts.root.glob('runs/ranking-features-*/manifest.json'))
    assert read_json(path)['error_code'] == 'learning_incomplete'
    assert read_json(path)['status'] == 'failed' and accessed == ['A', 'B']
    assert not (path.parent/'features.npy').exists()


def test_pipeline_filter_fallback_and_counts(tiny_frames, monkeypatch):
    import moviereclab.recsys.pipeline as pipeline
    class Route:
        def recall(self, context, limit, as_of):
            return [RecallHit(m, 'synthetic', 1., r) for r, m in enumerate([10, 11, 12, 13], 1)]
    def fused(routes, limit):
        assert all([h.movie_id for h in hits] == [11] for hits in routes.values())
        return [Candidate(11, ('mf',), {'mf': 1.}, {'mf': 1}, 1/61)]
    monkeypatch.setattr(pipeline, 'fuse_rrf', fused)
    p = RecallPipeline({s: Route() for s in ('mf', 'itemcf', 'popularity')}, {10, 11, 12, 13}, 1, 3)
    context = UserContext(None, 1, tiny_frames.ratings.iloc[:1], 20)
    result, stages, report, _ = p.run(context, {10, 11, 13})
    assert [c.movie_id for c in result] == [11, 13]
    assert result[1].sources == ('fallback',) and result[1].fallback
    assert report['union_count'] == 1 and report['fallback_count'] == 1
    assert [s['stage'] for s in stages] == ['recall']*3+['fusion', 'fallback']


def test_api_fusion_missing_and_learner_blockers(app, monkeypatch):
    import moviereclab.recsys.pipeline as pipeline
    with TestClient(app) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        assert client.get('/api/admin/stages?strategy=fusion').status_code == 503
        with TestClient(app) as anonymous:
            assert anonymous.get('/api/admin/stages?strategy=fusion').status_code == 401
        service = app.state.recommendation
        service.model = service.itemcf_model = service.mf_model = object()
        def incomplete(*args, **kwargs):
            raise NotImplementedError('Day05 synthetic fixture')
        monkeypatch.setattr(pipeline.RecallPipeline, 'run', incomplete)
        response = client.get('/api/admin/stages?strategy=fusion')
        assert response.status_code == 503 and response.json()['code'] == 'learning_incomplete'




def test_build_dataset_freezes_a_and_preserves_nonrecalled_samples(prepared, monkeypatch, tmp_path):
    import moviereclab.day05 as day05
    config, run = prepared
    t_a = run.split_info['boundaries'][0]
    samples = pd.DataFrame([[1, 14, 1, 1., False]], columns=SAMPLE_COLUMNS)
    observed = []
    monkeypatch.setattr(day05, 'build_ranking_samples', lambda *args: samples)
    class BuilderFixture:
        item_stats = {14: {'rating_count': 1, 'positive_rate': .5}}
        def __init__(self, a, movies, routes, cutoff, versions, threshold):
            assert a.equals(run.window('A')) and cutoff == t_a
        def transform(self, context, candidates, version, runs):
            assert context.as_of == t_a and context.history.event_time_utc.max() < t_a
            assert [c.movie_id for c in candidates] == [14] and candidates[0].sources == ()
            observed.append(context)
            return pd.DataFrame(np.zeros((1, len(FEATURE_COLUMNS)), dtype='float32'),
                                columns=FEATURE_COLUMNS)
    class PipelineFixture:
        def __init__(self, *args):
            pass
        def run(self, context):
            return [], [], {}, {s: [] for s in ('mf', 'itemcf', 'popularity')}
    monkeypatch.setattr(day05, 'FeatureBuilder', BuilderFixture)
    monkeypatch.setattr(day05, 'RecallPipeline', PipelineFixture)
    monkeypatch.setattr(day05, 'fuse_rrf', lambda *args: [])
    day05.build_dataset(run, config, {}, 'synthetic', tmp_path, {})
    loaded, _, record = load_features(tmp_path, {})
    assert loaded.label.tolist() == [1] and len(observed) == 1
    assert record['sample_counts']['positive'] == 1


def test_fusion_http_cli_parity_sources_and_stage_counts(app, monkeypatch):
    import moviereclab.recsys.pipeline as pipeline
    from test_day02 import login
    service = app.state.recommendation
    service.model = service.itemcf_model = service.mf_model = object()
    service.model_run, service.itemcf_model_run, service.mf_model_run = 'p', 'i', 'm'
    candidate = Candidate(18, ('itemcf', 'mf'), {'itemcf': 0., 'mf': -2.},
                          {'itemcf': 1, 'mf': 2}, 1/61+1/62)
    stages = [{'stage': 'fusion', 'source': 'rrf', 'requested': 400, 'returned': 1}]
    def fixture_run(self, context, allowed):
        assert context.dataset_user_id == 1 and context.history.event_time_utc.max() < context.as_of
        assert 18 in allowed
        return [candidate], list(stages), {'fallback_count': 0}, {}
    monkeypatch.setattr(pipeline.RecallPipeline, 'run', fixture_run)
    with TestClient(app) as client:
        login(client)
        from test_day02 import promote
        promote(client)
        client.put('/api/me/demo-profile', json={'ml_user_id': 1})
        response = client.get('/api/admin/stages?strategy=fusion&k=10')
        assert response.status_code == 200
        result = response.json()
        assert result['items'] == service.recommend(user_id=1, k=10, strategy='fusion')['items']
        assert result['items'][0]['source_scores'] == {'itemcf': 0., 'mf': -2.}
        assert [s['stage'] for s in result['stages']] == ['fusion', 'topk']
        assert client.get('/api/admin/stages?strategy=fusion&user_id=1').status_code == 422




def test_load_routes_checks_expected_identity_and_catalogs(prepared, monkeypatch):
    from types import SimpleNamespace

    import moviereclab.day05 as day05
    config, run = prepared
    catalog = {int(m) for m in run.mapping['movie_to_index']}
    calls = []
    def loader(path, expected):
        calls.append(expected)
        assert expected['mapping_hash'] == run.identity['mapping_hash']
        assert expected['positive_threshold'] == config.positive_threshold
        return SimpleNamespace(counts=dict.fromkeys(catalog), neighbors=dict.fromkeys(catalog),
                               item_ids=list(catalog)), {}
    for name in ('load_model', 'load_itemcf', 'load_mf'):
        monkeypatch.setattr(day05, name, loader)
    monkeypatch.setattr(day05, 'sha256', lambda *args: 'synthetic')
    models, lineage = day05.load_routes(config, run, {'popularity': 'p', 'itemcf': 'i', 'mf': 'm'})
    assert set(models) == set(lineage) == {'popularity', 'itemcf', 'mf'} and len(calls) == 3
    with pytest.raises(ValueError, match='Explicit'):
        day05.load_routes(config, run, {})
