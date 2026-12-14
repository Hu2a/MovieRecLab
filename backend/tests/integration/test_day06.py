"""Day06工程边界；直接构造小型包/替身，不替学习者完成算法。"""

from argparse import Namespace
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from moviereclab.artifacts import read_json, sha256, write_json
from moviereclab.day06 import execute
from moviereclab.feature_store import save_features
from moviereclab.ranking_store import load_ranking, save_ranking
from moviereclab.recsys.contracts import UserContext
from moviereclab.recsys.features.schema import FEATURE_COLUMNS
from moviereclab.recsys.pipeline import Candidate
from moviereclab.recsys.ranking.coarse_lr import CoarseLR
from moviereclab.recsys.ranking.features import (
    COARSE_COLUMNS,
    FINE_COLUMNS,
    history_scores,
    validate_rank_features,
)
from moviereclab.recsys.ranking.fine_lgbm import FineLGBM
from moviereclab.recsys.ranking.pipeline import RankedCandidate, RankingPipeline
from test_day02 import app as app
from test_day02 import prepared as prepared


def synthetic_models():
    n = len(COARSE_COLUMNS)
    coarse = CoarseLR(np.zeros(n), np.ones(n), np.zeros(n), .25)
    frame = pd.DataFrame(np.zeros((4, len(FINE_COLUMNS))), columns=FINE_COLUMNS)
    booster = lgb.train({'objective': 'binary', 'verbosity': -1, 'num_threads': 1},
        lgb.Dataset(frame, label=[0, 1, 0, 1]), num_boost_round=1)
    return coarse, FineLGBM(booster)


def test_package_roundtrip_versions_and_corruption(tmp_path):
    coarse, fine = synthetic_models()
    save_ranking(tmp_path, coarse, fine, {'run_id': 'synthetic', 'code_hash': 'current'})
    loaded, tree, record = load_ranking(tmp_path, {'code_hash': 'current'})
    np.testing.assert_array_equal(coarse.coef, loaded.coef)
    assert coarse.intercept == loaded.intercept
    x = np.zeros((2, len(FINE_COLUMNS)))
    np.testing.assert_array_equal(tree.booster.predict(x), fine.booster.predict(x))
    assert record['rank_schema']['score_type'] == 'sampled_preference'
    with pytest.raises(ValueError, match='version'):
        load_ranking(tmp_path, {'code_hash': 'old'})
    with (tmp_path/'fine.txt').open('a') as f:
        f.write('bad')
    with pytest.raises(ValueError, match='checksum'):
        load_ranking(tmp_path, {})


def test_lr_only_and_semantically_invalid_parameters(tmp_path):
    coarse, _ = synthetic_models()
    save_ranking(tmp_path, coarse, None, {})
    assert load_ranking(tmp_path, {})[1] is None
    with np.load(tmp_path/'coarse.npz') as data:
        arrays = dict(data)
    arrays['scale'] = np.zeros_like(arrays['scale'])
    np.savez(tmp_path/'coarse.npz', **arrays)
    record = read_json(tmp_path/'manifest.json')
    record['files']['coarse.npz'] = sha256(tmp_path/'coarse.npz')
    write_json(tmp_path/'manifest.json', record)
    with pytest.raises(ValueError, match='scale'):
        load_ranking(tmp_path, {})


@pytest.mark.parametrize('bad', ['order', 'nan', 'dtype'])
def test_rank_schema_rejects_bad_input(bad):
    x = pd.DataFrame(np.zeros((2, len(COARSE_COLUMNS)), dtype=np.float32), columns=COARSE_COLUMNS)
    if bad == 'order':
        x = x[x.columns[::-1]]
    elif bad == 'nan':
        x.iloc[0, 0] = np.nan
    else:
        x = x.astype('float64')
    with pytest.raises(ValueError):
        validate_rank_features(x, 'coarse')


def test_history_embedding_uses_visible_item_mean(tiny_frames):
    import torch
    from moviereclab.recsys.recall.mf import MF, MFRecall
    model = MF(1, 2, 2)
    with torch.no_grad():
        model.item_vectors.weight[:] = torch.tensor([[1., 2.], [3., 4.]])
        model.user_vectors.weight[:] = 999.
        model.item_bias.weight[:] = 999.
    mf = MFRecall(model, [1], [10, 11], 4.)
    context = UserContext(None, 1, tiny_frames.ratings.iloc[:1], 20)
    values = history_scores(context, [Candidate(11, (), {}, {}, 0.)], mf)
    np.testing.assert_allclose(values, [11.])


def test_stage_switches_preserve_input_and_do_not_rescore_disabled(tiny_frames, monkeypatch):
    import moviereclab.recsys.ranking.pipeline as module
    candidates = [Candidate(m, ('mf',), {'mf': 1.}, {'mf': r}, .1)
                  for r, m in enumerate((10, 11, 12), 1)]
    class Builder:
        routes = {'mf': object()}
        def transform(self, context, values, *args):
            return pd.DataFrame(np.zeros((len(values), len(FEATURE_COLUMNS)), dtype=np.float32),
                                columns=FEATURE_COLUMNS)
    class Model:
        def __init__(self):
            self.calls = []
        def score(self, x):
            self.calls.append(len(x))
            return np.linspace(.9, .1, len(x))
    # 仅合成传输测试，固定替身不验证/实现学习者公式。
    monkeypatch.setattr(module, 'select_features', lambda x, *args: x)
    monkeypatch.setattr(module, 'history_scores', lambda context, c, mf: np.zeros(len(c)))
    monkeypatch.setattr(module, 'rank_candidates', lambda c, s, limit:
        [RankedCandidate(v, float(s[i]), i+1) for i, v in enumerate(c[:limit])])
    coarse, fine = Model(), Model()
    pipeline = RankingPipeline(None, Builder(), coarse, fine, {}, 2, 1)
    context = UserContext(None, 1, tiny_frames.ratings, 20)
    full = pipeline.run(context, candidates=candidates, report={})
    assert [s['returned'] for s in full[1]] == [3, 2, 1]
    assert coarse.calls == [3] and fine.calls == [2]
    assert full[0][0] is candidates[0] and len(candidates) == 3
    pipeline.run(context, candidates=candidates, coarse_enabled=False)
    assert coarse.calls == [3] and fine.calls == [2, 3]
    with pytest.raises(ValueError):
        pipeline.run(context, candidates=candidates, coarse_enabled=False, fine_enabled=False)


def test_api_unavailable_and_invalid_switches(app, monkeypatch):
    service = app.state.recommendation
    with TestClient(app) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        assert client.get('/api/health').json()['ranking_status'] == 'not_selected'
        assert client.get('/api/admin/stages?strategy=ranking').status_code == 503
        assert client.get('/api/admin/stages?strategy=ranking&coarse_enabled=false&fine_enabled=false').status_code == 422
        assert client.get('/api/admin/stages?strategy=ranking&fine_enabled=invalid').status_code == 422
        def incomplete(*args, **kwargs):
            raise NotImplementedError('synthetic Day06 blocker')
        monkeypatch.setattr(service, '_recommend_fusion', incomplete)
        response = client.get('/api/admin/stages?strategy=ranking')
        assert response.status_code == 503 and response.json()['code'] == 'learning_incomplete'




def test_ranking_http_service_parity_and_stage_switch_forwarding(app):
    service = app.state.recommendation
    service.model = service.itemcf_model = service.mf_model = object()
    service.ranking_model_run = 'synthetic-rank'
    calls = []
    def run(context, permitted, coarse_enabled, fine_enabled):
        calls.append((coarse_enabled, fine_enabled))
        assert 18 in permitted
        candidate = Candidate(18, ('mf',), {'mf': 2.}, {'mf': 1}, .01)
        details = {18: {'fine': .8}} if fine_enabled else {18: {'coarse': .6}}
        stage = 'fine' if fine_enabled else 'coarse'
        return [candidate], [{'stage': stage, 'source': 'synthetic', 'requested': 80,
            'returned': 1, 'input_count': 1, 'elapsed_ms': 1.,
            'candidates': [{'movie_raw_id': 18, 'score': .8, 'rank': 1}]}], {
                'fallback_count': 0}, details, f'{stage}_sampled_preference'
    service.ranking_pipeline = SimpleNamespace(run=run)
    with TestClient(app) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        data = client.get('/api/admin/stages?strategy=ranking&coarse_enabled=false').json()
        direct = service.recommend(strategy='ranking', coarse_enabled=False)
        assert data['items'] == direct['items'] and data['stages'] == direct['stages']
        assert data['items'][0]['raw_id'] == 18
        assert data['items'][0]['ranking_scores'] == {'fine': .8}
        assert data['items'][0]['source_scores'] == {'mf': 2.}
        assert calls == [(False, True), (False, True)]
        coarse = client.get('/api/admin/stages?strategy=ranking&fine_enabled=false').json()
        assert coarse['items'][0]['score_type'] == 'coarse_sampled_preference'
        assert calls[-1] == (True, False)




def test_failed_training_records_learning_blocker_and_no_d(prepared, monkeypatch):
    import moviereclab.day06 as day06
    config, run = prepared
    accessed = []
    original = run.window
    def window(name):
        accessed.append(name)
        assert name != 'D'
        return original(name)
    monkeypatch.setattr(run, 'window', window)
    monkeypatch.setattr(day06, 'PreparedRun', lambda *args: run)
    monkeypatch.setattr(day06, 'load_routes', lambda *args: ({}, {}))
    def incomplete(*args):
        run.window('A')
        raise NotImplementedError('synthetic fit blocker')
    monkeypatch.setattr(day06, 'train_models', incomplete)
    args = Namespace(command='train-ranking', prepare_run=run.path.name,
        model_run='p', itemcf_model_run='i', mf_model_run='m')
    with pytest.raises(NotImplementedError):
        execute(args, config)
    path = next(config.artifacts.root.glob('runs/ranking-model-*/manifest.json'))
    assert read_json(path)['error_code'] == 'learning_incomplete'
    assert read_json(path)['status'] == 'failed' and accessed == ['A']
    assert not (path.parent/'coarse.npz').exists()
    assert read_json(path.parent/'resources.json')['status'] == 'failed'


def test_train_entry_rejects_wrong_feature_version_before_fit(prepared):
    config, run = prepared
    config.feature_version = 'wrong'
    with pytest.raises(ValueError, match='feature_version'):
        execute(SimpleNamespace(prepare_run=run.path.name), config)


def test_real_training_orchestrator_consumes_checked_b_package(prepared, monkeypatch):
    from pathlib import Path

    from moviereclab.day06 import ranking_identity, train_models
    from moviereclab.recsys.data.ranking_samples import SAMPLE_COLUMNS

    config, run = prepared
    runs = {'popularity': 'p', 'itemcf': 'i', 'mf': 'm'}
    identity = ranking_identity(config, run, runs, {})
    path = config.artifacts.root/'runs'/'features-test'
    path.mkdir()
    samples = pd.DataFrame([[1, 10, 1, 1., False], [1, 11, 0, .25, True]], columns=SAMPLE_COLUMNS)
    base = pd.DataFrame(np.zeros((2, len(FEATURE_COLUMNS)), dtype=np.float32), columns=FEATURE_COLUMNS)
    record = {**identity, 'run_id': path.name, 'prepare_run': run.path.name, 'fit_window': 'A',
        'label_window': 'B', 'feature_as_of': run.split_info['boundaries'][0],
        'config': config.model_dump(mode='json')}
    save_features(path, samples, base, {}, [], record)
    def select(frame, *args):
        return frame.loc[:, COARSE_COLUMNS]
    def fit(frame, labels, weights, *args):
        assert list(labels) == [1, 0] and list(weights) == [1., .25]
        n = len(COARSE_COLUMNS)
        return CoarseLR(np.zeros(n), np.ones(n), np.zeros(n), .1)
    monkeypatch.setattr('moviereclab.day06.select_features', select)
    monkeypatch.setattr(CoarseLR, 'fit', fit)
    monkeypatch.setattr(CoarseLR, 'score', lambda self, frame: np.full(len(frame), .5))
    args = Namespace(feature_run=path.name, prepare_run=run.path.name, ranker='lr',
        ranking_config=Path(__file__).resolve().parents[3]/'configs/experiments/ranking.yaml')
    output = config.artifacts.root/'runs'/'rank-test'
    output.mkdir()
    model_record = {**identity, 'run_id': output.name}
    train_models(config, run, {}, args, identity, output, model_record)
    coarse, fine, loaded = load_ranking(output, identity)
    assert coarse is not None and fine is None
    assert loaded['feature_manifest_sha256'] == sha256(path/'manifest.json')
    # 校验先于fit：同一包被篡改后即使矩阵可读也不得继续训练。
    with (path/'features.npy').open('ab') as stream:
        stream.write(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        train_models(config, run, {}, args, identity, output, model_record)


def test_c_comparison_reuses_candidates_and_keeps_missed_truth():
    from moviereclab.day06 import compare_rankers
    from moviereclab.recsys.contracts import RATING_COLUMNS, TimeSplit

    a = pd.DataFrame([['ml-1m', 1, 10, 5., 1, 1],
        ['ml-1m', 2, 20, 5., 2, 2], ['ml-1m', 2, 30, 5., 3, 3]], columns=RATING_COLUMNS)
    c = pd.DataFrame([['ml-1m', 1, 20, 5., 25, 4]], columns=RATING_COLUMNS)
    split = TimeSplit({'A': a, 'B': a.iloc[:0], 'C': c, 'D': a.iloc[:0]}, (10, 20, 30), 'tiny')
    candidates = [Candidate(m, ('mf',), {'mf': 1.}, {'mf': r}, .01)
                  for r, m in enumerate((20, 30), 1)]
    calls = []
    class Retrieval:
        def run(self, context):
            calls.append('recall')
            return candidates, [], {}, {}
    class Pipeline:
        retrieval, coarse, fine = Retrieval(), object(), object()
        def run(self, context, **kwargs):
            assert kwargs['candidates'] is candidates
            coarse, fine = kwargs['coarse_enabled'], kwargs['fine_enabled']
            calls.append((coarse, fine))
            # 合成夹具：粗排故意删掉唯一正例20，以验证它不会消失于真值分母。
            selected = [candidates[1]] if coarse else [candidates[0]]
            stages = []
            for stage, enabled in (('coarse', coarse), ('fine', fine)):
                if enabled:
                    stages.append({'stage': stage, 'elapsed_ms': 1.,
                        'candidates': [{'movie_raw_id': s.movie_id} for s in selected]})
            return selected, stages, {}, {}, ''
    summary, rows, paired = compare_rankers(Pipeline(), split, 4.)
    assert calls == ['recall', (True, False), (False, True), (True, True)]
    assert summary['rrf']['recall@20'] == 1. and summary['full']['recall@20'] == 0.
    assert rows['full'][0]['relevant_count'] == 1
    assert rows['full'][0]['coarse_positive_lost'] == 1
    assert summary['full']['positive_loss'] == {'coarse': 1, 'fine': 0}
    assert paired['full'][0]['ndcg@20_delta'] == -1.
