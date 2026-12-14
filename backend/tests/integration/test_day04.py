"""Engineering tests use explicit synthetic tensors; no learner solution."""
from argparse import Namespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from moviereclab.artifacts import read_json, sha256, write_json
from moviereclab.day04 import execute, internal_split
from moviereclab.mf_store import load_mf, save_mf
from moviereclab.recsys.recall.mf import MF, MFRecall
from test_day02 import app as app
from test_day02 import prepared as prepared


def test_roundtrip_and_checksum(tmp_path):
    m = MFRecall(MF(1, 2, 3), [7], [10, 20])
    path = tmp_path/'package'
    save_mf(path, m, {'mapping_hash': 'synthetic'})
    loaded, _ = load_mf(path, {'mapping_hash': 'synthetic'})
    for k,v in m.model.state_dict().items():
        assert torch.equal(v, loaded.model.state_dict()[k])
    with pytest.raises(ValueError, match='version'):
        load_mf(path, {'mapping_hash': 'other'})
    with (path/'weights.npz').open('ab') as f:
        f.write(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        load_mf(path, {})


def test_reject_nonfinite_and_invalid_ids(tmp_path):
    m = MFRecall(MF(1, 2, 3), [7], [20, 10])
    with pytest.raises(ValueError, match='mapping'):
        save_mf(tmp_path/'invalid', m, {})
    m.item_ids = [10, 20]
    with torch.no_grad():
        m.model.item_bias.weight.fill_(float('nan'))
    with pytest.raises(ValueError, match='Nonfinite'):
        save_mf(tmp_path/'nan', m, {})


def test_revalidate_shapes_even_with_checksum(tmp_path):
    path = tmp_path/'package'
    save_mf(path, MFRecall(MF(1, 2, 3), [7], [10, 20]), {})
    with np.load(path/'weights.npz') as data:
        arrays = dict(data)
    arrays['item_bias.weight'] = np.zeros((3, 1), dtype=np.float32)
    np.savez(path/'weights.npz', **arrays)
    record = read_json(path/'manifest.json')
    record['files']['weights.npz'] = sha256(path/'weights.npz')
    write_json(path/'manifest.json', record)
    with pytest.raises(ValueError, match='shape'):
        load_mf(path, {})


def test_internal_split_never_splits_same_timestamp(tiny_frames):
    a = tiny_frames.ratings.copy()
    a.loc[a.index[-2:], 'event_time_utc'] = 90
    s = internal_split(a)
    assert set(s.windows['A'].event_time_utc).isdisjoint(s.windows['C'].event_time_utc)
    assert len(s.windows['A'])+len(s.windows['C']) == len(a)
    assert s.windows['B'].empty and s.windows['D'].empty


def test_train_failure_records_only_a(prepared, monkeypatch):
    import moviereclab.day04 as day04
    config, run = prepared
    captured = []
    def incomplete(a, *args):
        captured.append(a.copy())
        raise NotImplementedError('Day04 synthetic fixture')
    monkeypatch.setattr(day04, 'fit_with_validation', incomplete)
    with pytest.raises(NotImplementedError):
        execute(Namespace(command='train', prepare_run=run.path.name, device='cpu'), config)
    assert captured[0].equals(run.window('A'))
    path = next(config.artifacts.root.glob('runs/mf-*/manifest.json'))
    assert read_json(path)['error_code'] == 'learning_incomplete'
    assert read_json(path.parent/'resources.json')['status'] == 'failed'
    assert not (path.parent/'checkpoint').exists()


def test_missing_mf_model_is_503_and_health_reports_it(app):
    with TestClient(app) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        assert client.get('/api/health').json()['mf_status'] == 'not_selected'
        assert client.get('/api/admin/stages?strategy=mf').status_code == 503




def test_recall_filters_seen_ties_and_marks_cold_source(tiny_frames, monkeypatch):
    import moviereclab.recsys.recall.mf as mf
    from moviereclab.recsys.contracts import UserContext
    model = MFRecall(MF(1, 3, 2), [7], [10, 20, 30])
    monkeypatch.setattr(mf, 'score_all', lambda *args: torch.tensor([1., 1., 1.]))
    history = tiny_frames.ratings.iloc[:1].copy()
    context = UserContext(None, 99, history, 20)
    hits = model.recall(context, 10, 20)
    assert [h.movie_id for h in hits] == [20, 30]
    assert all(h.source == 'history_embedding' for h in hits)
    assert not hits[0].evidence
    with pytest.raises(ValueError, match='as_of'):
        model.recall(context, 10, 21)


def test_selection_refits_only_a_and_saves_selected_epochs(tmp_path, tiny_frames, monkeypatch):
    from types import SimpleNamespace

    import moviereclab.day04 as day04
    from moviereclab.config import MFConfig
    a = tiny_frames.ratings
    config = SimpleNamespace(seed=42, positive_threshold=4., mf=MFConfig(max_epochs=3))
    captured = []
    def init(frame, config, device):
        captured.append(frame.copy())
        return MFRecall(MF(1, 2, 2), [1], [10, 20]), {1: frozenset({10})}
    values = iter([.2, .4, .4])
    monkeypatch.setattr(day04, 'initialize_training', init)
    monkeypatch.setattr(day04, 'epoch_loader', lambda *args: [])
    monkeypatch.setattr(day04, 'train_epoch', lambda *args: .5)
    monkeypatch.setattr(day04, 'evaluate', lambda *args: ({'ndcg@20': next(values)}, []))
    day04.fit_with_validation(a, config, 'cpu', tmp_path, {})
    assert len(captured[0]) < len(a) and captured[1].equals(a)
    assert read_json(tmp_path/'selection.json')['selected_epochs'] == 2
    assert len(read_json(tmp_path/'training-curve.json')['refit']) == 2
    assert load_mf(tmp_path/'checkpoint', {})[1]['selected_epochs'] == 2


def test_loader_maps_raw_ids_and_excludes_saturated_users(monkeypatch):
    from types import SimpleNamespace

    import moviereclab.recsys.recall.mf as mf
    import pandas as pd
    from moviereclab.config import MFConfig
    a = pd.DataFrame({'user_raw_id': [7, 7, 9], 'movie_raw_id': [10, 20, 10]})
    recall = MFRecall(MF(2, 2, 2), [7, 9], [10, 20])
    observed = []
    def sampled(users, items, seen, seed):
        observed.append((users, items, seen, seed))
        return np.array([20], dtype=np.int64)
    monkeypatch.setattr(mf, 'sample_negative', sampled)
    loader = mf.epoch_loader(a, recall, {7: frozenset({10}), 9: frozenset({10})},
                            SimpleNamespace(seed=42, mf=MFConfig()), 1)
    u, pos, neg = next(iter(loader))
    assert (u.tolist(), pos.tolist(), neg.tolist()) == ([1], [0], [1])
    assert observed[0][0] == [9] and observed[0][2][7] == {10, 20}
