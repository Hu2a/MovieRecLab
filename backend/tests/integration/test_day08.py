"""Day08工程测试仅用显式单字段状态替身；完整偏好需通过learning。"""
# ruff: noqa: F811 -- pytest复用fixture名称

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from moviereclab.services import profile
from moviereclab.services.interactions import apply_event, read_snapshot
from test_day02 import app, login, prepared  # noqa: F401

pytestmark = pytest.mark.day08


@pytest.fixture
def like_only(monkeypatch):
    def fake(state, kind, value):
        assert kind == 'like' and type(value) is bool
        return replace(state, liked=value)
    monkeypatch.setattr(profile, 'reduce_state', fake)


def event(client, key='qa-1', value=True, **extra):
    return client.post('/api/interactions', json={
        'movie_id': 1, 'kind': 'like', 'value': value, 'idempotency_key': key, **extra})


def test_auth_own_state_and_extra_identity_rejected(app):
    with TestClient(app) as a:
        assert event(a).status_code == 401
        assert a.get('/api/me/profile').status_code == 401
        login(a, 'day08auth')
        assert event(a, account_id=2).status_code == 422
        assert a.get('/api/me/interactions/9999').status_code == 404
        assert a.get('/api/me/interactions/1').json()['state'] == {
            'liked': False, 'favorited': False, 'rating': None}
        a.post('/api/auth/logout')
        assert event(a).status_code == 401


@pytest.mark.parametrize('body', [
    {'kind': 'like', 'value': 1}, {'kind': 'favorite', 'value': None},
    {'kind': 'rating', 'value': True}, {'kind': 'rating', 'value': 4.2},
    {'kind': 'rating', 'value': 6}, {'kind': 'rating', 'value': '4'},
    {'movie_id': True}, {'expected_version': True}, {'idempotency_key': '../bad'},
])
def test_invalid_action_422(app, body):
    with TestClient(app) as client:
        login(client, 'day08invalid')
        assert event(client, **body).status_code == 422


def test_idempotent_retry_noop_conflict_and_version(app, like_only):
    with TestClient(app) as client:
        login(client, 'day08retry')
        first = event(client, expected_version=0).json()
        assert first['profile_version'] == 1 and first['changed']
        retry = event(client, expected_version=0).json()
        assert retry == {**first, 'replayed': True}
        assert event(client, value=False).status_code == 409
        assert event(client, 'qa-2', expected_version=1).json()['profile_version'] == 1
        assert event(client, 'qa-3', False, expected_version=0).status_code == 409
        assert event(client, 'qa-3', False, expected_version=1).json()['profile_version'] == 2
        assert client.get('/api/me').json()['version'] == 2
        with app.state.store.connect() as db:
            assert db.execute('SELECT count(*) FROM interaction_events').fetchone()[0] == 3


def test_two_accounts_same_history_keep_independent_overlays(app, like_only):
    with TestClient(app) as a, TestClient(app) as b:
        login(a, 'day08alice')
        from test_day02 import promote
        promote(a)
        login(b, 'day08bob')
        from test_day02 import promote
        promote(b)
        for c in (a, b):
            c.put('/api/me/demo-profile', json={'ml_user_id': 1})
        before = app.state.store.history(1).to_json()
        assert event(a, expected_version=1).status_code == 200
        assert a.get('/api/me/interactions/1').json()['state']['liked']
        assert not b.get('/api/me/interactions/1').json()['state']['liked']
        assert b.get('/api/me').json()['version'] == 1
        assert app.state.store.history(1).to_json() == before
        # 同一个幂等键也属于各自账户。
        assert event(b, expected_version=1).status_code == 200



def test_click_audit_does_not_change_profile_or_seen(app):
    with TestClient(app) as client:
        login(client, 'day08click')
        response = client.post('/api/interactions', json={
            'movie_id': 1, 'kind': 'click', 'value': None, 'idempotency_key': 'click-1'})
        assert response.status_code == 200
        assert response.json()['profile_version'] == 0 and not response.json()['changed']
        data = client.get('/api/me/profile').json()
        assert data['seen_ids'] == [] and data['seeds'] == [] and len(data['events']) == 1


def test_bound_profile_serializes_existing_itemcf_seed_contract(app):
    with TestClient(app) as client:
        login(client, 'day08bound')
        from test_day02 import promote
        promote(client)
        client.put('/api/me/demo-profile', json={'ml_user_id': 1})
        data = client.get('/api/me/profile').json()
        assert {s['movie_id']: s['weight'] for s in data['seeds']}[10] == 1.
        assert data['profile_version'] == 1
        assert data['historical_as_of'] == data['as_of'] == 90



def test_learning_incomplete_rolls_back_without_fake_success(app, monkeypatch):
    def incomplete(*args):
        raise NotImplementedError('Day08 exercise2: test blocker')
    monkeypatch.setattr(profile, 'reduce_state', incomplete)
    with TestClient(app) as client:
        login(client, 'day08todo')
        response = event(client)
        assert response.status_code == 503 and response.json()['code'] == 'learning_incomplete'
        assert client.get('/api/me').json()['version'] == 0
        with app.state.store.connect() as db:
            assert db.execute('SELECT count(*) FROM interaction_events').fetchone()[0] == 0
            assert db.execute('SELECT count(*) FROM user_movie_state').fetchone()[0] == 0


def test_failure_after_state_and_version_rolls_back_everything(app, like_only):
    store = app.state.store
    uid = store.register('day08rollback', 'safe-password-123')
    with store.connect() as db:
        db.execute('''CREATE TRIGGER fail_event BEFORE INSERT ON interaction_events
            BEGIN SELECT RAISE(ABORT, 'injected database failure'); END''')
    with pytest.raises(sqlite3.IntegrityError):
        apply_event(store, uid, 1, 'like', True, 'rollback')
    snap = read_snapshot(store, uid)
    assert snap['binding']['version'] == 0 and snap['states'] == [] and snap['events'] == []


def test_concurrent_same_key_applies_once(app, like_only):
    store = app.state.store
    uid = store.register('day08parallel', 'safe-password-123')
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: apply_event(store, uid, 1, 'like', True, 'same'), range(2)))
    assert sorted(r['replayed'] for r in results) == [False, True]
    assert {r['profile_version'] for r in results} == {1}
    snap = read_snapshot(store, uid)
    assert len(snap['events']) == 1 and snap['binding']['version'] == 1


def test_read_snapshot_has_frozen_history_and_own_version(app, like_only):
    store = app.state.store
    uid = store.register('day08snapshot', 'safe-password-123')
    store.bind(uid, 1)
    apply_event(store, uid, 1, 'like', True, 'snapshot')
    snap = read_snapshot(store, uid)
    assert snap['binding']['version'] == 2
    assert snap['base'].event_time_utc.max() < snap['metadata']['as_of']
    assert snap['states'][0]['movie_raw_id'] == 10  # 数据库movie_id=1，不能混用。
    assert snap['states'][0]['liked'] == 1


def test_diff_requires_login_and_incomplete_visible(app, monkeypatch):
    def incomplete(*args):
        raise NotImplementedError('Day08 exercise4: test blocker')
    monkeypatch.setattr(profile, 'compare_lists', incomplete)
    with TestClient(app) as client:
        assert client.post('/api/me/recommendation-diff', json={'before': [], 'after': []}).status_code == 401
        login(client, 'day08diff')
        assert client.post('/api/me/recommendation-diff', json={'before': [], 'after': []}).json()['code'] == 'learning_incomplete'


@pytest.mark.learning
def test_real_source_feedback_state_profile_recommendation_and_undo(app):
    """必须使用学习者函数；只给一个明确的合成热门计数包，不训练真实模型。"""
    from moviereclab.recsys.recall.popularity import Popularity

    service = app.state.recommendation
    service.model = Popularity({10: 3, 11: 2, 12: 1}, [10, 11, 12])
    service.model_run = 'synthetic-feedback-model'
    store = app.state.store
    before_history = store.history(1).to_json()
    with TestClient(app) as a, TestClient(app) as b:
        login(a, 'day08sourcea')
        from test_day02 import promote
        promote(a)
        login(b, 'day08sourceb')
        from test_day02 import promote
        promote(b)
        before = a.get('/api/admin/stages?k=3').json()
        movie_id = before['items'][0]['movie_id']
        raw_id = before['items'][0]['raw_id']

        def send(kind, value, key):
            response = a.post('/api/interactions', json={
                'movie_id': movie_id, 'kind': kind, 'value': value, 'idempotency_key': key})
            assert response.status_code == 200, response.text
            return response.json()

        send('favorite', True, 'fav')
        profile_data = a.get('/api/me/profile').json()
        assert profile_data['seeds'] == [{'movie_id': raw_id, 'weight': 1.5}]
        after = a.get('/api/admin/stages?k=3').json()
        assert raw_id not in [m['raw_id'] for m in after['items']]
        assert before['model_version'] == after['model_version']
        assert after['profile_version'] == 1
        assert b.get('/api/me/profile').json()['states'] == []
        diff = a.post('/api/me/recommendation-diff', json={
            'before': [m['raw_id'] for m in before['items']],
            'after': [m['raw_id'] for m in after['items']]}).json()
        assert diff['removed'] == [raw_id]
        send('rating', 1., 'low')
        assert a.get('/api/me/profile').json()['seeds'] == []
        send('rating', None, 'undo-rating')
        assert a.get('/api/me/profile').json()['seeds'][0]['weight'] == 1.5
        send('favorite', False, 'undo-fav')
        assert a.get('/api/me/profile').json()['seen_ids'] == []
        restored = a.get('/api/admin/stages?k=3').json()
        assert restored['items'] == before['items']
        assert store.history(1).to_json() == before_history


@pytest.mark.learning


def test_website_rating_cancel_restores_bound_historical_rating(app):
    store = app.state.store
    uid = store.register('day08restore', 'safe-password-123')
    store.bind(uid, 1)
    from moviereclab.services.interactions import profile_view

    initial = profile_view(store, uid)
    assert {s['movie_id']: s['weight'] for s in initial['seeds']}[10] == 1.
    apply_event(store, uid, 1, 'rating', 1., 'low')
    assert 10 not in {s['movie_id'] for s in profile_view(store, uid)['seeds']}
    apply_event(store, uid, 1, 'rating', None, 'restore')
    restored = profile_view(store, uid)
    assert {s['movie_id']: s['weight'] for s in restored['seeds']}[10] == 1.
    assert restored['historical_as_of'] == initial['historical_as_of']
