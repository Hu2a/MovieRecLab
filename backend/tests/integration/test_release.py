"""Serving boundaries, attribution, policy history and metadata failure cases."""
# ruff: noqa: F811 -- pytest fixture imports

import json

import pytest
from fastapi.testclient import TestClient
from moviereclab.metadata import save, sync
from moviereclab.recsys.recall.itemcf import select_seeds
from moviereclab.services.interactions import account_context
from test_day02 import app, login, prepared, promote  # noqa: F401


def delivery(app, account_id, request_id='delivered'):
    with app.state.store.connect() as db:
        db.execute('INSERT INTO recommendation_deliveries VALUES(?,?,?,?,?,?,?,?)',
                   (request_id, account_id, '[1,2]', 0, 0, 'fusion', 0, 2000000000))


def expose(client, request_id='delivered'):
    response = client.post('/api/exposures', json={
        'request_id': request_id, 'movie_id': 1, 'position': 1})
    assert response.status_code == 200
    return response.json()['exposure_id']


def test_user_cannot_override_strategy_or_access_admin(app):
    with TestClient(app) as client:
        login(client)
        for path in ('policies', 'analytics', 'metadata', 'stages'):
            assert client.get('/api/admin/'+path).status_code == 403
        assert client.put('/api/me/demo-profile', json={'ml_user_id': 1}).status_code == 403
        assert client.get('/api/recommendations?strategy=mf').status_code == 422
        assert client.get('/api/recommendations?coarse_enabled=false').status_code == 422
        assert client.get('/api/me').json()['ml_user_id'] is None


def test_exposure_ownership_position_dedup_click_weight_and_low_rating(app):
    with TestClient(app) as a, TestClient(app) as b:
        login(a, 'releasea')
        login(b, 'releaseb')
        aid = a.get('/api/me').json()['id']
        delivery(app, aid)
        assert b.post('/api/exposures', json={'request_id': 'delivered', 'movie_id': 1, 'position': 1}).status_code == 404
        assert a.post('/api/exposures', json={'request_id': 'delivered', 'movie_id': 1, 'position': 2}).status_code == 422
        eid = expose(a)
        assert expose(a) == eid
        assert b.post('/api/recommendation-clicks', json={'exposure_id': eid}).status_code == 404
        first = a.post('/api/recommendation-clicks', json={'exposure_id': eid}).json()
        assert first['changed'] and first['profile_version'] == 1
        retry = a.post('/api/recommendation-clicks', json={'exposure_id': eid}).json()
        assert not retry['changed'] and retry['profile_version'] == 1
        context = account_context(app.state.store, aid)
        seeds = select_seeds(context.history, context.as_of)
        assert len(seeds) == 1 and seeds[0].weight == pytest.approx(.25)
        assert account_context(app.state.store, b.get('/api/me').json()['id']).history.empty
        assert a.post('/api/interactions', json={'movie_id': 1, 'kind': 'rating', 'value': 1,
                    'idempotency_key': 'low'}).status_code == 200
        context = account_context(app.state.store, aid)
        assert select_seeds(context.history, context.as_of) == []
        promote(a)
        stats = a.get('/api/admin/analytics').json()['groups']['users']
        assert stats['exposures'] == stats['clicks'] == 1 and stats['ctr'] == 1.


def test_detail_view_is_not_a_recommendation_click(app):
    with TestClient(app) as client:
        login(client)
        body = {'movie_id': 1, 'event_key': 'detail'}
        assert client.post('/api/detail-views', json=body).status_code == 200
        assert client.post('/api/detail-views', json=body).status_code == 200
        assert client.post('/api/detail-views', json={**body, 'movie_id': 2}).status_code == 409
        assert client.get('/api/me').json()['version'] == 0
        with app.state.store.connect() as db:
            assert db.execute('SELECT count(*) FROM detail_views').fetchone()[0] == 1
            assert db.execute('SELECT count(*) FROM exposures').fetchone()[0] == 0


def test_policy_publish_preview_and_rollback(app):
    with TestClient(app) as client:
        login(client)
        promote(client)
        service = app.state.recommendation
        payload = {'strategy': 'fusion', 'reason': 'frozen C evidence'}
        assert client.post('/api/admin/policies', json=payload).status_code == 422
        service.model, service.itemcf_model, service.mf_model = object(), object(), object()
        assert client.get('/api/admin/policies').json()['active']['version'] == 0
        first = client.post('/api/admin/policies', json=payload).json()
        second = client.post('/api/admin/policies', json={**payload, 'strategy': 'popularity'}).json()
        assert second['version'] > first['version']
        restored = client.post(f'/api/admin/policies/{first["version"]}/rollback').json()
        assert restored['config']['strategy'] == 'fusion' and restored['version'] > second['version']
        service.model_run = 'different'
        assert client.post(f'/api/admin/policies/{first["version"]}/rollback').status_code == 422


def test_metadata_ambiguity_restart_manual_and_failures(app, tmp_path, monkeypatch):
    monkeypatch.setenv('MOVIERECLAB_METADATA_ROOT', str(tmp_path))

    class Ambiguous:
        def get(self, path, **kwargs):
            return {'results': [{'id': 1, 'title': 'Toy Story', 'release_date': '1995-01-01'},
                                {'id': 2, 'title': 'Toy Story', 'release_date': '1995-02-01'}]}

    store = app.state.store
    result = sync(store, Ambiguous(), 1)
    assert result == [{'movie_id': 1, 'status': 'review'}]
    assert store.get_movie(1)['metadata_missing']
    # Reviewed entries are skipped on resume, not silently rematched.
    result = sync(store, Ambiguous(), 1)
    assert result[0]['movie_id'] == 2
    with TestClient(app) as client:
        login(client)
        promote(client)
        assert client.put('/api/admin/metadata/1/match', json={'tmdb_id': 862}).status_code == 200
    save(store, 1, 862, 'complete', 'manual', {'overview': 'Local overview', 'poster_cached': True})
    assert store.get_movie(1)['overview'] == 'Local overview'
    with TestClient(app) as client:
        assert client.get('/api/movies/1/poster').status_code == 404
    with store.connect() as db:
        assert json.loads(db.execute('SELECT payload FROM movie_metadata WHERE movie_id=1').fetchone()[0])['overview'] == 'Local overview'


def test_click_cap_decay_and_explicit_feedback_priority(app, monkeypatch):
    from moviereclab.services import online

    with TestClient(app) as client:
        login(client)
        aid = client.get('/api/me').json()['id']
        for index in range(5):
            delivery(app, aid, f'cap-{index}')
            eid = expose(client, f'cap-{index}')
            response = client.post('/api/recommendation-clicks', json={'exposure_id': eid}).json()
            assert response['changed'] == (index < 3)
        context = account_context(app.state.store, aid)
        assert select_seeds(context.history, context.as_of)[0].weight == pytest.approx(.75)
        now = int(online.time.time())
        monkeypatch.setattr(online.time, 'time', lambda: now + 7*86400)
        # Session expires after one day; inspect the domain snapshot directly.
        context = account_context(app.state.store, aid)
        assert select_seeds(context.history, context.as_of)[0].weight == pytest.approx(.375)
        assert context.profile_version == 4
        assert account_context(app.state.store, aid).profile_version == 4


def test_tmdb_retry_and_missing_credentials(monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError

    import moviereclab.metadata as metadata

    monkeypatch.delenv('TMDB_READ_TOKEN', raising=False)
    with pytest.raises(ValueError, match='TMDB_READ_TOKEN'):
        metadata.TMDB()
    monkeypatch.setenv('TMDB_READ_TOKEN', 'synthetic-token-for-test')
    requests = []

    def fake_open(request, **kwargs):
        requests.append(request)
        if len(requests) == 1:
            raise HTTPError(request.full_url, 429, 'rate limited', {'Retry-After': '0'}, None)
        return BytesIO(b'{"id": 862}')

    monkeypatch.setattr(metadata, 'urlopen', fake_open)
    monkeypatch.setattr(metadata.time, 'sleep', lambda seconds: None)
    assert metadata.TMDB().get('movie/862')['id'] == 862
    assert len(requests) == 2
    assert all('synthetic-token' not in request.full_url for request in requests)


def test_metadata_chinese_title_english_overview_and_local_response(app, tmp_path, monkeypatch):
    from moviereclab.metadata import fetch_details

    monkeypatch.setenv('MOVIERECLAB_METADATA_ROOT', str(tmp_path))

    class Details:
        def get(self, path, **params):
            if params['language'] == 'zh-CN':
                return {'title': '合成中文片名', 'overview': '', 'credits': {
                    'crew': [{'name': 'Synthetic Director', 'job': 'Director'}],
                    'cast': [{'name': 'Synthetic Actor'}]}}
            return {'overview': 'Synthetic English fallback'}

    fetch_details(Details(), app.state.store, 1, 862, 'manual')
    with TestClient(app) as client:
        movie = client.get('/api/movies/1').json()
        assert movie['display_title'] == '合成中文片名'
        assert movie['overview'] == 'Synthetic English fallback'
        assert movie['directors'] == ['Synthetic Director']
        assert movie['cast'] == ['Synthetic Actor']
        assert movie['poster_url'] is None and not movie['metadata_missing']
    assert json.loads((tmp_path/'raw/862.json').read_text(encoding='utf-8'))['fallback']['overview']
