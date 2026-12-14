"""Local serving policy, attributable exposures and weak online interest.

These tables never participate in MovieLens training or evaluation.
"""

import json
import math
import os
import time
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

SCHEMA = """
CREATE TABLE IF NOT EXISTS serving_policies(
 version INTEGER PRIMARY KEY AUTOINCREMENT, config TEXT NOT NULL,
 models TEXT NOT NULL, created_at INTEGER NOT NULL, actor INTEGER, reason TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS serving_active(id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER);
CREATE TABLE IF NOT EXISTS recommendation_deliveries(
 request_id TEXT PRIMARY KEY, account_id INTEGER, items TEXT NOT NULL,
 policy_version INTEGER, profile_version INTEGER, strategy TEXT, demo INTEGER, ts INTEGER);
CREATE TABLE IF NOT EXISTS exposures(
 id TEXT PRIMARY KEY, request_id TEXT NOT NULL, account_id INTEGER NOT NULL,
 movie_id INTEGER NOT NULL, position INTEGER NOT NULL, ts INTEGER NOT NULL,
 clicked_at INTEGER, UNIQUE(request_id,movie_id));
CREATE TABLE IF NOT EXISTS detail_views(
 account_id INTEGER NOT NULL, movie_id INTEGER NOT NULL, event_key TEXT NOT NULL,
 ts INTEGER NOT NULL, UNIQUE(account_id,event_key));
CREATE TABLE IF NOT EXISTS click_interest(
 account_id INTEGER, movie_id INTEGER, weight REAL NOT NULL, updated_at INTEGER NOT NULL,
 PRIMARY KEY(account_id,movie_id));
CREATE TABLE IF NOT EXISTS click_clock(account_id INTEGER PRIMARY KEY, day INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS onboarding(account_id INTEGER PRIMARY KEY, genres TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS serving_failures(ts INTEGER, policy_version INTEGER, reason TEXT);
"""


def initialize(store):
    with store.connect() as db:
        db.executescript(SCHEMA)


class Policy(BaseModel):
    model_config = ConfigDict(extra='forbid')
    strategy: str = Field(pattern=r'^(popularity|itemcf|mf|fusion|ranking|mmr)$')
    coarse_enabled: bool = True
    fine_enabled: bool = True
    mmr_lambda: float = Field(default=.8, ge=0, le=1, allow_inf_nan=False)
    fallback: str = Field(default='popularity', pattern=r'^(popularity|none)$')
    reason: str = Field(min_length=1, max_length=500)


def model_binding(service):
    return {name: getattr(service, name) for name in
            ('model_run', 'itemcf_model_run', 'mf_model_run', 'ranking_model_run')}


def validate_policy(service, policy):
    strategy = policy['strategy']
    required = {'popularity': ['model'], 'itemcf': ['itemcf_model'], 'mf': ['mf_model'],
                'fusion': ['model', 'itemcf_model', 'mf_model'],
                'ranking': ['ranking_pipeline'], 'mmr': ['ranking_pipeline']}[strategy]
    if policy['fallback'] == 'popularity':
        required.append('model')
    if any(getattr(service, name) is None for name in required):
        raise ValueError('Required compatible models are not loaded')
    if strategy in {'ranking', 'mmr'} and not (
            policy['coarse_enabled'] or policy['fine_enabled']):
        raise ValueError('At least one ranking stage is required')


def active_policy(store):
    with store.connect() as db:
        row = db.execute('SELECT p.* FROM serving_policies p JOIN serving_active a '
                         'ON a.version=p.version WHERE a.id=1').fetchone()
    if row:
        return {**dict(row), 'config': json.loads(row['config']), 'models': json.loads(row['models'])}
    return {'version': 0, 'config': Policy(strategy='popularity', reason='Initial baseline').model_dump(),
            'models': None}


def serve(store, service, account, k, genres, feed='personal'):
    policy = active_policy(store)
    cfg = policy['config']
    aid = account['id'] if account else None
    preferred = []
    if account and not genres:
        with store.connect() as db:
            row = db.execute('SELECT genres FROM onboarding WHERE account_id=?', (aid,)).fetchone()
        preferred = json.loads(row[0]) if row else []
    from ..recsys.recall.itemcf import select_seeds
    context = service._context(account['ml_user_id'] if account else None, aid, account['version'] if account else 0)
    cold = not select_seeds(context.history, context.as_of)
    strategy = 'popularity' if feed == 'popular' or cold else cfg['strategy']
    request_k = 50 if cold and feed == 'personal' else k
    fallback = None
    try:
        if policy['models'] and policy['models'] != model_binding(service):
            raise ValueError('Published model binding differs from loaded models')
        result = service.recommend(account['ml_user_id'] if account else None, request_k, genres,
                                   aid, account['version'] if account else 0, strategy,
                                   cfg['coarse_enabled'], cfg['fine_enabled'],
                                   cfg['mmr_lambda'] if strategy == 'mmr' else None)
        if not result['items'] and strategy != 'popularity':
            raise ValueError('No personalized candidates')
    except (ValueError, OSError, KeyError, TypeError):
        if cfg['fallback'] != 'popularity':
            raise HTTPException(503, 'Published strategy unavailable') from None
        fallback = 'strategy_unavailable_or_no_candidates'
        with store.connect() as db:
            db.execute('INSERT INTO serving_failures VALUES(?,?,?)',
                       (int(time.time()), policy['version'], fallback))
        try:
            result = service.recommend(account['ml_user_id'] if account else None,
                                       request_k, genres, aid, strategy='popularity')
        except (ValueError, OSError, KeyError, TypeError):
            raise HTTPException(503, 'No compatible serving model loaded') from None
    # Cold-start heuristic: bounded popular pool, soft genre preferences, diversity.
    # This serving-only behavior is not reported as an offline algorithm uplift.
    if cold and feed == 'personal':
        pool = list(result['items'])
        rank = {m['movie_id']: i for i, m in enumerate(pool)}
        chosen = []
        while pool and len(chosen) < k:
            def utility(movie):
                tokens = set(movie['genres'])
                redundancy = max((len(tokens & set(m['genres'])) / max(1, len(tokens | set(m['genres'])))
                                  for m in chosen), default=0.)
                return (.8 * (1-rank[movie['movie_id']]/max(1,len(rank)))
                        + .25 * bool(tokens & set(preferred)) - .2 * redundancy)
            best = max(pool, key=utility)
            chosen.append(best)
            pool.remove(best)
        result['items'] = chosen
    elif preferred and feed != 'popular':
        result['items'] = sorted(result['items'], key=lambda m: -len(set(m['genres']) & set(preferred)))
    # Public payload intentionally contains no raw scores or stage candidates.
    items = []
    for item in result['items']:
        movie = store.get_movie(item['movie_id'])
        movie['explanation'] = ('根据你的兴趣与相似电影推荐' if strategy != 'popularity' and not fallback
                                else '发现值得一看的热门电影')
        items.append(movie)
    with store.connect() as db:
        db.execute('INSERT INTO recommendation_deliveries VALUES(?,?,?,?,?,?,?,?)',
                   (result['request_id'], aid, json.dumps([m['movie_id'] for m in items]),
                    policy['version'], result['profile_version'], result['strategy'],
                    int(bool(account and (account['role'] == 'admin' or account['ml_user_id']))),
                    int(time.time())))
    return {'request_id': result['request_id'], 'items': items,
            'profile_version': result['profile_version'], 'policy_version': policy['version'],
            'shortfall_reason': result['shortfall_reason']}


class Exposure(BaseModel):
    model_config = ConfigDict(extra='forbid')
    request_id: str = Field(min_length=1, max_length=100)
    movie_id: int = Field(gt=0, strict=True)
    position: int = Field(ge=1, le=50, strict=True)


class Click(BaseModel):
    model_config = ConfigDict(extra='forbid')
    exposure_id: str = Field(min_length=1, max_length=100)


class Detail(BaseModel):
    model_config = ConfigDict(extra='forbid')
    movie_id: int = Field(gt=0, strict=True)
    event_key: str = Field(min_length=1, max_length=100)


class Onboarding(BaseModel):
    model_config = ConfigDict(extra='forbid')
    genres: list[str] = Field(max_length=3)
    movie_ids: list[int] = Field(default_factory=list, max_length=10)


def click_parameters():
    half_life = float(os.getenv('MOVIERECLAB_CLICK_HALF_LIFE_DAYS', '7')) * 86400
    cap = float(os.getenv('MOVIERECLAB_CLICK_CAP', '.75'))
    step = float(os.getenv('MOVIERECLAB_CLICK_STEP', '.25'))
    if not all(math.isfinite(v) and v > 0 for v in (half_life, cap, step)) or cap >= 1:
        raise ValueError('Click parameters require positive finite values and cap < 1')
    return half_life, cap, step


def decayed_interest(weight, updated_at, now):
    half_life, _, _ = click_parameters()
    # Daily buckets keep the input stable within each day; see profile version semantics.
    days = max(0, now // 86400 - updated_at // 86400)
    return weight * 2 ** (-days * 86400 / half_life)


def online_routes(store, service):
    router = APIRouter(prefix='/api')

    def current(request, admin=False):
        account = store.account(request.cookies.get('mrl_session'))
        if not account:
            raise HTTPException(401, 'Login required')
        if admin and account['role'] != 'admin':
            raise HTTPException(403, 'Administrator required')
        return account

    @router.get('/admin/policies')
    def policies(request: Request):
        current(request, True)
        with store.connect() as db:
            rows = [dict(r) for r in db.execute('SELECT * FROM serving_policies ORDER BY version DESC')]
        return {'active': active_policy(store), 'history': rows, 'loaded_models': model_binding(service)}

    @router.post('/admin/policies')
    def publish(body: Policy, request: Request):
        account = current(request, True)
        cfg = body.model_dump()
        try:
            validate_policy(service, cfg)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        with store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            cursor = db.execute('INSERT INTO serving_policies(config,models,created_at,actor,reason) '
                                'VALUES(?,?,?,?,?)', (json.dumps(cfg), json.dumps(model_binding(service)),
                                int(time.time()), account['id'], body.reason))
            db.execute('INSERT INTO serving_active VALUES(1,?) ON CONFLICT(id) DO UPDATE '
                       'SET version=excluded.version', (cursor.lastrowid,))
        return active_policy(store)

    @router.post('/admin/policies/{version}/rollback')
    def rollback(version: int, request: Request):
        current(request, True)
        with store.connect() as db:
            row = db.execute('SELECT * FROM serving_policies WHERE version=?', (version,)).fetchone()
        if not row:
            raise HTTPException(404, 'Policy not found')
        if json.loads(row['models']) != model_binding(service):
            raise HTTPException(422, 'Load the policy models before rollback')
        cfg = json.loads(row['config'])
        cfg['reason'] = f'Rollback to version {version}'
        return publish(Policy(**cfg), request)

    @router.post('/exposures')
    def expose(body: Exposure, request: Request):
        account = current(request)
        with store.connect() as db:
            row = db.execute('SELECT * FROM recommendation_deliveries WHERE request_id=? AND account_id=?',
                             (body.request_id, account['id'])).fetchone()
            if not row:
                raise HTTPException(404, 'Recommendation request not found')
            ids = json.loads(row['items'])
            if body.position > len(ids) or ids[body.position-1] != body.movie_id:
                raise HTTPException(422, 'Movie position does not match delivery')
            db.execute('INSERT OR IGNORE INTO exposures VALUES(?,?,?,?,?,?,NULL)',
                       (uuid4().hex, body.request_id, account['id'], body.movie_id,
                        body.position, int(time.time())))
            row = db.execute('SELECT id FROM exposures WHERE request_id=? AND movie_id=?',
                             (body.request_id, body.movie_id)).fetchone()
        return {'exposure_id': row['id']}

    @router.post('/recommendation-clicks')
    def click(body: Click, request: Request):
        account = current(request)
        now = int(time.time())
        with store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            exposure = db.execute('SELECT * FROM exposures WHERE id=? AND account_id=?',
                                  (body.exposure_id, account['id'])).fetchone()
            if not exposure:
                raise HTTPException(404, 'Exposure not found')
            changed = False
            if exposure['clicked_at'] is None:
                db.execute('UPDATE exposures SET clicked_at=? WHERE id=?', (now, exposure['id']))
                prior = db.execute('SELECT * FROM click_interest WHERE account_id=? AND movie_id=?',
                                   (account['id'], exposure['movie_id'])).fetchone()
                old = decayed_interest(prior['weight'], prior['updated_at'], now) if prior else 0.
                _, cap, step = click_parameters()
                new = min(cap, old + step)
                state = db.execute('SELECT liked,favorited,rating FROM user_movie_state WHERE account_id=? AND movie_id=?',
                                   (account['id'], exposure['movie_id'])).fetchone()
                historical = db.execute('SELECT r.rating FROM ml_ratings r WHERE r.user_raw_id=? AND r.movie_id=? '
                                        'ORDER BY event_time_utc DESC,source_row DESC LIMIT 1',
                                        (account['ml_user_id'], exposure['movie_id'])).fetchone()
                explicit = bool(state and (state['liked'] or state['favorited'] or state['rating'] is not None)) or historical is not None
                changed = new > old + 1e-9 and not explicit
                db.execute('INSERT INTO click_interest VALUES(?,?,?,?) ON CONFLICT(account_id,movie_id) '
                           'DO UPDATE SET weight=excluded.weight,updated_at=excluded.updated_at',
                           (account['id'], exposure['movie_id'], new, now))
                db.execute('INSERT INTO click_clock VALUES(?,?) ON CONFLICT(account_id) DO UPDATE SET day=excluded.day',
                           (account['id'], now//86400))
                if changed:
                    db.execute('UPDATE profile_bindings SET version=version+1 WHERE account_id=?',
                               (account['id'],))
            version = db.execute('SELECT version FROM profile_bindings WHERE account_id=?',
                                 (account['id'],)).fetchone()[0]
        return {'changed': changed, 'profile_version': version}

    @router.post('/detail-views')
    def detail(body: Detail, request: Request):
        account = current(request)
        if not store.get_movie(body.movie_id):
            raise HTTPException(404, 'Movie not found')
        with store.connect() as db:
            prior = db.execute('SELECT movie_id FROM detail_views WHERE account_id=? AND event_key=?',
                               (account['id'], body.event_key)).fetchone()
            if prior and prior[0] != body.movie_id:
                raise HTTPException(409, 'Event key already used')
            db.execute('INSERT OR IGNORE INTO detail_views VALUES(?,?,?,?)',
                       (account['id'], body.movie_id, body.event_key, int(time.time())))
        return {'status': 'recorded'}

    @router.put('/me/onboarding')
    def onboard(body: Onboarding, request: Request):
        account = current(request)
        if not set(body.genres) <= set(store.genres()) or any(
                type(mid) is not int or not store.get_movie(mid) for mid in body.movie_ids):
            raise HTTPException(422, 'Unknown genre or movie')
        from .interactions import apply_event
        for mid in set(body.movie_ids):
            apply_event(store, account['id'], mid, 'like', True, f'onboarding-{mid}')
        with store.connect() as db:
            prior = db.execute('SELECT genres FROM onboarding WHERE account_id=?', (account['id'],)).fetchone()
            encoded = json.dumps(sorted(set(body.genres)))
            if not prior or prior[0] != encoded:
                db.execute('INSERT INTO onboarding VALUES(?,?) ON CONFLICT(account_id) DO UPDATE '
                           'SET genres=excluded.genres', (account['id'], encoded))
                db.execute('UPDATE profile_bindings SET version=version+1 WHERE account_id=?', (account['id'],))
        return {'status': 'saved'}

    @router.get('/admin/analytics')
    def analytics(request: Request, days: int = 7):
        current(request, True)
        if not 1 <= days <= 365:
            raise HTTPException(422, 'days must be 1..365')
        start = int(time.time()) - days * 86400
        groups = {}
        with store.connect() as db:
            for demo in (0, 1):
                row = db.execute('SELECT count(*) AS exposures, '
                    'coalesce(sum(e.clicked_at IS NOT NULL),0) AS clicks FROM exposures e '
                    'JOIN recommendation_deliveries d ON d.request_id=e.request_id '
                    'WHERE e.ts>=? AND d.demo=?', (start, demo)).fetchone()
                counts = {r['kind']: r['n'] for r in db.execute('SELECT i.kind,count(*) n '
                    'FROM interaction_events i JOIN accounts a ON a.id=i.account_id '
                    'JOIN profile_bindings b ON b.account_id=a.id WHERE i.ts>=? '
                    'AND (a.role=\'admin\' OR b.ml_user_id IS NOT NULL)=? GROUP BY i.kind', (start, demo))}
                groups['demo' if demo else 'users'] = {**dict(row),
                    'ctr': row['clicks']/row['exposures'] if row['exposures'] else None,
                    'feedback_events': counts}
            failures = [dict(r) for r in db.execute('SELECT * FROM serving_failures WHERE ts>=? '
                                                   'ORDER BY ts DESC LIMIT 100', (start,))]
        return {'since': start, 'days': days, 'groups': groups, 'failures': failures,
                'denominator': 'unique visible request/movie exposures; one click per exposure',
                'notice': 'Local demonstration statistics; not evidence of online uplift'}

    return router
