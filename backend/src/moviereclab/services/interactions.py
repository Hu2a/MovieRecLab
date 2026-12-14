"""Day08 事务与快照工程层；不在这里实现偏好公式。"""

import json
import time
from dataclasses import asdict

import pandas as pd

from ..db.models import MovieState
from ..recsys.contracts import RATING_COLUMNS, UserContext
from . import profile


class IdempotencyConflict(ValueError):
    pass


class VersionConflict(ValueError):
    pass


def state_from_row(row):
    return MovieState(bool(row['liked']), bool(row['favorited']), row['rating']) if row else MovieState()


def apply_event(store, account_id, movie_id, kind, value, key, expected_version=None):
    profile.validate_action(kind, value)
    if not isinstance(key, str) or not 1 <= len(key) <= 100:
        raise ValueError('Idempotency key required')
    payload = json.dumps(value, allow_nan=False)
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        binding = db.execute('SELECT * FROM profile_bindings WHERE account_id=?',
                             (account_id,)).fetchone()
        if binding is None:
            raise LookupError('Account not found')
        prior = db.execute('SELECT * FROM interaction_events WHERE account_id=? AND idempotency_key=?',
                           (account_id, key)).fetchone()
        if prior:
            if (prior['movie_id'], prior['kind'], prior['value_json']) != (movie_id, kind, payload):
                raise IdempotencyConflict('Idempotency key belongs to another payload')
            return {**json.loads(prior['response_json']), 'replayed': True}
        if not db.execute('SELECT 1 FROM movies WHERE id=?', (movie_id,)).fetchone():
            raise LookupError('Movie not found')
        if expected_version is not None and expected_version != binding['version']:
            raise VersionConflict('Profile changed; refresh before retrying')
        row = db.execute('SELECT * FROM user_movie_state WHERE account_id=? AND movie_id=?',
                         (account_id, movie_id)).fetchone()
        old = state_from_row(row)
        new = old if kind == 'click' else profile.reduce_state(old, kind, value)
        changed = new != old
        now = int(time.time())
        if changed:
            db.execute('''INSERT INTO user_movie_state VALUES(?,?,?,?,?,?)
                ON CONFLICT(account_id,movie_id) DO UPDATE SET liked=excluded.liked,
                favorited=excluded.favorited,rating=excluded.rating,updated_at=excluded.updated_at''',
                (account_id, movie_id, int(new.liked), int(new.favorited), new.rating, now))
            db.execute('UPDATE profile_bindings SET version=version+1 WHERE account_id=?', (account_id,))
        response = {'movie_id': movie_id, 'state': asdict(new),
                    'profile_version': binding['version'] + int(changed), 'changed': changed,
                    'replayed': False}
        db.execute('''INSERT INTO interaction_events
            (account_id,movie_id,kind,value_json,ts,idempotency_key,response_json)
            VALUES(?,?,?,?,?,?,?)''',
            (account_id, movie_id, kind, payload, now, key, json.dumps(response)))
        return response


def read_snapshot(store, account_id):
    """同一个SQLite读事务读取绑定、版本、历史与覆盖层，避免混合并发版本。"""
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        today = int(time.time())//86400
        clock = db.execute('SELECT day FROM click_clock WHERE account_id=?', (account_id,)).fetchone()
        if clock and clock[0] != today:
            db.execute('UPDATE profile_bindings SET version=version+1 WHERE account_id=?', (account_id,))
            db.execute('UPDATE click_clock SET day=? WHERE account_id=?', (today, account_id))
        binding = db.execute('SELECT * FROM profile_bindings WHERE account_id=?',
                             (account_id,)).fetchone()
        if binding is None:
            raise LookupError('Account not found')
        metadata = {r['key']: json.loads(r['value']) for r in db.execute('SELECT * FROM metadata')}
        rows = db.execute('''SELECT m.dataset_id,r.user_raw_id,m.raw_id AS movie_raw_id,
            r.rating,r.event_time_utc,r.source_row FROM ml_ratings r
            JOIN movies m ON m.id=r.movie_id WHERE r.user_raw_id=?
            ORDER BY r.event_time_utc,r.source_row''', (binding['ml_user_id'],)).fetchall()
        states = db.execute('''SELECT s.*,m.raw_id AS movie_raw_id,m.title FROM user_movie_state s
            JOIN movies m ON m.id=s.movie_id WHERE account_id=? ORDER BY m.raw_id''',
            (account_id,)).fetchall()
        events = [dict(r) for r in db.execute('''SELECT event_id,movie_id,kind,value_json,ts
            FROM interaction_events WHERE account_id=? ORDER BY event_id DESC LIMIT 100''',
            (account_id,))]
        return {'binding': dict(binding), 'metadata': metadata,
                'base': pd.DataFrame([dict(r) for r in rows], columns=RATING_COLUMNS),
                'states': [dict(r) for r in states], 'events': events,
                'recent_views': [dict(r) for r in db.execute('SELECT d.movie_id,m.title,max(d.ts) ts FROM detail_views d '
                    'JOIN movies m ON m.id=d.movie_id WHERE d.account_id=? GROUP BY d.movie_id ORDER BY ts DESC LIMIT 50', (account_id,))],
                'clicks': [dict(r) for r in db.execute('SELECT c.*,m.raw_id FROM click_interest c '
                    'JOIN movies m ON m.id=c.movie_id WHERE c.account_id=?', (account_id,))]}


def context_from_snapshot(snapshot, account_id):
    binding, metadata = snapshot['binding'], snapshot['metadata']
    states = [{'movie_raw_id': r['movie_raw_id'], 'state': state_from_row(r),
               'updated_at': r['updated_at']} for r in snapshot['states']]
    base = snapshot['base']
    # 历史始终冻结到tB；网站行为用真实时钟，不能把2026行为伪装进2000年C评估。
    cutoff = metadata['as_of']
    base = base.loc[base.event_time_utc < cutoff].copy()
    active = any(s['state'] != MovieState() for s in states)
    as_of = max(cutoff, int(time.time()) + 1,
                max((s['updated_at'] + 1 for s in states), default=0)) if active else cutoff
    history = profile.merge_history(base, states, as_of,
                                    metadata['identity']['dataset_id'], binding['ml_user_id']) if active else base
    # Weak clicks are an online-only seed channel. Explicit low/neutral ratings win.
    from .online import decayed_interest
    now = int(time.time())
    online_weights = {}
    latest_base = base.sort_values(['event_time_utc', 'source_row']).drop_duplicates('movie_raw_id', keep='last')
    base_ratings = dict(zip(latest_base.movie_raw_id, latest_base.rating))
    states_by_id = {r['movie_raw_id']: state_from_row(r) for r in snapshot['states']}
    rows = []
    for click in snapshot.get('clicks', []):
        mid = click['raw_id']
        state = states_by_id.get(mid, MovieState())
        rating = state.rating if state.rating is not None else base_ratings.get(mid)
        if rating is not None or state.liked or state.favorited:
            continue
        weight = decayed_interest(click['weight'], click['updated_at'], now)
        if weight < .01:
            continue
        online_weights[mid] = weight
        rows.append({'dataset_id': metadata['identity']['dataset_id'],
                     'user_raw_id': binding['ml_user_id'] or 0, 'movie_raw_id': mid,
                     'rating': 4., 'event_time_utc': click['updated_at'],
                     'source_row': int(history.source_row.max()) + len(rows) + 1 if len(history) else len(rows)+1})
    if rows:
        history = pd.concat([history, pd.DataFrame(rows)], ignore_index=True) if len(history) else pd.DataFrame(rows)
        history = history.sort_values(['event_time_utc', 'source_row']).drop_duplicates('movie_raw_id', keep='last')
        as_of = max(as_of, now+1)
    history.attrs['online_seed_weights'] = online_weights
    return UserContext(account_id, binding['ml_user_id'], history, as_of, binding['version'])


def account_context(store, account_id):
    return context_from_snapshot(read_snapshot(store, account_id), account_id)


def profile_view(store, account_id):
    snap = read_snapshot(store, account_id)
    context = context_from_snapshot(snap, account_id)
    from ..recsys.recall.itemcf import select_seeds
    from ..recsys.recall.popularity import build_seen
    return {'profile_version': context.profile_version, 'ml_user_id': context.dataset_user_id,
            'dataset_id': snap['metadata']['identity']['dataset_id'],
            'mode': 'historical_demo' if context.dataset_user_id is not None else 'account',
            'historical_as_of': snap['metadata']['as_of'], 'as_of': context.as_of,
            'states': snap['states'], 'events': snap['events'], 'recent_views': snap['recent_views'],
            'seen_ids': sorted(build_seen(context.history, context.as_of)),
            'seeds': [{'movie_id': s.movie_id, 'weight': s.weight}
                      for s in select_seeds(context.history, context.as_of)],
            'history_namespace': 'online_overlay', 'model_weights_updated': False}
