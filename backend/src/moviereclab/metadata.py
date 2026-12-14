"""TMDB enrichment CLI. No external data enters offline training features."""

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .config import load_config
from .db.store import Store

SCHEMA = """
CREATE TABLE IF NOT EXISTS movie_metadata(
 movie_id INTEGER PRIMARY KEY REFERENCES movies(id), tmdb_id INTEGER,
 status TEXT NOT NULL, match_method TEXT, payload TEXT NOT NULL, updated_at INTEGER NOT NULL);
"""


def root():
    return Path(os.getenv('MOVIERECLAB_METADATA_ROOT', 'F:/moviereclab/metadata'))


def initialize(store):
    with store.connect() as db:
        db.executescript(SCHEMA)


def normalize(title):
    return re.sub(r'[^\w]', '', re.sub(r'\s*\(\d{4}\)\s*$', '', title).casefold())


class TMDB:
    def __init__(self):
        self.token = os.getenv('TMDB_READ_TOKEN')
        if not self.token:
            raise ValueError('Set TMDB_READ_TOKEN in the local environment or root .env')
        self.last_request = 0.

    def get(self, path, **params):
        # Exceptions are never printed with URLs/headers containing credentials.
        for attempt in range(4):
            time.sleep(max(0, .3 - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            request = Request('https://api.themoviedb.org/3/' + path + '?' + urlencode(params),
                              headers={'Authorization': 'Bearer ' + self.token,
                                       'Accept': 'application/json'})
            try:
                with urlopen(request, timeout=25) as response:
                    return json.load(response)
            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504}:
                    raise ValueError(f'TMDB HTTP {exc.code}') from None
                time.sleep(min(30, max(2 ** attempt, int(exc.headers.get('Retry-After', '1')))))
            except (URLError, TimeoutError):
                time.sleep(2 ** attempt)
        raise ValueError('TMDB temporarily unavailable after retries')


def save(store, movie_id, tmdb_id, status, method, payload):
    with store.connect() as db:
        db.execute('INSERT INTO movie_metadata VALUES(?,?,?,?,?,?) ON CONFLICT(movie_id) DO UPDATE '
                   'SET tmdb_id=excluded.tmdb_id,status=excluded.status,match_method=excluded.match_method,'
                   'payload=excluded.payload,updated_at=excluded.updated_at',
                   (movie_id, tmdb_id, status, method, json.dumps(payload, ensure_ascii=False), int(time.time())))


def poster_path(tmdb_id):
    return root() / 'posters' / f'{int(tmdb_id)}.jpg'


def fetch_details(api, store, movie_id, tmdb_id, method):
    zh = api.get(f'movie/{tmdb_id}', language='zh-CN', append_to_response='credits')
    original = api.get(f'movie/{tmdb_id}', language='en-US') if not zh.get('overview') else {}
    raw_dir = root() / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f'{tmdb_id}.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps({'zh': zh, 'fallback': original}, ensure_ascii=False), encoding='utf-8')
    temp.replace(target)
    credits = zh.get('credits', {})
    data = {'display_title': zh.get('title') or zh.get('original_title'),
            'overview': zh.get('overview') or original.get('overview') or None,
            'directors': [p['name'] for p in credits.get('crew', []) if p.get('job') == 'Director'],
            'cast': [p['name'] for p in credits.get('cast', [])[:8]],
            'source_url': f'https://www.themoviedb.org/movie/{tmdb_id}', 'poster_cached': False}
    poster = zh.get('poster_path') or original.get('poster_path')
    if poster and re.fullmatch(r'/[A-Za-z0-9_.-]+\.(jpg|png)', poster):
        path = poster_path(tmdb_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen('https://image.tmdb.org/t/p/w500' + poster, timeout=30) as response:
            content = response.read(10 * 1024 * 1024 + 1)
        if len(content) > 10 * 1024 * 1024 or not content.startswith((b'\xff\xd8', b'\x89PNG')):
            raise ValueError('Invalid or oversized poster')
        temp = path.with_suffix('.tmp')
        temp.write_bytes(content)
        temp.replace(path)
        data['poster_cached'] = True
    save(store, movie_id, tmdb_id, 'complete', method, data)


def sync(store, api, limit, links=None, refresh=False):
    mapping = {}
    if links:
        with links.open(encoding='utf-8-sig', newline='') as stream:
            mapping = {int(r['movieId']): int(r['tmdbId']) for r in csv.DictReader(stream) if r['tmdbId']}
        directory = root() / 'mappings'
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'external-links.json').write_text(json.dumps(mapping), encoding='utf-8')
    with store.connect() as db:
        movies = [dict(r) for r in db.execute('SELECT m.*,x.status,x.tmdb_id,x.match_method FROM movies m '
                                              'LEFT JOIN movie_metadata x ON x.movie_id=m.id ORDER BY m.id')]
    report = []
    for movie in movies:
        if movie['status'] in {'complete', 'review', 'missing'} and not refresh:
            continue
        if len(report) >= limit:
            break
        mid = movie['id']
        try:
            tmdb_id, method = None, 'title_year'
            if movie['match_method'] == 'manual' and movie['tmdb_id']:
                tmdb_id, method = movie['tmdb_id'], 'manual'
            elif movie['raw_id'] in mapping:
                candidate = api.get(f'movie/{mapping[movie["raw_id"]]}', language='en-US')
                if (normalize(movie['title']) in {normalize(candidate.get('title', '')),
                                                  normalize(candidate.get('original_title', ''))}
                        and str(candidate.get('release_date', ''))[:4] == str(movie['year'])):
                    tmdb_id, method = candidate['id'], 'external_id_verified'
            if not tmdb_id:
                title = re.sub(r'\s*\(\d{4}\)\s*$', '', movie['title'])
                # MovieLens stores titles such as "Matrix, The".
                title = re.sub(r'^(.*), (The|A|An)$', r'\2 \1', title)
                candidates = api.get('search/movie', query=title, primary_release_year=movie['year'] or '',
                                     language='en-US').get('results', [])
                exact = [c for c in candidates if normalize(title) in {
                    normalize(c.get('title', '')), normalize(c.get('original_title', ''))}
                    and str(c.get('release_date', ''))[:4] == str(movie['year'])]
                if len(exact) == 1:
                    tmdb_id = exact[0]['id']
                else:
                    status = 'review' if candidates else 'missing'
                    save(store, mid, None, status, method, {'candidates': candidates[:10]})
                    report.append({'movie_id': mid, 'status': status})
                    continue
            fetch_details(api, store, mid, tmdb_id, method)
            report.append({'movie_id': mid, 'status': 'complete'})
        except (ValueError, OSError, KeyError, TypeError):
            save(store, mid, movie['tmdb_id'], 'failed', movie['match_method'], {'error': 'sync_failed'})
            report.append({'movie_id': mid, 'status': 'failed'})
    directory = root() / 'reports'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'sync-{time.time_ns()}.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('../configs/base.yaml'))
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--links', type=Path)
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.limit <= 0:
        parser.error('limit must be positive')
    store = Store(config.artifacts.root / 'day02' / config.dataset.name / 'catalog.sqlite3')
    print(json.dumps(sync(store, TMDB(), args.limit, args.links, args.refresh)))


if __name__ == '__main__':
    main()
