"""Resume missing posters without changing serving/model source hashes."""
import argparse
import csv
import json
import re
import sqlite3
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlopen

import truststore

truststore.inject_into_ssl()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend/src'))
from moviereclab.config import load_config
from moviereclab.db.store import Store
from moviereclab.metadata import TMDB, fetch_details, poster_path, root, save


def norm(value):
    value = unicodedata.normalize('NFKD', value.casefold().replace('&', ' and '))
    return ''.join(c for c in value if c.isalnum() and not unicodedata.combining(c))


def titles(value):
    value = re.sub(r'\s*\(\d{4}\)\s*$', '', value).strip()
    parts = [re.sub(r'\([^)]*\)', '', value).strip(), *re.findall(r'\(([^)]*)\)', value)]
    result = []
    for part in parts:
        part = re.sub(r'^a\.k\.a\.\s*', '', part).strip()
        part = re.sub(r'^(.*), (The|A|An|La|Le|Les|Il|El|Los|Las|Der|Die|Das|L\')$', r'\2 \1', part)
        if part and part not in result:
            result.append(part)
    return result


def matches(movie, candidate, slack=0):
    names = {norm(t) for t in titles(movie['title'])}
    remote = {norm(candidate.get(k) or '') for k in ('title', 'original_title')}
    year = str(candidate.get('release_date') or '')[:4]
    return bool(names & remote) and year.isdigit() and abs(int(year) - movie['year']) <= slack


def usable(movie):
    return (movie['status'] == 'complete' and movie['tmdb_id']
            and json.loads(movie['payload'] or '{}').get('poster_cached')
            and poster_path(movie['tmdb_id']).is_file())


def repair(movie, store, links):
    api = TMDB()
    mid = movie['id']
    old = json.loads(movie['payload'] or '{}')
    selected, method = None, None
    candidates = {}
    evidence = {}
    try:
        link = links.get(movie['raw_id'])
        if link and link.get('tmdbId'):
            try:
                candidate = api.get('movie/' + link['tmdbId'], language='en-US', append_to_response='external_ids')
            except ValueError as exc:
                if str(exc) != 'TMDB HTTP 404':
                    raise
                candidate = {}
            imdb = 'tt' + link['imdbId'].zfill(7)
            year = str(candidate.get('release_date') or '')[:4]
            if candidate.get('external_ids', {}).get('imdb_id') == imdb:
                selected, method = candidate['id'], 'links_imdb_title_verified'
                evidence = {'imdb_id': imdb, 'links_tmdb_id': selected,
                            'catalog_year': movie['year'], 'tmdb_year': year}
            elif matches(movie, candidate):
                selected, method = candidate['id'], 'links_title_year_verified'
        if not selected and link and link.get('imdbId'):
            imdb = 'tt' + link['imdbId'].zfill(7)
            found = api.get('find/' + imdb, external_source='imdb_id').get('movie_results', [])
            if len(found) == 1:
                selected, method = found[0]['id'], 'links_imdb_find'
                evidence = {'imdb_id': imdb}
        if not selected and movie['match_method'] == 'manual' and movie['tmdb_id']:
            selected, method = movie['tmdb_id'], 'manual'
            evidence = {'manual_evidence': old.get('match_evidence') or old.get('repair_evidence')}
        if not selected:
            for c in old.get('candidates', []):
                candidates[c['id']] = c
            for query in titles(movie['title']):
                for c in api.get('search/movie', query=query, primary_release_year=movie['year'], language='en-US').get('results', []):
                    candidates[c['id']] = c
            exact = [c for c in candidates.values() if matches(movie, c)]
            if len(exact) == 1:
                selected, method = exact[0]['id'], 'alias_year_unique'
        if not selected:
            # Recover one-year release differences only when one exact title matches.
            for query in titles(movie['title']):
                for c in api.get('search/movie', query=query, language='en-US').get('results', []):
                    candidates[c['id']] = c
            exact = [c for c in candidates.values() if matches(movie, c, 1)]
            if len(exact) == 1:
                selected, method = exact[0]['id'], 'alias_adjacent_year_unique'
        if not selected:
            return {'movie_id': mid, 'title': movie['title'], 'result': 'review', 'candidates': list(candidates.values())[:20]}
        # Existing details path preserves website payload shape and atomic files.
        try:
            fetch_details(api, store, mid, selected, method)
        except (ValueError, OSError):
            # A broken default image must not prevent trying alternate posters.
            class WithoutPoster:
                def get(self, path, **params):
                    result = dict(api.get(path, **params))
                    result['poster_path'] = None
                    return result
            fetch_details(WithoutPoster(), store, mid, selected, method)
        with store.connect() as db:
            payload = json.loads(db.execute('SELECT payload FROM movie_metadata WHERE movie_id=?', (mid,)).fetchone()[0])
        if not payload.get('poster_cached'):
            images = api.get(f'movie/{selected}/images').get('posters', [])
            images.sort(key=lambda p: ({'zh': 0, 'en': 1, None: 2}.get(p.get('iso_639_1'), 3), -p.get('vote_count', 0)))
            for image in images:
                filename = image.get('file_path', '')
                if not re.fullmatch(r'/[A-Za-z0-9_.-]+\.(jpg|png)', filename):
                    continue
                try:
                    with urlopen('https://image.tmdb.org/t/p/w500' + filename, timeout=30) as response:
                        content = response.read(10 * 1024 * 1024 + 1)
                except OSError:
                    continue
                if len(content) > 10 * 1024 * 1024 or not content.startswith((b'\xff\xd8', b'\x89PNG')):
                    continue
                path = poster_path(selected)
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix('.tmp')
                temp.write_bytes(content)
                temp.replace(path)
                payload['poster_cached'] = True
                payload['poster_source_path'] = filename
                break
        payload['repair_evidence'] = evidence
        save(store, mid, selected, 'complete', method, payload)
        return {'movie_id': mid, 'title': movie['title'], 'tmdb_id': selected,
                'result': 'repaired' if payload.get('poster_cached') else 'no_image', 'method': method}
    except (ValueError, OSError, KeyError, TypeError) as exc:
        # Do not clear existing metadata or mapping on transient failure.
        return {'movie_id': mid, 'title': movie['title'], 'result': 'failed', 'error': type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=10000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--links', type=Path)
    parser.add_argument('--ids', help='Comma-separated internal movie IDs for a reviewed retry batch')
    args = parser.parse_args()
    config = load_config(ROOT / 'configs/base.yaml')
    store = Store(config.artifacts.root / 'day02' / config.dataset.name / 'catalog.sqlite3')
    stamp = str(time.time_ns())
    out = root() / 'reports' / ('repair-' + stamp)
    out.mkdir(parents=True)
    # Consistent SQLite backup, including committed WAL pages.
    with store.connect() as source, sqlite3.connect(out / 'catalog-backup.sqlite3') as backup:
        source.backup(backup)
    with store.connect() as db:
        movies = [dict(r) for r in db.execute('SELECT m.*,x.status,x.tmdb_id,x.match_method,x.payload FROM movies m LEFT JOIN movie_metadata x ON x.movie_id=m.id ORDER BY m.id')]
    override_path = root() / 'local-posters/index.json'
    overrides = json.loads(override_path.read_text(encoding='utf-8')) if override_path.exists() else {}
    def externally_cached(movie):
        key = f"{config.dataset.name}:{movie['raw_id']}"
        return (key in overrides and
                (root() / 'local-posters' / config.dataset.name / f"{movie['raw_id']}.jpg").is_file())
    missing = [m for m in movies if not usable(m) and not externally_cached(m)][:args.limit]
    if args.ids:
        wanted = {int(value) for value in args.ids.split(',')}
        missing = [m for m in missing if m['id'] in wanted]
    (out / 'before.json').write_text(json.dumps(missing, ensure_ascii=False, indent=2), encoding='utf-8')
    links_path = args.links or root() / 'mappings/ml-32m-links.csv'
    with links_path.open(encoding='utf-8-sig') as stream:
        links = {int(r['movieId']): r for r in csv.DictReader(stream)}
    print(json.dumps({'pending': len(missing), 'report': str(out)}), flush=True)
    counts = {}
    with (out / 'results.jsonl').open('a', encoding='utf-8') as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(repair, m, store, links) for m in missing]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            counts[result['result']] = counts.get(result['result'], 0) + 1
            log.write(json.dumps(result, ensure_ascii=False) + '\n')
            log.flush()
            print(json.dumps({'processed': i, 'counts': counts, 'last': result['movie_id']}), flush=True)
    (out / 'summary.json').write_text(json.dumps(counts, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
