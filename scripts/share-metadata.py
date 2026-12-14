"""Reuse verified enrichment between local datasets after checking raw ID/title/year."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend/src'))

from moviereclab.config import load_config  # noqa: E402
from moviereclab.db.store import Store  # noqa: E402
from moviereclab.metadata import normalize, save  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-config', type=Path, default=ROOT/'configs/base.yaml')
    parser.add_argument('--target-config', type=Path, default=ROOT/'configs/small.local.yaml')
    args = parser.parse_args()
    stores = []
    for path in (args.source_config, args.target_config):
        config = load_config(path)
        stores.append(Store(config.artifacts.root/'day02'/config.dataset.name/'catalog.sqlite3'))
    source, target = stores
    with source.connect() as db:
        rows = [dict(r) for r in db.execute('SELECT m.raw_id,m.title,m.year,x.* FROM movie_metadata x '
                                            'JOIN movies m ON m.id=x.movie_id WHERE x.status=\'complete\'')]
    with target.connect() as db:
        movies = {r['raw_id']: dict(r) for r in db.execute('SELECT m.* FROM movies m '
            'LEFT JOIN movie_metadata x ON x.movie_id=m.id WHERE x.movie_id IS NULL')}
    copied = 0
    for row in rows:
        movie = movies.get(row['raw_id'])
        if movie and normalize(movie['title']) == normalize(row['title']) and movie['year'] == row['year']:
            payload = json.loads(row['payload'])
            payload['reused_from_dataset'] = args.source_config.name
            save(target, movie['id'], row['tmdb_id'], 'complete', 'verified_local_reuse', payload)
            copied += 1
    print(json.dumps({'copied': copied, 'existing_mappings_preserved': True}))


if __name__ == '__main__':
    main()
