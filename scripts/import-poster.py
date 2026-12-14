"""Import a reviewed real poster while retaining its source attribution."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend/src'))
from moviereclab.config import load_config
from moviereclab.db.store import Store
from moviereclab.metadata import poster_path, root, save

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--movie-id', type=int, required=True)
parser.add_argument('--file', type=Path, required=True)
parser.add_argument('--source-url', required=True)
args = parser.parse_args()
if not args.source_url.startswith('https://'):
    parser.error('Use the HTTPS source page URL')
content = args.file.read_bytes()
if len(content) > 10 * 1024 * 1024 or not content.startswith((b'\xff\xd8', b'\x89PNG')):
    parser.error('Expected a JPEG/PNG poster under 10 MiB')
config = load_config(ROOT / 'configs/base.yaml')
store = Store(config.artifacts.root / 'day02/ml-1m/catalog.sqlite3')
with store.connect() as db:
    row = db.execute('SELECT * FROM movie_metadata WHERE movie_id=?', (args.movie_id,)).fetchone()
    movie = db.execute('SELECT * FROM movies WHERE id=?', (args.movie_id,)).fetchone()
if not movie:
    parser.error('Movie ID is not in the active catalog')
if not row or not row['tmdb_id']:
    directory = root() / 'local-posters'
    target = directory / movie['dataset_id'] / f"{movie['raw_id']}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix('.tmp')
    temp.write_bytes(content)
    temp.replace(target)
    manifest_path = directory / 'index.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    manifest[f"{movie['dataset_id']}:{movie['raw_id']}"] = {
        'url': f"/local-posters/{movie['dataset_id']}/{movie['raw_id']}.jpg",
        'source_url': args.source_url}
    temp = manifest_path.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(manifest_path)
    print(json.dumps({'movie_id': args.movie_id, 'local_poster_override': True}))
    sys.exit(0)
payload = json.loads(row['payload'])
target = poster_path(row['tmdb_id'])
target.parent.mkdir(parents=True, exist_ok=True)
temp = target.with_suffix('.tmp')
temp.write_bytes(content)
temp.replace(target)
payload.update(poster_cached=True, poster_source_url=args.source_url)
save(store, args.movie_id, row['tmdb_id'], 'complete', row['match_method'], payload)
print(json.dumps({'movie_id': args.movie_id, 'poster_cached': True}))
