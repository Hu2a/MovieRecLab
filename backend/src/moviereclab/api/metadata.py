"""Local metadata inspection, explicit matching and safe poster serving."""

import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from ..metadata import poster_path, save


class Match(BaseModel):
    model_config = ConfigDict(extra='forbid')
    tmdb_id: int = Field(gt=0, strict=True)


def metadata_routes(store, config):
    router = APIRouter(prefix='/api')

    def admin(request):
        account = store.account(request.cookies.get('mrl_session'))
        if not account:
            raise HTTPException(401, 'Login required')
        if account['role'] != 'admin':
            raise HTTPException(403, 'Administrator required')

    @router.get('/movies/{movie_id}/poster')
    def poster(movie_id: int):
        with store.connect() as db:
            row = db.execute('SELECT tmdb_id,status FROM movie_metadata WHERE movie_id=?', (movie_id,)).fetchone()
        if not row or row['status'] != 'complete' or not row['tmdb_id']:
            raise HTTPException(404, 'Poster unavailable')
        path = poster_path(row['tmdb_id'])
        if not path.is_file():
            raise HTTPException(404, 'Poster unavailable')
        return FileResponse(path, headers={'Cache-Control': 'public, max-age=86400'})

    @router.get('/admin/metadata')
    def status(request: Request, page: int = 1):
        admin(request)
        if page < 1:
            raise HTTPException(422, 'page must be positive')
        with store.connect() as db:
            counts = {r['status']: r['n'] for r in db.execute(
                'SELECT coalesce(x.status,\'pending\') status,count(*) n FROM movies m '
                'LEFT JOIN movie_metadata x ON x.movie_id=m.id GROUP BY coalesce(x.status,\'pending\')')}
            rows = [dict(r) for r in db.execute('SELECT m.id movie_id,m.title,x.* FROM movies m '
                'LEFT JOIN movie_metadata x ON x.movie_id=m.id '
                'WHERE x.status IS NULL OR x.status!=\'complete\' ORDER BY m.id LIMIT 30 OFFSET ?',
                ((page-1)*30,))]
        for row in rows:
            row['payload'] = json.loads(row['payload']) if row['payload'] else {}
        return {'counts': counts, 'items': rows, 'page': page,
                'sync_command': 'python -m moviereclab.metadata --config ../configs/base.yaml --limit 100'}

    @router.put('/admin/metadata/{movie_id}/match')
    def match(movie_id: int, body: Match, request: Request):
        admin(request)
        if not store.get_movie(movie_id):
            raise HTTPException(404, 'Movie not found')
        save(store, movie_id, body.tmdb_id, 'pending', 'manual', {})
        return {'status': 'pending', 'message': 'Manual mapping saved; run metadata sync to fetch details'}

    return router
