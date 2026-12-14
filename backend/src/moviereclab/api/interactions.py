"""Authenticated own-account state operations; no account ID accepted from client."""

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt

from ..services.interactions import (
    IdempotencyConflict,
    VersionConflict,
    apply_event,
    profile_view,
    read_snapshot,
    state_from_row,
)


class InteractionIn(BaseModel):
    model_config = ConfigDict(extra='forbid')
    movie_id: int = Field(gt=0, strict=True)
    kind: Literal['like', 'favorite', 'rating', 'click']
    value: StrictBool | StrictFloat | StrictInt | None = None
    idempotency_key: str = Field(min_length=1, max_length=100, pattern=r'^[a-zA-Z0-9_-]+$')
    expected_version: int | None = Field(default=None, ge=0, strict=True)


class DiffIn(BaseModel):
    model_config = ConfigDict(extra='forbid')
    before: list[StrictInt] = Field(max_length=50)
    after: list[StrictInt] = Field(max_length=50)


def interaction_routes(store):
    router = APIRouter(prefix='/api')

    def current(request):
        account = store.account(request.cookies.get('mrl_session'))
        if account is None:
            raise HTTPException(401, 'Login required')
        return account

    @router.post('/interactions')
    def interact(body: InteractionIn, request: Request):
        account = current(request)
        try:
            return apply_event(store, account['id'], body.movie_id, body.kind, body.value,
                               body.idempotency_key, body.expected_version)
        except (IdempotencyConflict, VersionConflict) as exc:
            raise HTTPException(409, str(exc)) from None
        except LookupError:
            raise HTTPException(404, 'Movie or account not found') from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @router.get('/me/profile')
    def profile(request: Request):
        return profile_view(store, current(request)['id'])

    @router.post('/me/recommendation-diff')
    def diff(body: DiffIn, request: Request):
        from ..services.profile import compare_lists

        current(request)
        try:
            return compare_lists(body.before, body.after)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @router.get('/me/interactions/{movie_id}')
    def state(request: Request, movie_id: Annotated[int, Path(ge=1)]):
        from dataclasses import asdict

        account = current(request)
        if store.get_movie(movie_id) is None:
            raise HTTPException(404, 'Movie not found')
        snap = read_snapshot(store, account['id'])
        row = next((r for r in snap['states'] if r['movie_id'] == movie_id), None)
        return {'movie_id': movie_id, 'state': asdict(state_from_row(row)),
                'profile_version': snap['binding']['version']}

    return router
