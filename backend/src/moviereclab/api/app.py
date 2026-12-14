"""Explicitly configured local application factory; import does not mutate data."""

import logging
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..artifacts import PreparedRun
from ..db.store import Store
from ..services.recommendation import RecommendationService
from .auth import auth_routes
from .interactions import interaction_routes
from .movies import movie_routes
from .schemas import RecommendationOut


def create_app(config, prepare_run: str, model_run: str | None = None,
               itemcf_model_run: str | None = None, mf_model_run: str | None = None,
               ranking_model_run: str | None = None) -> FastAPI:
    prepared = PreparedRun(config, prepare_run)
    store = Store(config.artifacts.root / "day02" / config.dataset.name / "catalog.sqlite3")
    metadata = store.metadata()
    if metadata.get("identity") != {**prepared.identity, "dataset_id": config.dataset.name}:
        raise ValueError("Import this prepare snapshot before serving")
    service = RecommendationService(store, config, prepared, model_run, itemcf_model_run, mf_model_run,
                                    ranking_model_run)
    app = FastAPI(title="MovieRecLab", version="0.3.0")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    app.state.store = store
    app.state.recommendation = service

    def error(request, status, code, message):
        return JSONResponse({"code": code, "message": message,
                             "request_id": request.state.request_id}, status_code=status)

    @app.middleware("http")
    async def request_boundary(request: Request, call_next):
        request.state.request_id = uuid4().hex
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            allowed = {str(request.base_url).rstrip("/"),
                       "http://127.0.0.1:5173", "http://localhost:5173"}
            if (origin and origin not in allowed) or request.headers.get("sec-fetch-site") == "cross-site":
                return error(request, 403, "origin_rejected", "Cross-origin write rejected")
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, exc):
        return error(request, exc.status_code, f"http_{exc.status_code}", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return error(request, 422, "invalid_input", "Invalid request parameters")

    @app.exception_handler(NotImplementedError)
    async def learner_error(request, exc):
        return error(request, 503, "learning_incomplete", str(exc))

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        logging.exception("Request %s failed", request.state.request_id)
        return error(request, 500, "internal_error", "Internal server error; check request log")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "dataset_id": config.dataset.name,
                "ranking_model_run": ranking_model_run,
                "ranking_status": "invalid" if service.ranking_error else (
                    "loaded" if service.ranking_pipeline else "not_selected"),
                "mf_model_run": mf_model_run,
                "mf_status": "invalid" if service.mf_error else ("loaded" if service.mf_model else "not_selected"),
                "prepare_run": prepare_run, "model_run": model_run,
                "model_status": "invalid" if service.model_error else (
                    "loaded" if service.model else "not_selected"),
                "itemcf_model_run": itemcf_model_run,
                "itemcf_status": "invalid" if service.itemcf_error else (
                    "loaded" if service.itemcf_model else "not_selected")}

    @app.get('/api/recommendations')
    def recommendations(request: Request, k: Annotated[int, Query(ge=1, le=50)] = 20,
                        genres: Annotated[list[str] | None, Query()] = None,
                        feed: Literal['personal', 'popular'] = 'personal'):
        if set(request.query_params) - {'k', 'genres', 'feed'}:
            raise HTTPException(422, 'Unsupported recommendation query parameter')
        from ..services.online import serve
        account = store.account(request.cookies.get('mrl_session'))
        return serve(store, service, account, k, genres or (), feed)

    @app.get("/api/admin/stages", response_model=RecommendationOut, response_model_exclude_unset=True)
    def admin_stages(request: Request, k: Annotated[int, Query(ge=1, le=50)] = 20,
                     genres: Annotated[list[str] | None, Query()] = None,
                     strategy: Literal["popularity", "itemcf", "mf", "fusion", "ranking", "mmr"] = "popularity",
                     coarse_enabled: bool = True, fine_enabled: bool = True,
                     mmr_lambda: Annotated[float | None, Query(ge=0, le=1, allow_inf_nan=False)] = None):
        account = store.account(request.cookies.get("mrl_session"))
        if account is None:
            raise HTTPException(401, "Login required")
        if account["role"] != "admin":
            raise HTTPException(403, "Administrator required")
        if set(request.query_params) - {'k', 'genres', 'strategy', 'coarse_enabled', 'fine_enabled', 'mmr_lambda'}:
            raise HTTPException(422, 'Unsupported preview parameter')
        if mmr_lambda is not None and strategy != 'mmr':
            raise HTTPException(422, 'mmr_lambda requires mmr strategy')
        # Only the administrator's own bound profile; no arbitrary user lookup.
        if strategy in {'ranking', 'mmr'} and not coarse_enabled and not fine_enabled:
            raise HTTPException(422, 'At least one ranking stage required')
        try:
            return service.recommend(account['ml_user_id'], k, genres or (), account['id'],
                                     account['version'], strategy, coarse_enabled, fine_enabled, mmr_lambda)
        except (ValueError, OSError, KeyError, TypeError):
            raise HTTPException(503, 'Preview model unavailable') from None

    @app.get('/api/admin/experiments')
    def experiments(request: Request, run_id: str):
        account = store.account(request.cookies.get('mrl_session'))
        if account is None:
            raise HTTPException(401, 'Login required')
        if account['role'] != 'admin':
            raise HTTPException(403, 'Administrator required')
        from ..day07 import load_comparison
        try:
            return load_comparison(config.artifacts.root, run_id)
        except (ValueError, OSError, KeyError, TypeError):
            raise HTTPException(422, 'Experiment unavailable, incomplete or damaged') from None

    @app.get('/api/admin/experiments/day09')
    def day09_experiments(request: Request, run_id: str):
        account = store.account(request.cookies.get('mrl_session'))
        if account is None:
            raise HTTPException(401, 'Login required')
        if account['role'] != 'admin':
            raise HTTPException(403, 'Administrator required')
        from ..day09 import read_result
        try:
            return read_result(config.artifacts.root, run_id)
        except (ValueError, OSError, KeyError, TypeError):
            raise HTTPException(422, 'Experiment unavailable, incomplete or damaged') from None

    from ..services.online import online_routes
    from .metadata import metadata_routes
    app.include_router(online_routes(store, service))
    app.include_router(metadata_routes(store, config))
    app.include_router(movie_routes(store))
    app.include_router(auth_routes(store))
    app.include_router(interaction_routes(store))
    return app
