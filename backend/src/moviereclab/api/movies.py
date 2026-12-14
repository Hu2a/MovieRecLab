"""Movie catalog routes; database IDs are public IDs."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query

from .schemas import CatalogOut, MovieOut


def movie_routes(store) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/genres")
    def genres():
        return {"items": store.genres()}

    @router.get("/demo-users")
    def demo_users(limit: Annotated[int, Query(ge=1, le=50)] = 20):
        return {"items": store.demo_users(limit)}

    @router.get("/movies", response_model=CatalogOut)
    def movies(q: Annotated[str, Query(max_length=200)] = "",
               genres: Annotated[list[str] | None, Query()] = None,
               page: Annotated[int, Query(ge=1)] = 1,
               page_size: Annotated[int, Query(ge=1, le=50)] = 20):
        return store.list_movies(q, genres or (), page, page_size)

    @router.get("/movies/{movie_id}", response_model=MovieOut)
    def movie(movie_id: Annotated[int, Path(ge=1)]):
        result = store.get_movie(movie_id)
        if result is None:
            raise HTTPException(404, "Movie not found")
        return result

    return router
