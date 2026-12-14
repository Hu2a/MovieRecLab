"""Public response contracts, also exposed in /docs OpenAPI."""

from pydantic import BaseModel


class MovieOut(BaseModel):
    movie_id: int
    dataset_id: str
    raw_id: int
    title: str
    year: int | None
    genres: list[str]
    overview: str | None
    poster_url: str | None
    metadata_missing: bool
    display_title: str | None = None
    directors: list[str] = []
    cast: list[str] = []
    source_url: str | None = None


class CatalogOut(BaseModel):
    items: list[MovieOut]
    total: int
    page: int
    page_size: int


class ContributionOut(BaseModel):
    seed_movie_id: int
    seed_title: str | None
    similarity: float
    weight: float
    contribution: float


class StageOut(BaseModel):
    stage: str
    source: str
    requested: int
    returned: int
    input_count: int | None = None
    elapsed_ms: float | None = None
    candidates: list[dict] | None = None
    lambda_value: float | None = None
    genre_missing_count: int | None = None


class RecommendationItem(MovieOut):
    sources: list[str]
    raw_score: float
    source_rank: int
    score_type: str
    evidence: list[ContributionOut] = []
    source_scores: dict[str, float] = {}
    source_ranks: dict[str, int] = {}
    fallback: bool = False
    ranking_scores: dict[str, float] = {}
    rrf_score: float | None = None
    rerank: dict | None = None


class RecommendationOut(BaseModel):
    request_id: str
    trace_id: str | None
    items: list[RecommendationItem]
    model_version: str
    profile_version: int
    dataset_id: str
    as_of: int
    mode: str
    shortfall_reason: str | None
    strategy: str
    fallback: str
    stages: list[StageOut]
    source_report: dict | None = None
    mmr_lambda: float | None = None
