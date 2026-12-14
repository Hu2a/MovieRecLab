"""Day 1 shared contracts. All source IDs remain original integers."""

from dataclasses import dataclass
from typing import Any

import pandas as pd

RATING_COLUMNS = (
    "dataset_id",
    "user_raw_id",
    "movie_raw_id",
    "rating",
    "event_time_utc",
    "source_row",
)
MOVIE_COLUMNS = ("dataset_id", "movie_raw_id", "title", "genres")


@dataclass(frozen=True)
class DatasetFrames:
    ratings: pd.DataFrame
    movies: pd.DataFrame


@dataclass(frozen=True)
class QualityReport:
    summary: dict[str, Any]
    issues: list[dict[str, Any]]


@dataclass(frozen=True)
class IdMappings:
    user_to_index: dict[int, int]
    movie_to_index: dict[int, int]
    mapping_hash: str
    unknown_index: int = 0


@dataclass(frozen=True)
class TimeSplit:
    windows: dict[str, pd.DataFrame]
    boundaries: tuple[int, int, int]
    split_id: str


@dataclass(frozen=True)
class UserContext:
    """历史事件严格早于 as_of；账户 ID 与 MovieLens ID 不可混用。"""

    account_id: int | None
    dataset_user_id: int | None
    history: pd.DataFrame
    as_of: int
    profile_version: int = 0


@dataclass(frozen=True)
class RecallHit:
    movie_id: int  # MovieLens 原始 ID；服务层转换为数据库 movie_id
    source: str
    raw_score: float
    source_rank: int
    evidence: tuple = ()  # ItemCF逐种子贡献；Popularity保持空，避免伪造解释。


@dataclass(frozen=True)
class EvaluationQuery:
    context: UserContext
    relevant: frozenset[int]
    candidate_count: int
    unavailable_positive_count: int
    cold_user: bool  # A 中无评分历史
