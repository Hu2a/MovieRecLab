"""Exercise 2: inspect normalized data, without silently repairing it."""
import numpy as np
import pandas as pd

from ..contracts import DatasetFrames, QualityReport


def inspect_quality(frames: DatasetFrames) -> QualityReport:
    """TODO: summary contains users, catalog_movies, rated_movies, ratings,
    rating_distribution, min_time, max_time (null for empty input).
    issues contains dicts with kind, count, source_rows.
    Kinds: invalid_rating, missing_value, unknown_movie, invalid_timestamp,
    exact_duplicate, repeated_pair. Count extra copies for exact_duplicate;
    repeated_pair counts user/movie groups with multiple events. Exact duplicate
    identity excludes source_row. small allows 0.5 steps, 1M allows integers 1..5.
    UTC seconds must be nonnegative integers. Return report; do not mutate inputs.
    """
    
    # frames是一个对象，包含了ratings和movies两个属性
    ratings = frames.ratings
    movies = frames.movies
    
    # 一个列表，用于存放后续检查过程中的各种数据问题
    issues = []
    
    # 检查使用临时数值列，转换后的结果不写回输入表
    # pd.to_numeric()将值转为数值类型，比如str转为int、float等
    # 而errors = "coerce" 表示不能转换为数值类型，则转换为NaN
    score = pd.to_numeric(ratings['rating'], errors = "coerce")
    time = pd.to_numeric(ratings["event_time_utc"], errors = "coerce")
    
    # finite_time % 1 == 0 ——————> finite_time必须是整数
    finite_time = time.where(np.isfinite(time))
    valid_time = finite_time.notna() & (finite_time >= 0) & (finite_time % 1 == 0)
    observed_time = time[valid_time]
    
    # 推荐系统的报告元素（指标）创建
    # nunique()统计不同元素的数量，unique()返回不同元素组成的数组
    summary = {
        "users": int(ratings["user_raw_id"].nunique()),
        "catalog_movies": int(movies["movie_raw_id"].nunique()),
        "rated_movies": int(ratings["movie_raw_id"].nunique()),
        "ratings": len(ratings),
        "rating_distribution":{
            str(value): int(count)
            for value, count in ratings["rating"].value_counts().sort_index().items()
        },
        "min_time": int(observed_time.min()) if not observed_time.empty else None,
        "max_time": int(observed_time.max()) if not observed_time.empty else None,
    }    
    
    def add_issue(kind, mask, *, count = None):
        total = int(mask.sum()) if count is None else int(count)
        if total > 0:
            issues.append({
                "kind": kind,
                "count": total,
                "source_rows":[
                    int(value)
                    for value in ratings.loc[mask, "source_row"].dropna()
                ],    
            })
            
    add_issue("missing_value", ratings.isna().any(axis = 1))
    missing_movies = movies.isna().any(axis = 1)
    if missing_movies.any():
        issues.append({
            "kind": "missing_value",
            "count": int(missing_movies.sum()),
            "source_rows":[],
            "table": "movies",
            })
        
    dataset = ratings["dataset_id"]
    if not dataset.dropna().isin(["ml-1m","ml-latest-small"]).all():
        raise ValueError
    valid_score = (
        (dataset.eq("ml-1m") & score.isin([1, 2, 3, 4, 5]))
        | (dataset.eq("ml-latest-small") & score.isin([i / 2 for i in range(1, 11)]))
    )
    add_issue(
        "invalid_rating",
        ratings["rating"].notna() & dataset.notna() & ~valid_score,
    )
    add_issue("invalid_timestamp", ratings["event_time_utc"].notna() & ~valid_time)
    
    # 同时匹配数据集和电影ID，避免不同数据集的同号电影被当成同一部
    movie_key = ["dataset_id", "movie_raw_id"]
    catalog = pd.MultiIndex.from_frame(movies[movie_key])
    requested = pd.MultiIndex.from_frame(ratings[movie_key])
    has_key = ratings[movie_key].notna().all(axis = 1)
    add_issue("unknown_movie", has_key & ~requested.isin(catalog))
    
    identity = [column for column in ratings.columns if column != "source_row"]
    extra = ratings.duplicated(subset = identity,keep = "first")
    add_issue("exact_duplicate", extra)
    
    pair_key = ["dataset_id", "user_raw_id", "movie_raw_id"]
    pair_rows = (
        ratings[pair_key].notna().all(axis = 1)
        & ratings.duplicated(subset = pair_key, keep = False)
    )    
    pair_count = len(ratings.loc[pair_rows, pair_key].drop_duplicates())
    add_issue("repeated_pair", pair_rows, count = pair_count)
    
    return QualityReport(summary=summary, issues = issues)
    
    
    
    
    
    
