"""固定特征顺序、来源与缺失编码；列顺序变化应升级版本。"""

import hashlib
import json

import numpy as np
import pandas as pd

FEATURE_VERSION = "day05-v1"
GENRES = tuple(sorted(("Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western")))
BASE_COLUMNS = ("user_positive_count", "recent_history_length", "item_rating_count",
    "item_positive_rate", "item_year", "item_year_missing", "genre_cosine", "genre_missing",
    "itemcf_score", "itemcf_missing", "mf_score", "mf_missing", "rrf_score", "source_count", "source_mask",
    "popularity_rank", "popularity_missing", "itemcf_rank", "mf_rank", "fallback",
    "user_cold", "item_unknown")
FEATURE_COLUMNS = BASE_COLUMNS + tuple(f"genre_{g}" for g in GENRES)
SCHEMA = {"feature_version": FEATURE_VERSION, "columns": list(FEATURE_COLUMNS),
    "dtype": "float32", "missing": "numeric=0 plus explicit missing flags; absent rank=0+flag",
    "provenance": {"item_stats": "A latest user/movie state only; Laplace (positive+1)/(count+2)",
        "profile": "strictly before as_of; latest state then positive; recent max100",
        "recall": "frozen A models, full scores even outside TopN; ranks only in route TopN",
        "metadata": "prepared catalog; title terminal (YYYY), missing=0+flag",
        "normalization": "none fitted on C/D; genre vectors L2, no numeric scaler until Day06"}}
SCHEMA_HASH = hashlib.sha256(json.dumps(SCHEMA, sort_keys=True).encode()).hexdigest()


def validate_features(frame: pd.DataFrame) -> None:
    if list(frame.columns) != list(FEATURE_COLUMNS):
        raise ValueError("Feature schema column order mismatch")
    if any(dtype != np.dtype('float32') for dtype in frame.dtypes):
        raise ValueError("Feature dtype must be float32")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Feature values must be finite; encode missing explicitly")
