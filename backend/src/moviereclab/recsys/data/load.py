"""Exercise 1: normalize files without training or silently dropping bad rows."""

import csv
from pathlib import Path

import pandas as pd

from ..contracts import MOVIE_COLUMNS, RATING_COLUMNS, DatasetFrames


def load_dataset(root: Path, dataset_id: str) -> DatasetFrames:
    """root is the MovieLens parent directory, not the individual dataset directory.

    TODO: small: UTF-8 CSV. 1M: '::', movies Latin-1; preserve source row (1-based
    data row, excluding CSV header). Return contracts.RATING_COLUMNS/MOVIE_COLUMNS.
    event_time_utc stays integer Unix seconds. Preserve duplicates for quality review.
    Do not modify source files. Bad schema/parsing raises a useful ValueError.
    """
    
    folder = root / dataset_id
    
    try:
        if dataset_id == "ml-latest-small":
            ratings = pd.read_csv(
                folder / "ratings.csv",
                encoding = "utf-8",
                dtype = {
                    "userId": "int64",
                    "movieId": "int64",
                    "rating": "float64",
                    "timestamp": "int64"
                },
            )
            
            movies = pd.read_csv(
                folder / "movies.csv",
                encoding = "utf-8",
                dtype = {
                    "movieId": "int64",
                    "title": "object",
                    "genres": "object"
                },
            )
            
            if list(ratings.columns) != [
                "userId","movieId","rating","timestamp"
            ]:
                raise ValueError(
                    "ratings.csv has incorrect columns"
                )    
            
            if list(movies.columns) != ["movieId","title","genres"]:
                raise ValueError(
                    "movies.csv has incorrect columns"
                )
            
        elif dataset_id == "ml-1m":
            ratings = pd.read_csv(
                folder / "ratings.dat",
                sep = "::",
                engine = "python",
                header = None,
                encoding = "ascii",
                quoting = csv.QUOTE_NONE,
                dtype = {
                    0: "int64",
                    1: "int64",
                    2: "float64",
                    3: "int64"
                },
            )
            
            movies = pd.read_csv(
                folder / "movies.dat",
                sep = "::",
                engine = "python",
                header = None,
                encoding = "latin-1",
                quoting = csv.QUOTE_NONE,
                dtype = {
                    0: "int64",
                    1: "string",
                    2: "string"
                },
            )
            
            if ratings.shape[1] != 4 or movies.shape[1] != 3:
                raise ValueError(
                    "ratings.dat needs 4 colummns; movies.dat needs 3 columns"
                )
                
            ratings.columns = ["userId", "movieId", "rating", "timestamp"]
            movies.columns = ["movieId", "title", "genres"]
            
        else:
            raise ValueError(f"Unknown dataset: {dataset_id}")
        
    except (ValueError,UnicodeError) as exc:
        raise ValueError(
            f"Cannot parse {dataset_id} in {folder}: {exc}"
        )from exc
        
    #为什么需要rename？ 因为在推荐系统中分为 原始ID 和 内部ID 原始ID一般是乱序，而内部ID可以定义为有序的   
    ratings = ratings.rename(
        columns = {
            "userId": "user_raw_id",
            "movieId": "movie_raw_id",
            "timestamp": "event_time_utc",
        }
    )
    movies = movies.rename(columns = {"movieId": "movie_raw_id"})
    
    ratings["dataset_id"] = dataset_id
    movies["dataset_id"] = dataset_id
    ratings["source_row"] = range(1, len(ratings) + 1)
    
    return DatasetFrames(
        ratings = ratings.loc[:,list(RATING_COLUMNS)],
        movies = movies.loc[:,list(MOVIE_COLUMNS)]
    )    
