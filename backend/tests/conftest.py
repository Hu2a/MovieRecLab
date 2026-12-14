import pandas as pd
import pytest
from moviereclab.recsys.contracts import DatasetFrames


@pytest.fixture
def tiny_frames():
    times = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    ratings = pd.DataFrame(
        [
            {
                "dataset_id": "ml-1m",
                "user_raw_id": 1 if i < 6 else 9,
                "movie_raw_id": 10 + i,
                "rating": 4.0,
                "event_time_utc": t,
                "source_row": i + 1,
            }
            for i, t in enumerate(times)
        ]
    )
    movies = pd.DataFrame(
        [
            {
                "dataset_id": "ml-1m",
                "movie_raw_id": 10 + i,
                "title": f"Synthetic {i}",
                "genres": "Drama",
            }
            for i in range(10)
        ]
    )
    return DatasetFrames(ratings, movies)
