"""Run only Day02 exercises on fixed synthetic data; never trains a real model."""

import sys

import pandas as pd

from moviereclab.recsys.contracts import RATING_COLUMNS, UserContext
from moviereclab.recsys.recall.popularity import Popularity


def main() -> int:
    a = pd.DataFrame([
        ["ml-1m", 1, 10, 5., 10, 1], ["ml-1m", 1, 10, 2., 20, 2],
        ["ml-1m", 2, 10, 4., 15, 3], ["ml-1m", 1, 20, 4., 11, 4],
        ["ml-1m", 2, 20, 4., 12, 5], ["ml-1m", 3, 30, 2., 10, 6],
        ["ml-1m", 3, 40, 4., 10, 7],
    ], columns=RATING_COLUMNS)
    try:
        config = type("DemoConfig", (), {"positive_threshold": 4.0})()
        model = Popularity.fit(a, config)
        print("Synthetic A:")
        print(a.to_string(index=False))
        print("counts:", model.counts)
        print("ranking:", model.ranked_ids)
        for user in (1, 999):
            context = UserContext(None, user, a[a.user_raw_id == user], 30)
            print(f"user={user}, hits={model.recall(context, 20, 30)}")
        return 0
    except NotImplementedError as exc:
        print(f"未完成：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
