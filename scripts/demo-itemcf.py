"""Day03 fixed hand example. Calls learner functions; does not contain answers."""

import sys

import pandas as pd

from moviereclab.recsys.contracts import RATING_COLUMNS, UserContext
from moviereclab.recsys.recall.itemcf import ItemCF


def main() -> int:
    a = pd.DataFrame([
        ["ml-1m", 1, 10, 4., 10, 1], ["ml-1m", 1, 20, 4., 11, 2],
        ["ml-1m", 2, 10, 4., 12, 3], ["ml-1m", 2, 30, 4., 13, 4],
        ["ml-1m", 3, 99, 2., 14, 5],
    ], columns=RATING_COLUMNS)
    try:
        from moviereclab.config import ItemCFConfig
        config = type("DemoConfig", (), {"positive_threshold": 4., "itemcf": ItemCFConfig()})()
        model = ItemCF.fit(a, config)
        print("Synthetic neighbors (not a production model):", model.neighbors)
        history = a[a.user_raw_id == 1].copy()
        print("user 1:", model.recall(UserContext(None, 1, history, 20), 20, 20))
        print("cold:", model.recall(UserContext(None, None, a.iloc[:0], 20), 20, 20))
        return 0
    except NotImplementedError as exc:
        print(f"未完成：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
