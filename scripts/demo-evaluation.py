"""Day02 C-window evaluation on synthetic data; invokes learner code, no answers."""

import sys

import pandas as pd

from moviereclab.recsys.contracts import RATING_COLUMNS, TimeSplit
from moviereclab.recsys.evaluation.protocol import evaluate
from moviereclab.recsys.recall.popularity import Popularity


def main() -> int:
    def frame(rows):
        return pd.DataFrame([["ml-1m", *row, i] for i, row in enumerate(rows, 1)],
                            columns=RATING_COLUMNS)

    a = frame([[1, 10, 4., 10], [1, 20, 2., 11], [2, 30, 4., 12]])
    b = frame([[1, 40, 4., 20], [2, 10, 2., 21]])
    c = frame([[1, 30, 4., 30], [3, 20, 4., 31], [4, 10, 2., 32]])
    split = TimeSplit(dict(A=a, B=b, C=c, D=c.iloc[:0]), (20, 30, 40), "synthetic-only")
    try:
        config = type("DemoConfig", (), {"positive_threshold": 4.0})()
        model = Popularity.fit(a, config)
        summary, per_user = evaluate(model, split, 4.0)
        print("Synthetic evaluation only:", summary)
        print("per_user:", per_user)
        return 0
    except NotImplementedError as exc:
        print(f"未完成：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
