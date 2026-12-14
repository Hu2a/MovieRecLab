"""Exercise 4 runner; from backend: uv run --locked python ../scripts/demo-split.py.

Use --dataset ml-latest-small or --dataset ml-1m to inspect real data.
Only prints results; does not change raw data or save a production run.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from moviereclab.config import load_config
from moviereclab.recsys.data.load import load_dataset
from moviereclab.recsys.data.mapping import build_mappings
from moviereclab.recsys.data.quality import inspect_quality
from moviereclab.recsys.data.split import split_by_time


def show_split(ratings: pd.DataFrame, label: str) -> None:
    result = split_by_time(ratings)
    mapping = build_mappings(result.windows["A"])
    sizes = {name: len(window) for name, window in result.windows.items()}
    # 统计窗口大小、实际时间范围和空窗；空窗不补数据。
    payload = {
        "dataset": label,
        "kind": "split_inspection_only",
        "input_rows": len(ratings),
        "boundaries": result.boundaries,
        "sizes": sizes,
        "empty_windows": [name for name, size in sizes.items() if size == 0],
        "time_ranges": {
            name: {
                "min": None if window.empty else int(window.event_time_utc.min()),
                "max": None if window.empty else int(window.event_time_utc.max()),
            }
            for name, window in result.windows.items()
        },
        "split_id": result.split_id,
        "A_mapping_users": len(mapping.user_to_index),
        "A_mapping_movies": len(mapping.movie_to_index),
        "mapping_hash": mapping.mapping_hash,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if label.startswith("synthetic"):
        for name, window in result.windows.items():
            print(f"{name} times: {window.event_time_utc.tolist()}")
        reversed_result = split_by_time(ratings.iloc[::-1])
        print("split_id unchanged after row reversal:", result.split_id == reversed_result.split_id)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Exercise 4 time windows")
    parser.add_argument("--dataset", choices=["ml-latest-small", "ml-1m"])
    args = parser.parse_args()
    try:
        if args.dataset:
            root = Path(__file__).resolve().parents[1]
            config = load_config(root / "configs/base.yaml")
            frames = load_dataset(config.dataset.root, args.dataset)
            report = inspect_quality(frames)
            if report.issues:
                print("Quality issues require review; no splitting performed.")
                print(json.dumps(report.issues, ensure_ascii=False, default=lambda x: x.item()))
                return 1
            show_split(frames.ratings, args.dataset)
            return 0

        # 规范的六列评分表；source_row是原始数据行号，切分时必须保留。
        ratings = pd.DataFrame({
            "dataset_id": ["ml-1m"] * 10,
            "user_raw_id": [1] * 6 + [9] * 4,
            "movie_raw_id": list(range(10, 20)),
            "rating": [4.0] * 10,
            "event_time_utc": list(range(10, 101, 10)),
            "source_row": list(range(1, 11)),
        })
        show_split(ratings, "synthetic-normal")
        tied = ratings.copy(deep=True)
        tied["event_time_utc"] = [10, 20, 30, 40, 50, 60, 60, 60, 90, 100]
        show_split(tied, "synthetic-ties")
        same = ratings.copy(deep=True)
        same["event_time_utc"] = 10
        show_split(same, "synthetic-all-same-second")
        return 0
    except NotImplementedError as exc:
        print(f"未完成：{exc}")
        return 2
    except (ValueError, OSError, TypeError) as exc:
        print(f"失败：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
