"""Exercise 2 runner: call the learner's function without later exercises.

From backend: uv run --locked python ../scripts/inspect-quality.py --dataset ml-latest-small
"""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from moviereclab.config import load_config
from moviereclab.recsys.data.load import load_dataset
from moviereclab.recsys.data.quality import inspect_quality


def main() -> int:
    parser = argparse.ArgumentParser(description="Run only the Exercise 2 quality report")
    parser.add_argument("--dataset", choices=["ml-latest-small", "ml-1m"], required=True)
    args = parser.parse_args()
    try:
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs/base.yaml")
        frames = load_dataset(config.dataset.root, args.dataset)
        report = inspect_quality(frames)
        payload = asdict(report)
        payload["dataset_id"] = args.dataset
        payload["kind"] = "quality_inspection_only"
        payload["status"] = "review_required" if report.issues else "no_issues_reported"
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        destination = config.artifacts.root / "quality" / run_id
        destination.mkdir(parents=True, exist_ok=False)
        content = json.dumps(
            payload, ensure_ascii=False, indent=2, allow_nan=False,
            default=lambda value: value.item(),
        )
        output = destination / f"{args.dataset}.json"
        output.write_text(content, encoding="utf-8")
        print(content)
        print(f"Report saved: {output}")
        return 1 if report.issues else 0
    except NotImplementedError as exc:
        print(f"未完成：{exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError, TypeError) as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
