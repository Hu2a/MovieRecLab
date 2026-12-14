"""Runnable infrastructure and explicit learner blockers; no training claims."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .artifacts import sha256
from .config import load_config
from .package_audit import audit_packages
from .recsys.data.load import load_dataset
from .recsys.data.mapping import build_mappings
from .recsys.data.quality import inspect_quality
from .recsys.data.split import split_by_time
from .smoke import smoke


def main() -> int:
    parser = argparse.ArgumentParser(description="MovieRecLab data and Day01-Day07 scaffold")
    parser.add_argument("command", choices=["smoke", "verify-packages", "prepare",
                                           "import-movies", "train", "evaluate", "recommend", "serve",
                                           "build-ranking", "train-ranking", "evaluate-ranking", "evaluate-mmr"])
    parser.add_argument("--config", type=Path, default=Path("../configs/base.yaml"))
    parser.add_argument("--prepare-run")
    parser.add_argument("--model-run")
    parser.add_argument("--strategy", choices=["popularity", "itemcf", "mf", "fusion", "ranking", "mmr"], default="popularity")
    parser.add_argument('--mmr-lambda', type=float, help='MMR only; default from base config')
    parser.add_argument('--feature-run', help='Day05 ranking-features run ID')
    parser.add_argument('--ranking-model-run', help='Day06 ranking-model run ID')
    parser.add_argument('--ranking-config', type=Path, default=Path('../configs/experiments/ranking.yaml'))
    parser.add_argument('--ranker', choices=['lr', 'lightgbm', 'both'], default='both')
    parser.add_argument('--disable-coarse', action='store_true')
    parser.add_argument('--disable-fine', action='store_true')
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--mf-model-run", help="MF training run ID")
    parser.add_argument("--itemcf-model-run", help="ItemCF package for serve/recommend")
    parser.add_argument("--baseline-model-run", help="Popularity package for ItemCF C comparison")
    parser.add_argument("--user-id", type=int)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--genres", action="append", default=[])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        if args.command == "smoke":
            print(json.dumps(smoke(), ensure_ascii=False, indent=2))
            return 0
        config = load_config(args.config)
        if args.mmr_lambda is not None:
            from .recsys.rerank.mmr import validate_request
            validate_request(args.k, args.mmr_lambda)
            if args.command != 'recommend' or args.strategy != 'mmr':
                raise ValueError('--mmr-lambda requires recommend --strategy mmr')
        if args.command == 'evaluate-mmr':
            from .day07 import execute
            return execute(args, config)
        if args.strategy == 'mmr' and args.command in {'train', 'evaluate'}:
            raise ValueError('MMR has no trainable weights; use evaluate-mmr')
        if args.command in {'train-ranking', 'evaluate-ranking'}:
            from .day06 import execute
            return execute(args, config)
        if args.strategy == 'ranking' and args.command in {'train', 'evaluate'}:
            raise ValueError('Use train-ranking / evaluate-ranking for ranking models')
        if args.command == "build-ranking" or (
                args.command == "evaluate" and args.strategy == "fusion"):
            from .day05 import execute
            return execute(args, config)
        if args.command == "train" and args.strategy == "fusion":
            raise ValueError("Fusion has no trainable weights; use build-ranking or evaluate")
        if args.command in {"import-movies", "train", "evaluate", "recommend", "serve"}:
            if args.strategy == "mf" and args.command in {"train", "evaluate"}:
                from .day04 import execute
                return execute(args, config)
            if args.strategy == "itemcf" and args.command in {"train", "evaluate"}:
                from .day03 import execute
                return execute(args, config)
            from .day02 import execute
            return execute(args, config)
        if args.command == "verify-packages":
            report = audit_packages(config.dataset.root)
            destination = config.artifacts.root / "day01" / "package-audit.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"Archive verification complete: {destination}")
            print(f"Official MD5: {report['official_1m_md5']['status']}")
            return 0
        frames = load_dataset(config.dataset.root, config.dataset.name)
        quality = inspect_quality(frames)
        if quality.issues:
            raise ValueError("Quality issues require review; no automatic cleaning or splitting")
        split = split_by_time(frames.ratings, config.split.quantiles)
        mapping = build_mappings(split.windows["A"])
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        destination = config.artifacts.root / "runs" / run_id
        destination.mkdir(parents=True, exist_ok=False)

        def write_json(name, payload):
            (destination / name).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, default=lambda x: x.item()),
                encoding="utf-8",
            )

        manifest = {
            "status": "running",
            "kind": "data_preparation",
            "run_id": run_id,
            "protocol_id": config.protocol_id,
            "seed": config.seed,
        }
        write_json("manifest.json", manifest)
        try:
            write_json("quality.json", asdict(quality))
            write_json("mapping.json", asdict(mapping))
            write_json(
                "split.json",
                {
                    "boundaries": split.boundaries,
                    "split_id": split.split_id,
                    "sizes": {k: len(v) for k, v in split.windows.items()},
                },
            )
            write_json("config.json", config.model_dump(mode="json"))
            for name, window in split.windows.items():
                window.to_csv(destination / f"window-{name}.csv", index=False)
            frames.movies.to_csv(destination / "movies.csv", index=False)
            source = config.dataset.root / f"{config.dataset.name}.zip"
            manifest.update(
                status="success",
                dataset_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                mapping_hash=mapping.mapping_hash,
                split_id=split.split_id,
                dataset_id=config.dataset.name,
                files={path.name: sha256(path) for path in destination.iterdir()
                       if path.name != "manifest.json"},
            )
        except Exception:
            manifest["status"] = "failed"
            write_json("manifest.json", manifest)
            raise
        write_json("manifest.json", manifest)
        print(f"Data preparation complete (not model evaluation): {destination}")
        return 0
    except NotImplementedError as exc:
        print(f"未完成：{exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
