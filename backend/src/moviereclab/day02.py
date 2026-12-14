"""Day02 CLI orchestration. Learner algorithms remain in recsys."""

import json
from datetime import datetime, timezone

from .artifacts import PreparedRun, run_directory, runtime_versions, write_json
from .db.store import Store
from .model_store import load_model
from .recsys.evaluation.protocol import evaluate
from .recsys.recall.popularity import Popularity
from .services.recommendation import RecommendationService


def execute(args, config) -> int:
    if not args.prepare_run:
        raise ValueError("--prepare-run is required; never implicitly selects latest")
    prepared = PreparedRun(config, args.prepare_run)
    store = Store(config.artifacts.root / "day02" / config.dataset.name / "catalog.sqlite3")
    if args.command == "import-movies":
        print(json.dumps(store.import_prepared(prepared, config), ensure_ascii=False))
        return 0
    if args.command == "train":
        run_id = "popularity-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        manifest = {**prepared.identity, **runtime_versions(), "run_id": run_id,
                    "prepare_run": args.prepare_run, "dataset_id": config.dataset.name,
                    "positive_threshold": config.positive_threshold, "seed": config.seed,
                    "config": config.model_dump(mode="json"),
                    "kind": "popularity_model", "created_at": datetime.now(timezone.utc).isoformat()}
        output = run_directory(config.artifacts.root, run_id)
        try:
            model = Popularity.fit(prepared.window("A"), config)
            model.save(output, manifest)
        except Exception as exc:
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / "manifest.json", {**manifest, "status": "failed",
                       "error_code": "learning_incomplete" if isinstance(exc, NotImplementedError)
                       else "training_failed"})
            raise
        print(f"Popularity model saved: {run_id}")
        return 0
    if args.command == "evaluate":
        if not args.model_run:
            raise ValueError("--model-run is required")
        model, manifest = load_model(run_directory(config.artifacts.root, args.model_run),
                                     {**prepared.identity, **runtime_versions(),
                                      "run_id": args.model_run, "dataset_id": config.dataset.name,
                                      "positive_threshold": config.positive_threshold})
        run_id = "evaluation-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = run_directory(config.artifacts.root, run_id)
        output.mkdir(parents=True, exist_ok=False)
        record = {**manifest, "run_id": run_id, "kind": "popularity_evaluation",
                  "model_run": args.model_run, "split": "C", "status": "running"}
        write_json(output / "manifest.json", record)
        try:
            summary, per_user = evaluate(model, prepared.split(), config.positive_threshold)
            write_json(output / "metrics.json", summary)
            write_json(output / "per-user.json", per_user)
        except Exception:
            write_json(output / "manifest.json", {**record, "status": "failed"})
            raise
        write_json(output / "manifest.json", {**record, "status": "success"})
        print(f"C-window evaluation: {run_id}")
        return 0
    if store.metadata().get("identity") != {**prepared.identity, "dataset_id": config.dataset.name}:
        raise ValueError("Run import-movies for this snapshot first")
    if args.command == "recommend":
        result = RecommendationService(store, config, prepared, args.model_run,
                                       args.itemcf_model_run, args.mf_model_run,
                                       getattr(args, 'ranking_model_run', None)).recommend(
            args.user_id, args.k, args.genres, strategy=args.strategy,
            coarse_enabled=not getattr(args, 'disable_coarse', False),
            fine_enabled=not getattr(args, 'disable_fine', False),
            mmr_lambda=getattr(args, 'mmr_lambda', None))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "serve":
        import uvicorn

        from .api.app import create_app
        uvicorn.run(create_app(config, args.prepare_run, args.model_run, args.itemcf_model_run,
                              args.mf_model_run, getattr(args, 'ranking_model_run', None)),
                    host="127.0.0.1", port=args.port)
        return 0
    raise ValueError("Unknown Day02 command")
