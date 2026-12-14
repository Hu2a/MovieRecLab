"""Day04 A内选轮数 -> 全A重训 -> 冻结包；核心训练仅调用学习函数。"""
import time
from datetime import datetime, timezone

import torch

from .artifacts import PreparedRun, run_directory, runtime_versions, write_json
from .day03 import peak_working_set_bytes
from .mf_store import load_mf
from .model_store import load_model
from .recsys.contracts import TimeSplit
from .recsys.evaluation.protocol import evaluate
from .recsys.recall.mf import epoch_loader, initialize_training, train_epoch


def internal_split(a):
    if a.empty:
        raise ValueError("A is empty")
    times = a.event_time_utc.sort_values()
    cutoff = int(times.iloc[min(int(len(times)*.8), len(times)-1)])
    train = a.loc[a.event_time_utc < cutoff].copy()
    valid = a.loc[a.event_time_utc >= cutoff].copy()
    if train.empty or valid.empty:
        raise ValueError("A internal time split is empty; cannot select epochs")
    empty = a.iloc[:0].copy()
    return TimeSplit({"A": train, "B": empty, "C": valid, "D": empty},
                     (cutoff, cutoff, int(times.max())+1), "mf-internal-a-v1")


def fit_with_validation(a, config, device, output, manifest):
    split = internal_split(a)
    model, histories = initialize_training(split.windows['A'], config, device)
    optimizer = torch.optim.Adam(model.model.parameters(), lr=config.mf.learning_rate)
    curve, best, best_epoch = [], None, None
    for epoch in range(1, config.mf.max_epochs+1):
        loss = train_epoch(model.model, epoch_loader(split.windows['A'], model, histories, config, epoch),
                           optimizer, config.mf.regularization)
        metrics, _ = evaluate(model, split, config.positive_threshold)
        value = metrics['ndcg@20']
        if value is None:
            raise ValueError("A validation has no eligible users; cannot select epochs")
        curve.append({"epoch": epoch, "loss": loss, "validation": metrics})
        write_json(output/'training-curve.json', {"selection": curve, "refit": []})
        print(f"A validation epoch={epoch} loss={loss:.6f} ndcg@20={value:.6f}", flush=True)
        if best is None or value > best:
            best, best_epoch = value, epoch
    # 严格大于更新，平局选择最早轮。重新初始化后在全部A训练同样轮数。
    model, histories = initialize_training(a, config, device)
    optimizer = torch.optim.Adam(model.model.parameters(), lr=config.mf.learning_rate)
    refit = []
    for epoch in range(1, best_epoch+1):
        loss = train_epoch(model.model, epoch_loader(a, model, histories, config, epoch),
                           optimizer, config.mf.regularization)
        refit.append({"epoch": epoch, "loss": loss})
        write_json(output/'training-curve.json', {"selection": curve, "refit": refit})
    write_json(output/'selection.json', {"scope": "A internal 80/20 timestamp split",
        "cutoff": split.boundaries[0], "selected_epochs": best_epoch, "ndcg@20": best,
        "train_events": len(split.windows['A']), "valid_events": len(split.windows['C'])})
    seen = {int(u): set(g.movie_raw_id) for u,g in a.groupby('user_raw_id')}
    excluded = sum(not (set(model.item_ids)-seen[u]) for u in histories)
    model.save(output/'checkpoint', {**manifest, "selected_epochs": best_epoch})
    write_json(output/'model-card.json', {"algorithm": "BPR-MF", "fit_window": "A",
        "selected_epochs": best_epoch, "excluded_saturated_users": excluded,
        "negative_ratio": 1, "negative_pool": "I_A minus all A ratings; future unknown",
        "cold_user": "history_embedding mean of recent positive item vectors; empty -> []",
        "limitations": ["unobserved negatives may be false negatives", "scores are not CTR",
                        "known users use frozen A vectors", "no recommendation quality claim yet"]})
    return model


def execute(args, config):
    if not args.prepare_run:
        raise ValueError("--prepare-run is required")
    prepared = PreparedRun(config, args.prepare_run)
    identity = {**prepared.identity, **runtime_versions(), "dataset_id": config.dataset.name,
                "positive_threshold": config.positive_threshold}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_id = ('mf-' if args.command == 'train' else 'mf-evaluation-')+stamp
    output = run_directory(config.artifacts.root, run_id)
    output.mkdir(parents=True, exist_ok=False)
    record = {**identity, "run_id": run_id, "prepare_run": args.prepare_run,
              "kind": "mf_training" if args.command == 'train' else 'mf_evaluation',
              "status": "running", "seed": config.seed, "device": args.device,
              "torch_version": torch.__version__, "config": config.model_dump(mode='json')}
    write_json(output/'manifest.json', record)
    start = time.perf_counter()
    status = 'failed'
    try:
        if args.command == 'train':
            fit_with_validation(prepared.window('A'), config, args.device, output, record)
        elif args.command == 'evaluate':
            if not args.model_run:
                raise ValueError("MF evaluation requires --model-run")
            model, _ = load_mf(run_directory(config.artifacts.root, args.model_run)/'checkpoint',
                               {**identity, 'run_id': args.model_run})
            split = prepared.split()
            metrics, users = evaluate(model, split, config.positive_threshold)
            write_json(output/'metrics.json', metrics)
            write_json(output/'per-user.json', users)
            record.update(model_run=args.model_run, split='C')
            if args.baseline_model_run:
                baseline, _ = load_model(run_directory(config.artifacts.root, args.baseline_model_run), identity)
                base, rows = evaluate(baseline, split, config.positive_threshold)
                write_json(output/'baseline-metrics.json', base)
                write_json(output/'baseline-per-user.json', rows)
                write_json(output/'comparison.json', {"mf": metrics, "popularity": base,
                    "baseline_model_run": args.baseline_model_run,
                    "delta_mf_minus_popularity": {k: None if metrics[k] is None or base[k] is None
                        else metrics[k]-base[k] for k in ('recall@10','recall@20','ndcg@10','ndcg@20')}})
        else:
            raise ValueError("Unsupported MF command")
        status = 'success'
        write_json(output/'manifest.json', {**record, "status": status})
    except Exception as exc:
        write_json(output/'manifest.json', {**record, "status": "failed",
            "error_code": "learning_incomplete" if isinstance(exc, NotImplementedError) else "execution_failed"})
        raise
    finally:
        write_json(output/'resources.json', {"status": status, "wall_seconds": time.perf_counter()-start,
            "process_peak_working_set_bytes": peak_working_set_bytes(),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device=='cuda' else None})
    print(f"MF {args.command}: {run_id}")
    return 0
