"""Day05 离线编排：A冻结三路 -> B标签 -> tA画像特征。C/D不进入构建。"""

import time
from datetime import datetime, timezone

import pandas as pd

from .artifacts import PreparedRun, run_directory, runtime_versions, sha256, write_json
from .day03 import peak_working_set_bytes
from .feature_store import save_features, validate_samples
from .itemcf_store import load_itemcf
from .mf_store import load_mf
from .model_store import load_model
from .recsys.contracts import UserContext
from .recsys.data.ranking_samples import build_ranking_samples
from .recsys.evaluation.protocol import evaluate
from .recsys.features.builder import FeatureBuilder
from .recsys.features.schema import FEATURE_VERSION
from .recsys.pipeline import Candidate, RecallPipeline, fuse_rrf


def load_routes(config, prepared, runs):
    identity = {**prepared.identity, **runtime_versions(), 'dataset_id': config.dataset.name,
                'positive_threshold': config.positive_threshold}
    models, lineage = {}, {}
    for name, loader in (('popularity', load_model), ('itemcf', load_itemcf), ('mf', load_mf)):
        if not runs.get(name):
            raise ValueError(f"Explicit {name} model run required")
        directory = run_directory(config.artifacts.root, runs[name])
        if name == 'mf':
            directory /= 'checkpoint'
        models[name], _ = loader(directory, {**identity, 'run_id': runs[name]})
        lineage[name] = {'run_id': runs[name], 'manifest_sha256': sha256(directory/'manifest.json')}
    catalog = {int(m) for m in prepared.mapping['movie_to_index']}
    if (set(models['popularity'].counts) != catalog
            or set(models['itemcf'].neighbors) != catalog or set(models['mf'].item_ids) != catalog):
        raise ValueError("Frozen route catalogs must all equal I_A")
    return models, lineage


def build_dataset(prepared, config, routes, runs, output, record):
    a, b = prepared.window('A'), prepared.window('B')
    t_a = int(prepared.split_info['boundaries'][0])
    if ((a.event_time_utc >= t_a).any() or (b.event_time_utc < t_a).any()
            or (b.event_time_utc >= prepared.split_info['boundaries'][1]).any()):
        raise ValueError("A/B time boundaries mismatch")
    samples = build_ranking_samples(a, b, config.seed, config.negative_ratio,
                                     config.positive_threshold)
    validate_samples(samples)
    movies = pd.read_csv(prepared.path/'movies.csv')
    builder = FeatureBuilder(a, movies, routes, t_a, runs, config.positive_threshold)
    pipeline = RecallPipeline(routes, set(a.movie_raw_id), config.recall.limit,
                              config.recall.fused_limit)
    groups = {int(u): g for u, g in a.groupby('user_raw_id', sort=False)}
    matrices, reports = [], []
    for user, rows in samples.groupby('user_raw_id', sort=True):
        context = UserContext(None, int(user), groups.get(int(user), a.iloc[:0]).copy(), t_a)
        fused, stages, report, route_hits = pipeline.run(context)
        all_hits = fuse_rrf(route_hits, sum(len(v) for v in route_hits.values()) or 1)
        lookup = {c.movie_id: c for c in all_hits}
        # 保留fallback身份；被400预算裁掉的正常召回仍保留原始TopN rank。
        lookup.update({c.movie_id: c for c in fused if c.fallback})
        # 训练对象来自I_A，未召回样本仍保留；分数由Builder全库计算，rank缺失。
        candidates = [lookup.get(int(m), Candidate(int(m), (), {}, {}, 0.))
                      for m in rows.movie_raw_id]
        matrices.append(builder.transform(context, candidates, FEATURE_VERSION, runs))
        positives = set(int(m) for m in rows.loc[rows.label == 1, 'movie_raw_id'])
        hit_sets = {s: {h.movie_id for h in hits} for s, hits in route_hits.items()}
        # B训练报告只需阶段数量/耗时；完整在线逐候选trace不为每个训练用户复制。
        stage_counts = [{key: value for key, value in stage.items() if key != 'candidates'}
                        for stage in stages]
        reports.append({'user_raw_id': int(user), **report, 'stages': stage_counts,
                        'sample_positive_count': len(positives),
                        'route_positive_hits': {s: len(ids & positives) for s, ids in hit_sets.items()},
                        'unique_positive_hits': {s: len((ids - set().union(*(
                            v for name, v in hit_sets.items() if name != s))) & positives)
                            for s, ids in hit_sets.items()},
                        'fused_positive_hits': len(positives & {c.movie_id for c in fused})})
    features = pd.concat(matrices, ignore_index=True)
    save_features(output, samples, features, builder.item_stats, reports, record)


def execute(args, config):
    if not args.prepare_run:
        raise ValueError("--prepare-run required")
    if set(config.recall.routes) != {'popularity', 'itemcf', 'mf'}:
        raise ValueError("Day05 requires recall.routes = popularity, itemcf, mf; Swing is reserved")
    if args.command == 'build-ranking' and config.feature_version != FEATURE_VERSION:
        raise ValueError(f"Set config feature_version to {FEATURE_VERSION} before building features")
    prepared = PreparedRun(config, args.prepare_run)
    runs = {'popularity': args.model_run, 'itemcf': args.itemcf_model_run, 'mf': args.mf_model_run}
    routes, lineage = load_routes(config, prepared, runs)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_id = ('ranking-features-' if args.command == 'build-ranking' else 'fusion-evaluation-')+stamp
    output = run_directory(config.artifacts.root, run_id)
    output.mkdir(parents=True, exist_ok=False)
    record = {**prepared.identity, **runtime_versions(), 'run_id': run_id,
        'prepare_run': args.prepare_run, 'dataset_id': config.dataset.name,
        'kind': 'ranking_features' if args.command == 'build-ranking' else 'fusion_evaluation',
        'status': 'running', 'model_runs': runs, 'model_lineage': lineage,
        'feature_version': FEATURE_VERSION, 'seed': config.seed,
        'fit_window': 'A', 'label_window': 'B', 'feature_as_of': prepared.split_info['boundaries'][0],
        'config': config.model_dump(mode='json')}
    write_json(output/'manifest.json', record)
    start, status = time.perf_counter(), 'failed'
    try:
        if args.command == 'build-ranking':
            build_dataset(prepared, config, routes, runs, output, record)
        else:
            pipeline = RecallPipeline(routes, set(routes['mf'].item_ids),
                                      config.recall.limit, config.recall.fused_limit)
            split = prepared.split()
            comparison = {}
            for name, model in {**routes, 'fusion': pipeline}.items():
                metrics, users = evaluate(model, split, config.positive_threshold)
                comparison[name] = metrics
                write_json(output/f'{name}-per-user.json', users)
            write_json(output/'comparison.json', comparison)
            write_json(output/'manifest.json', {**record, 'status': 'success',
                'label_window': 'C', 'feature_as_of': prepared.split_info['boundaries'][1]})
        status = 'success'
    except Exception as exc:
        write_json(output/'manifest.json', {**record, 'status': 'failed',
            'error_code': 'learning_incomplete' if isinstance(exc, NotImplementedError)
            else 'execution_failed'})
        raise
    finally:
        write_json(output/'resources.json', {'status': status,
            'wall_seconds': time.perf_counter()-start,
            'process_peak_working_set_bytes': peak_working_set_bytes()})
    print(f"Day05 {args.command}: {run_id}")
    return 0
