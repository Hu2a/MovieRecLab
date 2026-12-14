"""Day06 工程编排：B训练排序，C固定候选对照；不读取D内容。"""

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml
from pydantic import Field

from .artifacts import PreparedRun, run_directory, runtime_versions, sha256, write_json
from .config import StrictModel
from .day03 import peak_working_set_bytes
from .day05 import load_routes
from .feature_store import load_features
from .ranking_store import load_ranking, save_ranking
from .recsys.contracts import TimeSplit, UserContext
from .recsys.evaluation.metrics import ndcg_at_k, recall_at_k
from .recsys.evaluation.protocol import build_queries, summarize
from .recsys.features.builder import FeatureBuilder
from .recsys.features.schema import FEATURE_VERSION
from .recsys.pipeline import Candidate, RecallPipeline
from .recsys.ranking.coarse_lr import CoarseLR
from .recsys.ranking.features import history_scores, select_features
from .recsys.ranking.fine_lgbm import FineLGBM
from .recsys.ranking.pipeline import RankingPipeline, check_scores


class RankingSettings(StrictModel):
    lr_c: float = Field(default=1., gt=0, allow_inf_nan=False)
    lr_max_iter: int = Field(default=500, gt=0, strict=True)
    num_leaves: int = Field(default=15, gt=1, strict=True)
    max_depth: int = Field(default=5, gt=0, strict=True)
    n_estimators: int = Field(default=200, gt=0, strict=True)
    learning_rate: float = Field(default=.05, gt=0, le=1, allow_inf_nan=False)
    min_child_samples: int = Field(default=30, gt=0, strict=True)


def make_pipeline(config, prepared, routes, runs, coarse, fine):
    a = prepared.window('A')
    builder = FeatureBuilder(a, pd.read_csv(prepared.path/'movies.csv'), routes,
        int(prepared.split_info['boundaries'][0]), runs, config.positive_threshold)
    recall = RecallPipeline(routes, set(int(m) for m in a.movie_raw_id),
        config.recall.limit, config.recall.fused_limit)
    return RankingPipeline(recall, builder, coarse, fine, runs,
                           config.coarse_limit, config.fine_limit)


def ranking_identity(config, prepared, runs, lineage):
    return {**prepared.identity, **runtime_versions(), 'dataset_id': config.dataset.name,
        'positive_threshold': config.positive_threshold, 'feature_version': FEATURE_VERSION,
        'model_runs': runs, 'model_lineage': lineage}


def train_models(config, prepared, routes, args, identity, output, record):
    if not args.feature_run:
        raise ValueError('--feature-run required; use a successful Day05 package')
    path = run_directory(config.artifacts.root, args.feature_run)
    # Day05标签仅B、特征仅A；必须检查实际冻结模型和当前源代码，不能只核验dtype。
    expected = {k: v for k, v in identity.items() if k != 'positive_threshold'}
    samples, base, feature_record = load_features(path, {**expected, 'run_id': args.feature_run,
        'prepare_run': args.prepare_run, 'fit_window': 'A', 'label_window': 'B',
        'feature_as_of': prepared.split_info['boundaries'][0]})
    if feature_record['config']['positive_threshold'] != config.positive_threshold:
        raise ValueError('Ranking feature threshold mismatch')
    current = config.model_dump(mode='json')
    for key in ('recall', 'seed', 'negative_ratio'):
        if feature_record['config'][key] != current[key]:
            raise ValueError(f'Ranking feature generation config mismatch: {key}')
    settings = RankingSettings.model_validate(yaml.safe_load(
        args.ranking_config.read_text(encoding='utf-8')))
    params = settings.model_dump()
    record.update(feature_run=args.feature_run, feature_manifest_sha256=sha256(path/'manifest.json'),
                  ranking_settings=params, ranker=args.ranker)
    write_json(output/'manifest.json', record)
    y, w = samples.label.to_numpy(), samples.sample_weight.to_numpy()
    coarse, fine = None, None
    if args.ranker in ('both', 'lr'):
        frame = select_features(base, 'coarse')
        coarse = CoarseLR.fit(frame, y, w, config.seed, params['lr_c'], params['lr_max_iter'])
        check_scores(coarse.score(frame.iloc[:8]), min(8, len(frame)))
    if args.ranker in ('both', 'lightgbm'):
        # 一次按用户计算历史向量，每个用户只用tA前A画像；C/D不进入训练。
        a = prepared.window('A')
        groups = {int(u): g for u, g in a.groupby('user_raw_id', sort=False)}
        embeddings = np.zeros(len(samples), dtype=np.float32)
        t_a = int(prepared.split_info['boundaries'][0])
        for user, rows in samples.groupby('user_raw_id', sort=True):
            context = UserContext(None, int(user), groups.get(int(user), a.iloc[:0]), t_a)
            candidates = [Candidate(int(m), (), {}, {}, 0.) for m in rows.movie_raw_id]
            embeddings[rows.index] = history_scores(context, candidates, routes['mf'])
        frame = select_features(base, 'fine', embeddings)
        tree_params = {k: v for k, v in params.items() if not k.startswith('lr_')}
        fine = FineLGBM.fit(frame, y, w, config.seed, **tree_params)
        check_scores(fine.score(frame.iloc[:8]), min(8, len(frame)))
    save_ranking(output, coarse, fine, record)


def compare_rankers(pipeline, split, threshold):
    """E3相同融合池RRF/LR/树；E4固定模型关闭粗排。真值仍为全合法I_A。"""
    enabled = {'rrf': (False, False)}
    if pipeline.coarse is not None:
        enabled['lr_only'] = (True, False)
    if pipeline.fine is not None:
        enabled['fine_only'] = (False, True)
    if pipeline.coarse is not None and pipeline.fine is not None:
        enabled['full'] = (True, True)
    results = {name: [] for name in enabled}
    for query in build_queries(split, threshold):
        context = query.context
        start = time.perf_counter()
        candidates, stages, report, _ = pipeline.retrieval.run(context)
        recall_ms = (time.perf_counter()-start)*1000
        for name, (coarse, fine) in enabled.items():
            selected, trace = candidates, stages
            if coarse or fine:
                selected, trace, _, _, _ = pipeline.run(context, coarse_enabled=coarse,
                    fine_enabled=fine, candidates=candidates, recall_stages=stages, report=report)
            ids = [c.movie_id for c in selected]
            row = {'user_id': context.dataset_user_id, 'relevant_count': len(query.relevant),
                'candidate_count': query.candidate_count, 'cold_user': query.cold_user,
                'unavailable_positive_count': query.unavailable_positive_count,
                'fused_positive_hits': len(query.relevant & {c.movie_id for c in candidates}),
                'recall_elapsed_ms': recall_ms, 'stages': trace}
            previous_hits = row['fused_positive_hits']
            for stage in trace:
                if stage['stage'] in ('coarse', 'fine'):
                    hits = len(query.relevant & {c['movie_raw_id'] for c in stage['candidates']})
                    row[f"{stage['stage']}_positive_hits"] = hits
                    row[f"{stage['stage']}_positive_lost"] = previous_hits-hits
                    previous_hits = hits
            for k in (10, 20):
                row[f'recall@{k}'] = recall_at_k(ids, query.relevant, k)
                row[f'ndcg@{k}'] = ndcg_at_k(ids, query.relevant, k)
            results[name].append(row)
    summary = {name: summarize(rows) for name, rows in results.items()}
    for name, rows in results.items():
        latency = {}
        for row in rows:
            latency.setdefault('recall', []).append(row['recall_elapsed_ms'])
            for stage in row['stages']:
                if 'elapsed_ms' in stage:
                    latency.setdefault(stage['stage'], []).append(stage['elapsed_ms'])
        summary[name]['latency_ms'] = {stage: {'p50': float(np.percentile(values, 50)),
            'p95': float(np.percentile(values, 95)), 'queries': len(values)}
            for stage, values in latency.items()}
        summary[name]['positive_loss'] = {stage: sum(row.get(f'{stage}_positive_lost', 0)
            for row in rows) for stage in ('coarse', 'fine') if any(
                f'{stage}_positive_lost' in row for row in rows)}
    paired = {}
    for name, rows in results.items():
        paired[name] = [{'user_id': row['user_id'],
            'ndcg@20_delta': None if row['relevant_count'] == 0
            else row['ndcg@20']-base['ndcg@20']}
            for row, base in zip(rows, results['rrf'], strict=True)]
    return summary, results, paired


def execute(args, config):
    if not args.prepare_run or config.feature_version != FEATURE_VERSION:
        raise ValueError('Explicit prepare run and compatible feature_version required')
    prepared = PreparedRun(config, args.prepare_run)
    runs = {'popularity': args.model_run, 'itemcf': args.itemcf_model_run, 'mf': args.mf_model_run}
    routes, lineage = load_routes(config, prepared, runs)
    identity = ranking_identity(config, prepared, runs, lineage)
    run_id = ('ranking-model-' if args.command == 'train-ranking' else 'ranking-evaluation-')
    run_id += datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = run_directory(config.artifacts.root, run_id)
    output.mkdir(parents=True, exist_ok=False)
    record = {**identity, 'run_id': run_id, 'prepare_run': args.prepare_run, 'status': 'running',
        'kind': 'ranking_model' if args.command == 'train-ranking' else 'ranking_evaluation',
        'fit_window': 'B', 'label_window': 'B' if args.command == 'train-ranking' else 'C',
        'config': config.model_dump(mode='json'), 'seed': config.seed,
        'selection': 'fixed hyperparameters; C comparison only; D untouched'}
    write_json(output/'manifest.json', record)
    start, status = time.perf_counter(), 'failed'
    try:
        if args.command == 'train-ranking':
            train_models(config, prepared, routes, args, identity, output, record)
        else:
            if not args.ranking_model_run:
                raise ValueError('--ranking-model-run required')
            path = run_directory(config.artifacts.root, args.ranking_model_run)
            coarse, fine, _ = load_ranking(path, {**identity, 'run_id': args.ranking_model_run,
                                                 'prepare_run': args.prepare_run})
            pipeline = make_pipeline(config, prepared, routes, runs, coarse, fine)
            a = prepared.window('A')
            split = TimeSplit({'A': a, 'B': prepared.window('B'), 'C': prepared.window('C'),
                'D': a.iloc[:0]}, tuple(prepared.split_info['boundaries']), prepared.manifest['split_id'])
            summary, rows, paired = compare_rankers(pipeline, split, config.positive_threshold)
            write_json(output/'comparison.json', summary)
            pd.json_normalize([{'strategy': name, **metrics} for name, metrics in summary.items()]
                ).to_csv(output/'comparison.csv', index=False, lineterminator='\n')
            write_json(output/'paired-rank-results.json', paired)
            for name, values in rows.items():
                write_json(output/f'{name}-per-user.json', values)
            files = {p.name: sha256(p) for p in output.iterdir() if p.name != 'manifest.json'}
            write_json(output/'manifest.json', {**record, 'status': 'success', 'files': files,
                'ranking_model_run': args.ranking_model_run,
                'ranking_manifest_sha256': sha256(path/'manifest.json')})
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
    print(f'Day06 {args.command}: {run_id}')
    return 0
