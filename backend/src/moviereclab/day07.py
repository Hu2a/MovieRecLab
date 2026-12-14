"""Day07工程编排：C固定Top80扫描lambda；不训练、不读取D标签。"""

import math
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .artifacts import PreparedRun, read_json, run_directory, sha256, write_json
from .day03 import peak_working_set_bytes
from .day05 import load_routes
from .day06 import make_pipeline, ranking_identity
from .ranking_store import load_ranking
from .recsys.contracts import TimeSplit
from .recsys.evaluation.diversity import genre_coverage_at_k, ild_at_k
from .recsys.evaluation.metrics import ndcg_at_k, recall_at_k
from .recsys.evaluation.protocol import build_queries, summarize
from .recsys.rerank.mmr import GenreCatalog, apply_mmr, genre_vectors

LAMBDAS = (1., .8, .5, .2)
CONTENT_FILES = {'comparison.json', 'comparison.csv', 'per-user.json', 'resources.json'}


def compare_mmr(pipeline, split, vectors, threshold):
    """同一用户只调用一次完整排序；每个lambda复用相同顺序、模型、真值。"""
    vectors = GenreCatalog(vectors)
    results = {f'lambda_{value:g}': [] for value in LAMBDAS}
    for query in build_queries(split, threshold):
        start = time.perf_counter()
        pool, stages, _, scores, _ = pipeline.run(query.context)
        upstream_ms = (time.perf_counter()-start)*1000
        pool_ids = [c.movie_id for c in pool]
        for value in LAMBDAS:
            selected, trace, explanation = apply_mmr(pool, vectors, 20, value)
            ids = [c.movie_id for c in selected]
            if value == 1. and ids != pool_ids[:20]:
                raise ValueError('lambda=1 must restore last ranking order')
            row = {'user_id': query.context.dataset_user_id,
                'relevant_count': len(query.relevant), 'candidate_count': query.candidate_count,
                'cold_user': query.cold_user,
                'unavailable_positive_count': query.unavailable_positive_count,
                'pool_ids': pool_ids, 'selected_ids': ids, 'ranking_scores': scores,
                'upstream_elapsed_ms': upstream_ms, 'mmr_elapsed_ms': trace['elapsed_ms'],
                'stages': [*stages, trace], 'rerank_steps': trace['candidates'],
                'genre_missing_count': sum(explanation[mid]['genre_missing'] for mid in ids)}
            fused_ids = {item['movie_raw_id'] for stage in stages
                         if stage['stage'] in {'fusion', 'fallback'}
                         for item in stage.get('candidates', [])}
            previous = len(query.relevant & fused_ids) if fused_ids else None
            for stage in row['stages']:
                if stage['stage'] not in {'coarse', 'fine', 'mmr'}:
                    continue
                hits = len(query.relevant & {c['movie_raw_id'] for c in stage['candidates']})
                row[f"{stage['stage']}_positive_hits"] = hits
                if previous is not None:
                    row[f"{stage['stage']}_positive_lost"] = previous-hits
                previous = hits
            for k in (10, 20):
                row[f'recall@{k}'] = recall_at_k(ids, query.relevant, k)
                row[f'ndcg@{k}'] = ndcg_at_k(ids, query.relevant, k)
                row[f'ild@{k}'] = ild_at_k(ids, vectors, k)
                row[f'genre_coverage@{k}'] = genre_coverage_at_k(ids, vectors, k)
            if value != 1.:
                # 上游排序对四lambda完全相同，完整候选/打分只在lambda_1保存一份。
                row['upstream_ref'] = {'strategy': 'lambda_1',
                                       'user_id': query.context.dataset_user_id}
                row.pop('ranking_scores')
                row['stages'] = [
                    {key: item for key, item in stage.items() if key != 'candidates'}
                    for stage in stages] + [trace]
            results[f'lambda_{value:g}'].append(row)
    comparison = {}
    for value in LAMBDAS:
        key = f'lambda_{value:g}'
        rows = results[key]
        summary = {'lambda_value': value, **summarize(rows)}
        for k in (10, 20):
            # 多样性对全部查询中可计算者宏平均，和相关性合格用户分母分开。
            for metric in ('ild', 'genre_coverage'):
                values = [r[f'{metric}@{k}'] for r in rows if r[f'{metric}@{k}'] is not None]
                summary[f'{metric}@{k}'] = sum(values)/len(values) if values else None
                summary[f'{metric}_users@{k}'] = len(values)
            union = {mid for r in rows for mid in r['selected_ids'][:k]}
            summary[f'item_coverage@{k}'] = len(union)/len(vectors) if vectors else None
        summary['genre_missing_count'] = sum(r['genre_missing_count'] for r in rows)
        summary['latency_ms'] = {}
        for name, column in (('upstream', 'upstream_elapsed_ms'), ('mmr', 'mmr_elapsed_ms')):
            values = [r[column] for r in rows]
            summary['latency_ms'][name] = {'p50': float(np.percentile(values, 50)) if values else None,
                'p95': float(np.percentile(values, 95)) if values else None}
        summary['positive_loss'] = {stage: sum(r.get(f'{stage}_positive_lost', 0) for r in rows)
                                    for stage in ('coarse', 'fine', 'mmr')}
        deltas = [r['ndcg@20']-b['ndcg@20'] for r, b in zip(rows, results['lambda_1'], strict=True)
                  if r['relevant_count'] > 0]
        summary['ndcg@20_delta_vs_lambda1'] = sum(deltas)/len(deltas) if deltas else None
        comparison[key] = summary
    return comparison, results


def execute(args, config):
    if not args.prepare_run or not args.ranking_model_run:
        raise ValueError('--prepare-run and --ranking-model-run required')
    if args.disable_coarse or args.disable_fine:
        raise ValueError('E6 requires full fixed ranking; stage ablations are separate experiments')
    prepared = PreparedRun(config, args.prepare_run)
    runs = {'popularity': args.model_run, 'itemcf': args.itemcf_model_run, 'mf': args.mf_model_run}
    routes, lineage = load_routes(config, prepared, runs)
    identity = ranking_identity(config, prepared, runs, lineage)
    path = run_directory(config.artifacts.root, args.ranking_model_run)
    coarse, fine, _ = load_ranking(path, {**identity, 'run_id': args.ranking_model_run,
                                         'prepare_run': args.prepare_run})
    if coarse is None or fine is None:
        raise ValueError('E6 requires both coarse and fine models')
    pipeline = make_pipeline(config, prepared, routes, runs, coarse, fine)
    run_id = 'mmr-evaluation-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = run_directory(config.artifacts.root, run_id)
    output.mkdir(parents=True, exist_ok=False)
    record = {**identity, 'kind': 'mmr_evaluation', 'run_id': run_id, 'status': 'running',
        'prepare_run': args.prepare_run, 'ranking_model_run': args.ranking_model_run,
        'ranking_manifest_sha256': sha256(path/'manifest.json'), 'label_window': 'C',
        'lambdas': list(LAMBDAS), 'k': [10, 20], 'config': config.model_dump(mode='json'),
        'selection': 'C comparison only; freeze chosen lambda before final D; D not evaluated',
        'relevance': '(N-1-zero_based_position)/(N-1); singleton=1',
        'tie_break': 'mmr descending, relevance descending, raw_id ascending',
        'diversity_population': 'all queries with defined metric; report each denominator',
        'latency_protocol': 'single process, no warmup; upstream shared across lambdas; no HTTP'}
    write_json(output/'manifest.json', record)
    start, status = time.perf_counter(), 'failed'
    try:
        a = prepared.window('A')
        split = TimeSplit({'A': a, 'B': prepared.window('B'), 'C': prepared.window('C'),
            'D': a.iloc[:0]}, tuple(prepared.split_info['boundaries']), prepared.manifest['split_id'])
        all_vectors = genre_vectors(pd.read_csv(prepared.path/'movies.csv'))
        vectors = {int(mid): all_vectors[int(mid)] for mid in sorted(set(a.movie_raw_id))}
        summary, rows = compare_mmr(pipeline, split, vectors, config.positive_threshold)
        write_json(output/'comparison.json', summary)
        pd.json_normalize([{'strategy': name, **value} for name, value in summary.items()]
            ).to_csv(output/'comparison.csv', index=False, lineterminator='\n')
        write_json(output/'per-user.json', rows)
        status = 'success'
    except Exception as exc:
        record['error_code'] = ('learning_incomplete' if isinstance(exc, NotImplementedError)
                                else 'execution_failed')
        raise
    finally:
        write_json(output/'resources.json', {'status': status,
            'wall_seconds': time.perf_counter()-start,
            'process_peak_working_set_bytes': peak_working_set_bytes()})
        record['status'] = status
        if status == 'success':
            record['files'] = {name: sha256(output/name) for name in sorted(CONTENT_FILES)}
        write_json(output/'manifest.json', record)
    print(f'Day07 evaluate-mmr: {run_id}')
    return 0


def load_comparison(root, run_id):
    """只读指定成功run；禁止路径穿越，只返回汇总与非敏感版本信息。"""
    path = run_directory(root, run_id)
    record = read_json(path/'manifest.json')
    if (record.get('kind') != 'mmr_evaluation' or record.get('status') != 'success'
            or record.get('run_id') != run_id or record.get('label_window') != 'C'
            or set(record.get('files', {})) != CONTENT_FILES):
        raise ValueError('Successful Day07 C run required')
    for name in CONTENT_FILES:
        file = (path/name).resolve()
        if not file.is_relative_to(path) or sha256(file) != record['files'][name]:
            raise ValueError('Experiment checksum mismatch')
    summary = read_json(path/'comparison.json')
    if set(summary) != {f'lambda_{v:g}' for v in LAMBDAS}:
        raise ValueError('Invalid lambda comparison')
    for value in LAMBDAS:
        row = summary[f'lambda_{value:g}']
        if row['lambda_value'] != value:
            raise ValueError('Invalid lambda value')
        for key in ('ndcg@20', 'recall@20', 'ild@20', 'genre_coverage@20'):
            number = row[key]
            if number is not None and (type(number) not in (int, float)
                                       or not math.isfinite(number) or not 0 <= number <= 1):
                raise ValueError('Invalid experiment metric')
    keys = ('run_id', 'dataset_id', 'prepare_run', 'ranking_model_run', 'label_window',
            'code_hash', 'lock_hash', 'split_id', 'selection', 'latency_protocol')
    return {'manifest': {key: record[key] for key in keys}, 'comparison': summary}
