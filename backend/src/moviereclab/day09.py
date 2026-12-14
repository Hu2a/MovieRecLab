"""Day09批量实验工程入口：模型只读，网站数据库不参与离线实验。"""

import argparse
import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .artifacts import PreparedRun, read_json, run_directory, sha256, write_json
from .config import load_config
from .day05 import load_routes
from .day06 import make_pipeline, ranking_identity
from .ranking_store import load_ranking
from .recsys.contracts import TimeSplit
from .recsys.evaluation.diversity import ild_at_k
from .recsys.evaluation.experiments import (
    activity_group,
    build_window_queries,
    paired_bootstrap,
    source_diagnostics,
    stage_positive_loss,
)
from .recsys.evaluation.metrics import ndcg_at_k, recall_at_k
from .recsys.evaluation.protocol import summarize
from .recsys.pipeline import RecallPipeline
from .recsys.rerank.mmr import apply_mmr, genre_vectors


class EmptyRoute:
    def recall(self, context, limit, as_of):
        return []


STRATEGIES = {'full', 'no_coarse', 'no_fine', 'no_mmr', 'popularity', 'itemcf', 'mf',
              'fusion', 'lr_only', 'fine_only', 'without_popularity', 'without_itemcf', 'without_mf'}


def read_result(root, run_id):
    directory = run_directory(root, run_id)
    record = read_json(directory/'manifest.json')
    if record.get('kind') != 'day09_evaluation' or record.get('status') != 'success':
        raise ValueError('Successful Day09 run required')
    if record.get('run_id') != run_id:
        raise ValueError('Run ID mismatch')
    for name in ('summary.json', 'per-user.json', 'paired.json', 'report.csv', 'report.md'):
        if record.get('files', {}).get(name) != sha256(directory/name):
            raise ValueError('Experiment integrity mismatch')
    return {'manifest': record, 'summary': read_json(directory/'summary.json'),
            'paired': read_json(directory/'paired.json')}


def evaluate(pipeline, split, vectors, threshold, strategies, lambdas, seed, repeats, window='C'):
    queries = build_window_queries(split, threshold, window)
    results = {s: [] for s in strategies}
    results.update({f'lambda_{v:g}': [] for v in lambdas})
    a = split.windows['A']
    for query_index, query in enumerate(queries):
        if query_index % 100 == 0:
            print(f'{window} queries {query_index}/{len(queries)}', flush=True)
        ctx = query.context
        fused, stages, report, hits = pipeline.retrieval.run(ctx)
        diagnostics = source_diagnostics({s: [h.movie_id for h in hs] for s, hs in hits.items()},
                                         query.relevant)
        ranked_cache = {}
        for name in results:
            start = time.perf_counter()
            current, trace = fused, stages
            variant = copy.copy(pipeline)
            if name.startswith('without_'):
                routes = {s: (EmptyRoute() if s == name.removeprefix('without_') else route)
                          for s, route in pipeline.retrieval.routes.items()}
                variant.retrieval = RecallPipeline(routes, pipeline.retrieval.item_ids,
                    pipeline.retrieval.route_limit, pipeline.retrieval.fused_limit)
                current, trace, report2, _ = variant.retrieval.run(ctx)
            else:
                report2 = report
            if name in {'popularity', 'itemcf', 'mf'}:
                ids = [h.movie_id for h in hits[name]][:20]
            else:
                if name != 'fusion':
                    coarse = name not in {'no_coarse', 'fine_only'}
                    fine = name not in {'no_fine', 'lr_only'}
                    cache_key = (name if name.startswith('without_') else 'shared', coarse, fine)
                    if cache_key not in ranked_cache:
                        ranked_cache[cache_key] = variant.run(ctx, coarse_enabled=coarse,
                            fine_enabled=fine, candidates=current, recall_stages=trace, report=report2)
                    current, trace, _, _, _ = ranked_cache[cache_key]
                if name not in {'fusion', 'no_mmr', 'lr_only', 'fine_only'}:
                    value = float(name.split('_', 1)[1]) if name.startswith('lambda_') else lambdas[0]
                    current, mmr_trace, _ = apply_mmr(current[:pipeline.fine_limit], vectors, 20, value)
                    trace = [*trace, mmr_trace]
                ids = [c.movie_id for c in current[:20]]
            losses, previous = {}, [c.movie_id for c in fused]
            if name.startswith('without_'):
                previous = [c['movie_raw_id'] for t in trace if t['stage'] in {'fusion', 'fallback'}
                            for c in t.get('candidates', [])]
            for t in trace:
                if t['stage'] in {'coarse', 'fine', 'mmr'}:
                    after = [c['movie_raw_id'] for c in t.get('candidates', [])]
                    losses[t['stage']] = stage_positive_loss(previous, after, query.relevant)
                    previous = after
            row = {'user_id': ctx.dataset_user_id, 'relevant_count': len(query.relevant),
                'candidate_count': query.candidate_count, 'cold_user': query.cold_user,
                'unavailable_positive_count': query.unavailable_positive_count,
                'cold_context': ctx.history.empty,
                'group': activity_group(a, ctx.dataset_user_id, threshold), 'ids': ids,
                'elapsed_ms': (time.perf_counter()-start)*1000,
                'source_diagnostics': diagnostics, 'positive_loss': losses}
            for k in (10, 20):
                row[f'ndcg@{k}'] = ndcg_at_k(ids, query.relevant, k)
                row[f'recall@{k}'] = recall_at_k(ids, query.relevant, k)
            row['hr@20'] = float(bool(set(ids) & query.relevant)) if query.relevant else None
            row['ild@20'] = ild_at_k(ids, vectors, 20)
            results[name].append(row)
    summary = {}
    for name, rows in results.items():
        summary[name] = {**summarize(rows), 'groups': {
            g: summarize([r for r in rows if r['group'] == g])
            for g in ('zero', 'low', 'medium', 'high')},
            'ild@20': float(np.mean([r['ild@20'] for r in rows if r['ild@20'] is not None]))
                if any(r['ild@20'] is not None for r in rows) else None,
            'hr@20': float(np.mean([r['hr@20'] for r in rows if r['hr@20'] is not None]))
                if any(r['hr@20'] is not None for r in rows) else None,
            'coverage@20': len(set().union(*(set(r['ids']) for r in rows)))/len(set(a.movie_raw_id))
                if len(a) else None,
            'positive_loss': {stage: sum(r['positive_loss'].get(stage, {}).get('before_hits', 0) - r['positive_loss'].get(stage, {}).get('after_hits', 0) for r in rows) for stage in ('coarse', 'fine', 'mmr')},
            'source_diagnostics': {route: {key: sum(r['source_diagnostics'].get(route, {}).get(key, 0) for r in rows) for key in ('hits', 'unique_hits')} for route in pipeline.retrieval.routes},
            'natural_cold': summarize([r for r in rows if r['cold_user']]),
            'timing_scope': 'diagnostic downstream only; excludes shared recall; not E10 benchmark'}
    def metrics(rows):
        return [{'user_id': r['user_id'], 'value': r['ndcg@20'] if r['relevant_count'] else None}
                for r in rows]
    paired = {name: paired_bootstrap(metrics(results['full']), metrics(rows), seed, repeats)
              for name, rows in results.items()}
    return summary, results, paired


def main():
    parser = argparse.ArgumentParser(description='Day09 C comparison / explicit frozen D evaluation')
    parser.add_argument('action', choices=['compare', 'freeze', 'test', 'show'])
    parser.add_argument('--config', type=Path, default=Path('../configs/base.yaml'))
    parser.add_argument('--matrix', type=Path, default=Path('../configs/experiments/day09.yaml'))
    for key in ('prepare-run', 'model-run', 'itemcf-model-run', 'mf-model-run',
                'ranking-model-run', 'run-id', 'freeze-run'):
        parser.add_argument('--'+key)
    parser.add_argument('--selected-lambda', type=float)
    parser.add_argument('--selected-strategy', default='full')
    parser.add_argument('--reason')
    args = parser.parse_args()
    config = load_config(args.config)
    root = config.artifacts.root
    if args.action == 'show':
        print(json.dumps(read_result(root, args.run_id), ensure_ascii=False, indent=2))
        return 0
    if args.action == 'freeze':
        result = read_result(root, args.run_id)
        source = result['manifest']
        if source['label_window'] != 'C' or not args.reason:
            raise ValueError('Freeze requires C evidence and --reason')
        if args.selected_lambda not in source['matrix']['lambdas']:
            raise ValueError('Select a tested C lambda')
        if args.selected_strategy not in result['summary']:
            raise ValueError('Select a tested C strategy')
        rid = 'day09-freeze-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        target = run_directory(root, rid)
        target.mkdir(parents=True, exist_ok=False)
        write_json(target/'freeze.json', {'source_run': args.run_id,
            'source_manifest_sha256': sha256(run_directory(root, args.run_id)/'manifest.json'),
            'selected_lambda': args.selected_lambda, 'selected_strategy': args.selected_strategy, 'reason': args.reason, 'source': source})
        print(rid)
        return 0
    matrix = yaml.safe_load(args.matrix.read_text(encoding='utf-8'))
    if (set(matrix) != {'strategies', 'lambdas', 'bootstrap_repeats'}
            or not set(matrix['strategies']) <= STRATEGIES or 'full' not in matrix['strategies']
            or not matrix['lambdas'] or len(set(matrix['lambdas'])) != len(matrix['lambdas'])
            or any(type(v) not in (int, float) or not np.isfinite(v) or not 0 <= v <= 1
                   for v in matrix['lambdas'])
            or type(matrix['bootstrap_repeats']) is not int or matrix['bootstrap_repeats'] <= 0):
        raise ValueError('Invalid experiment matrix')
    prepared = PreparedRun(config, args.prepare_run)
    runs = {'popularity': args.model_run, 'itemcf': args.itemcf_model_run, 'mf': args.mf_model_run}
    routes, lineage = load_routes(config, prepared, runs)
    identity = ranking_identity(config, prepared, runs, lineage)
    ranking_path = run_directory(root, args.ranking_model_run)
    coarse, fine, _ = load_ranking(ranking_path, {**identity, 'run_id': args.ranking_model_run,
                                               'prepare_run': args.prepare_run})
    binding = {**identity, 'prepare_run': args.prepare_run,
        'ranking_model_run': args.ranking_model_run, 'config': config.model_dump(mode='json'),
        'ranking_manifest_sha256': sha256(ranking_path/'manifest.json'), 'matrix': matrix}
    window = 'D' if args.action == 'test' else 'C'
    selected = matrix['lambdas'][0]
    if window == 'D':
        lock = read_json(run_directory(root, args.freeze_run)/'freeze.json')
        source = read_result(root, lock['source_run'])['manifest']
        if sha256(run_directory(root, lock['source_run'])/'manifest.json') != lock['source_manifest_sha256']:
            raise ValueError('Frozen C evidence changed')
        if any(source.get(k) != v for k, v in binding.items()):
            raise ValueError('Frozen protocol/model/config differs')
        selected = lock['selected_lambda']
        if selected not in matrix['lambdas']:
            raise ValueError('Frozen lambda invalid')
    rid = 'day09-evaluation-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = run_directory(root, rid)
    output.mkdir(parents=True, exist_ok=False)
    record = {**binding, 'run_id': rid, 'kind': 'day09_evaluation', 'status': 'running',
        'label_window': window, 'freeze_run': args.freeze_run, 'selected_lambda': selected,
        'protocol': 'full I_A minus all previously rated; no website events'}
    write_json(output/'manifest.json', record)
    print(rid, flush=True)
    start = time.perf_counter()
    try:
        # C运行不读取D事件。D查询由学习函数生成，然后保持A和查询语义传入评估器。
        a = prepared.window('A')
        split = TimeSplit({'A': a, 'B': prepared.window('B'), 'C': prepared.window('C'),
            'D': prepared.window('D') if window == 'D' else a.iloc[:0]},
            tuple(prepared.split_info['boundaries']), prepared.manifest['split_id'])
        pipeline = make_pipeline(config, prepared, routes, runs, coarse, fine)
        vectors = genre_vectors(pd.read_csv(prepared.path/'movies.csv'))
        lambdas = matrix['lambdas']  # Strategy definitions stay identical across C and D.
        summary, rows, paired = evaluate(pipeline, split, vectors, config.positive_threshold,
            matrix['strategies'], lambdas, config.seed, matrix['bootstrap_repeats'], window)
        for name in summary:
            paired[name]['versus_popularity'] = {
                metric: paired_bootstrap(
                    [{'user_id': r['user_id'], 'value': r[metric] if r['relevant_count'] else None} for r in rows['popularity']],
                    [{'user_id': r['user_id'], 'value': r[metric] if r['relevant_count'] else None} for r in rows[name]],
                    config.seed, matrix['bootstrap_repeats']) for metric in ('recall@20', 'ndcg@20')}
        if window == 'D':
            record['selected_strategy'] = lock.get('selected_strategy', 'full')
        for name, value in [('summary', summary), ('per-user', rows), ('paired', paired)]:
            write_json(output/f'{name}.json', value)
        frame = pd.DataFrame([{'strategy': s, **{k: v for k, v in m.items()
            if not isinstance(v, dict)}} for s, m in summary.items()])
        frame.to_csv(output/'report.csv', index=False)
        (output/'report.md').write_text('# 离线策略对照\n\n'+frame.to_csv(index=False)+
            '\n配对差值相对full；不能推导CTR或业务收益。诊断计时不能作为E10。\n', encoding='utf-8')
        record.update(status='success', wall_seconds=time.perf_counter()-start,
            files={p.name: sha256(p) for p in output.iterdir() if p.name != 'manifest.json'})
    except Exception as exc:
        record.update(status='failed', error_code='learning_incomplete' if isinstance(exc,
                      NotImplementedError) else 'execution_failed')
        raise
    finally:
        write_json(output/'manifest.json', record)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except NotImplementedError as exc:
        print(f'未完成：{exc}')
        raise SystemExit(2) from None
