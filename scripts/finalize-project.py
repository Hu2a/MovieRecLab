"""Rebuild compatible models, select on C, freeze, evaluate D and publish locally.

Run with backend/.venv/Scripts/python.exe scripts/finalize-project.py.
Progress is resumable in configs/release.local.json; no old artifact is modified.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'/'src'))

from moviereclab.artifacts import read_json, runtime_versions, write_json  # noqa: E402
from moviereclab.config import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['small', '1m', 'both'], default='both')
    parser.add_argument('--prepare-run', help='Successful data preparation run for a single dataset')
    args = parser.parse_args()
    if args.prepare_run and args.dataset == 'both':
        parser.error('--prepare-run requires --dataset 1m or --dataset small')
    state_path = ROOT/'configs'/'release.local.json'
    state = read_json(state_path) if state_path.exists() else {}
    for dataset in (['small', '1m'] if args.dataset == 'both' else [args.dataset]):
        config_path = ROOT/'configs'/('small.local.yaml' if dataset == 'small' else 'base.yaml')
        config = load_config(config_path)
        version = runtime_versions()
        item = state.get(dataset, {})
        prepare_run = args.prepare_run or item.get('prepare_run')
        if not prepare_run:
            baseline_path = ROOT/'Plan&Document'/'历史归档'/'学习记录'/'Day08'/'2026-10-29-Day08运行编号.json'
            if not baseline_path.is_file():
                parser.error(f'No saved prepare run for {dataset}; run prepare and pass --prepare-run')
            prepare_run = read_json(baseline_path)[dataset]['prepare_run']
        if item.get('prepare_run') != prepare_run or any(item.get(k) != v for k, v in version.items()):
            item = {**version, 'prepare_run': prepare_run}
        state[dataset] = item
        log_dir = config.artifacts.root/'release'
        log_dir.mkdir(parents=True, exist_ok=True)

        def run(key, module, arguments, item=item, config_path=config_path, dataset=dataset, log_dir=log_dir):
            if key in item:
                return item[key]
            command = [sys.executable, '-u', '-c',
                       f'import torch,runpy; torch.set_num_threads(1); runpy.run_module("{module}",run_name="__main__")',
                       *arguments, '--config', str(config_path)]
            env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONIOENCODING': 'utf-8'}
            print(f'{dataset}: {key}', flush=True)
            lines = []
            with (log_dir/f'{dataset}-{key}.log').open('w', encoding='utf-8') as log:
                process = subprocess.Popen(command, cwd=ROOT/'backend', env=env, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, encoding='utf-8')
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    lines.append(line)
                    print(line, end='', flush=True)
                if process.wait():
                    raise RuntimeError(f'{key} failed; see {log.name}')
            matches = re.findall(r'(?:day09-evaluation-|day09-freeze-|ranking-model-|ranking-features-|popularity-|itemcf-|mf-)\d{8}T\d{12}Z', ''.join(lines))
            if not matches:
                raise RuntimeError(f'No explicit run ID returned for {key}')
            item[key] = matches[-1]
            write_json(state_path, state)
            return item[key]

        prepare = ['--prepare-run', item['prepare_run']]
        for strategy in ('popularity', 'itemcf', 'mf'):
            run(strategy, 'moviereclab.cli', ['train', '--strategy', strategy, *prepare])
        models = ['--model-run', item['popularity'], '--itemcf-model-run', item['itemcf'],
                  '--mf-model-run', item['mf']]
        run('feature_run', 'moviereclab.cli', ['build-ranking', *prepare, *models])
        run('ranking_model_run', 'moviereclab.cli', ['train-ranking', *prepare, *models,
            '--feature-run', item['feature_run'], '--ranking-config', str(ROOT/'configs/experiments/ranking.yaml')])
        experiment = [*prepare, *models, '--ranking-model-run', item['ranking_model_run'],
                      '--matrix', str(ROOT/'configs/experiments/day09.yaml')]
        run('c_run', 'moviereclab.day09', ['compare', *experiment])
        c_result = read_json(config.artifacts.root/'runs'/item['c_run']/'summary.json')
        # Predeclared rule: largest macro NDCG@20, then Recall@20, then name.
        selected = min((n for n in c_result if not n.startswith('without_')), key=lambda n: (-(c_result[n]['ndcg@20'] or 0),
                                                   -(c_result[n]['recall@20'] or 0), n))
        selected_lambda = float(selected.split('_')[1]) if selected.startswith('lambda_') else 1.
        run('freeze_run', 'moviereclab.day09', ['freeze', '--run-id', item['c_run'],
            '--selected-strategy', selected, '--selected-lambda', str(selected_lambda),
            '--reason', 'Predeclared: max C macro NDCG@20, then Recall@20, then name; D not used'])
        run('d_run', 'moviereclab.day09', ['test', *experiment, '--freeze-run', item['freeze_run']])
        item.update(selected_strategy=selected, selected_lambda=selected_lambda, status='success')
        write_json(state_path, state)
        import time

        from moviereclab.api.app import create_app
        from moviereclab.services.online import active_policy, model_binding, validate_policy
        app = create_app(config, item['prepare_run'], item['popularity'], item['itemcf'], item['mf'], item['ranking_model_run'])
        cfg = {'strategy': 'mmr' if selected.startswith('lambda_') or selected == 'full' else
               'ranking' if selected in {'no_mmr', 'lr_only', 'fine_only'} else
               'mmr' if selected in {'no_coarse', 'no_fine'} else selected,
               'coarse_enabled': selected not in {'no_coarse', 'fine_only'},
               'fine_enabled': selected not in {'no_fine', 'lr_only'},
               'mmr_lambda': selected_lambda, 'fallback': 'popularity',
               'reason': f'Frozen C selection {item["freeze_run"]}; final D {item["d_run"]}'}
        # Route-removal ablations are diagnostics, not deployable policies.
        if selected.startswith('without_'):
            raise RuntimeError('Selected route-removal policy requires explicit serving support')
        validate_policy(app.state.recommendation, cfg)
        if active_policy(app.state.store)['config'].get('reason') != cfg['reason']:
            with app.state.store.connect() as db:
                cursor = db.execute('INSERT INTO serving_policies(config,models,created_at,actor,reason) VALUES(?,?,?,?,?)',
                    (json.dumps(cfg), json.dumps(model_binding(app.state.recommendation)), int(time.time()), None, cfg['reason']))
                db.execute('INSERT INTO serving_active VALUES(1,?) ON CONFLICT(id) DO UPDATE SET version=excluded.version', (cursor.lastrowid,))
        report = ['# MovieRecLab 最终离线实验', '', f'数据：{dataset}',
                  f'C：{item["c_run"]}', f'冻结：{item["freeze_run"]}', f'D：{item["d_run"]}',
                  f'选型：{selected}；只根据 C 选型，不根据 D 调参。', '',
                  '| 窗口 | 策略 | Recall@20 | NDCG@20 | ILD@20 | 覆盖率 |',
                  '|---|---|---:|---:|---:|---:|']
        for window, rid in [('C', item['c_run']), ('D', item['d_run'])]:
            summary = read_json(config.artifacts.root/'runs'/rid/'summary.json')
            for name, metrics in summary.items():
                report.append('| '+' | '.join([window, name, *[str(metrics.get(k)) for k in
                    ('recall@20', 'ndcg@20', 'ild@20', 'coverage@20')]])+' |')
        for window, rid in [('C', item['c_run']), ('D', item['d_run'])]:
            directory = config.artifacts.root/'runs'/rid
            summary = read_json(directory/'summary.json')
            paired = read_json(directory/'paired.json')
            metrics = summary[selected]
            report.extend(['', f'## {window} 选定策略诊断：{selected}', '',
                           '### 相对热门的用户配对差值与 95% Bootstrap 区间', '',
                           '```json', json.dumps(paired[selected]['versus_popularity'], ensure_ascii=False, indent=2), '```',
                           '', '### 按 A 期活跃度分组', '',
                           '| 用户组 | 合格用户数 | Recall@20 | NDCG@20 |', '|---|---:|---:|---:|'])
            for group, values in metrics['groups'].items():
                report.append(f'| {group} | {values["eligible_users"]} | {values["recall@20"]} | {values["ndcg@20"]} |')
            report.extend(['', '### 召回互补与阶段正例损失', '', '```json',
                           json.dumps({key: metrics.get(key) for key in ('source_diagnostics', 'positive_loss')}, ensure_ascii=False, indent=2), '```'])
        report.extend(['', '配对置信区间、分组、召回互补及阶段损失见对应运行目录的 JSON。',
                       '网站数据不进入本实验；这些结果不能证明在线 CTR 或业务收益。'])
        (log_dir/f'{dataset}-report.md').write_text('\n'.join(report), encoding='utf-8')
        print(f'{dataset} COMPLETE: {log_dir / (dataset+"-report.md")}', flush=True)


if __name__ == '__main__':
    main()
