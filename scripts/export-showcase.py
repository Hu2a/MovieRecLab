"""Export verified, aggregate-only historical evidence for the local showcase."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend/src'))

from moviereclab.artifacts import read_json, runtime_versions  # noqa: E402
from moviereclab.config import load_config  # noqa: E402
from moviereclab.day09 import read_result  # noqa: E402


def main():
    selections = read_json(ROOT/'configs/release.local.json')
    output = {}
    for dataset, filename in [('1m', 'base.yaml'), ('small', 'small.local.yaml')]:
        config = load_config(ROOT/'configs'/filename)
        selection = selections[dataset]
        windows = {}
        for window, key in [('C', 'c_run'), ('D', 'd_run')]:
            result = read_result(config.artifacts.root, selection[key])
            manifest = result['manifest']
            windows[window] = {'run_id': manifest['run_id'], 'window': manifest['label_window'],
                               'code_hash': manifest['code_hash'], 'summary': result['summary'],
                               'paired': result['paired']}
        freeze = read_json(config.artifacts.root/'runs'/selection['freeze_run']/'freeze.json')
        assert freeze['source_run'] == selection['c_run']
        assert windows['D']['window'] == 'D' and windows['C']['window'] == 'C'
        output[dataset] = {'windows': windows, 'selected': selection['selected_strategy'],
                           'freeze_run': selection['freeze_run'],
                           'current_source_matches': runtime_versions()['code_hash'] == selection['code_hash']}
    target = ROOT/'frontend/public/evidence.json'
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Verified aggregate evidence exported; no account or per-user data included.')


if __name__ == '__main__':
    main()
