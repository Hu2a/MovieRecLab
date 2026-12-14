"""Day06 排序包：LR数值NPZ + LightGBM原生文本，严格版本和内容校验。"""

import numpy as np
from lightgbm import Booster
from lightgbm.basic import LightGBMError

from .artifacts import read_json, sha256, write_json
from .recsys.features.schema import SCHEMA_HASH
from .recsys.ranking.coarse_lr import CoarseLR
from .recsys.ranking.features import COARSE_COLUMNS, FINE_COLUMNS
from .recsys.ranking.fine_lgbm import FineLGBM

RANK_SCHEMA = {'version': 'day06-v1', 'base_schema_hash': SCHEMA_HASH,
    'coarse_columns': list(COARSE_COLUMNS), 'fine_columns': list(FINE_COLUMNS),
    'score_type': 'sampled_preference', 'scaler_fit_window': 'B only',
    'embedding': 'frozen A item vectors; visible recent positive mean dot item; no bias'}


def save_ranking(path, coarse, fine, record):
    if coarse is None and fine is None:
        raise ValueError('Cannot save an empty ranking package')
    files = ['schema.json']
    write_json(path/'schema.json', RANK_SCHEMA)
    if coarse is not None:
        np.savez(path/'coarse.npz', mean=coarse.mean, scale=coarse.scale,
                 coef=coarse.coef, intercept=np.asarray(coarse.intercept, dtype=np.float64))
        files.append('coarse.npz')
    if fine is not None:
        fine.booster.save_model(str(path/'fine.txt'))
        files.append('fine.txt')
    write_json(path/'manifest.json', {**record, 'status': 'success', 'kind': 'ranking_model',
        'rank_schema': RANK_SCHEMA, 'coarse_available': coarse is not None,
        'fine_available': fine is not None, 'files': {f: sha256(path/f) for f in files}})


def load_ranking(path, expected):
    record = read_json(path/'manifest.json')
    if (record.get('status') != 'success' or record.get('kind') != 'ranking_model'
            or record.get('rank_schema') != RANK_SCHEMA):
        raise ValueError('Not a compatible successful ranking model')
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f'Ranking version mismatch: {key}')
    if any(type(record.get(k)) is not bool for k in ('coarse_available', 'fine_available')):
        raise ValueError('Invalid ranking availability flags')
    required = {'schema.json'}
    if record['coarse_available']:
        required.add('coarse.npz')
    if record['fine_available']:
        required.add('fine.txt')
    if len(required) == 1 or set(record.get('files', {})) != required:
        raise ValueError('Ranking package file set mismatch')
    for name in required:
        if sha256(path/name) != record['files'][name]:
            raise ValueError(f'Ranking checksum mismatch: {name}')
    if read_json(path/'schema.json') != RANK_SCHEMA:
        raise ValueError('Ranking schema mismatch')
    coarse, fine = None, None
    if record['coarse_available']:
        with np.load(path/'coarse.npz', allow_pickle=False) as arrays:
            if set(arrays.files) != {'mean', 'scale', 'coef', 'intercept'}:
                raise ValueError('Invalid LR parameter keys')
            if any(arrays[k].dtype != np.float64 for k in arrays.files):
                raise ValueError('LR parameters must be float64')
            if arrays['intercept'].shape != ():
                raise ValueError('LR intercept must be scalar')
            coarse = CoarseLR(arrays['mean'], arrays['scale'], arrays['coef'],
                              float(arrays['intercept']))
    if record['fine_available']:
        try:
            fine = FineLGBM(Booster(model_file=str(path/'fine.txt')))
        except LightGBMError as exc:
            raise ValueError('Invalid LightGBM model text') from exc
    return coarse, fine, record
