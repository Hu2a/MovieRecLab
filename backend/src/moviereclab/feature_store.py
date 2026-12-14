"""Day05 固定列序的排序数据包，Day06 只加载成功且校验一致的包。"""

import numpy as np
import pandas as pd

from .artifacts import read_json, sha256, write_json
from .recsys.data.ranking_samples import SAMPLE_COLUMNS
from .recsys.features.schema import FEATURE_COLUMNS, SCHEMA, SCHEMA_HASH, validate_features

FILES = ("samples.csv", "features.npy", "schema.json", "item-stats.json", "recall-report.json")


def validate_samples(samples):
    if list(samples.columns) != SAMPLE_COLUMNS:
        raise ValueError("Ranking sample columns mismatch")
    if samples.empty or samples.isna().any().any():
        raise ValueError("Ranking samples empty or missing")
    if samples.duplicated(["user_raw_id", "movie_raw_id"]).any():
        raise ValueError("Duplicate ranking samples")
    for col in ("user_raw_id", "movie_raw_id"):
        if not pd.api.types.is_integer_dtype(samples[col]) or (samples[col] <= 0).any():
            raise ValueError("Ranking IDs must be positive integers")
    if not samples.label.isin([0, 1]).all():
        raise ValueError("Invalid ranking labels")
    if not pd.api.types.is_bool_dtype(samples.sampled_negative):
        raise ValueError("Invalid sampled_negative flag")
    sampled = samples.sampled_negative.astype(bool)
    if (samples.loc[sampled, 'label'] != 0).any():
        raise ValueError("Sampled negative cannot be positive")
    expected = np.where(sampled, .25, 1.)
    if not np.array_equal(samples.sample_weight.to_numpy(), expected):
        raise ValueError("Sample weights mismatch")
    ordered = samples.sort_values(['user_raw_id', 'movie_raw_id']).reset_index(drop=True)
    if not samples.reset_index(drop=True).equals(ordered):
        raise ValueError("Ranking sample order mismatch")


def save_features(path, samples, features, item_stats, report, record):
    validate_samples(samples)
    validate_features(features)
    if len(samples) != len(features):
        raise ValueError("Sample/feature row count mismatch")
    samples.to_csv(path / 'samples.csv', index=False, lineterminator='\n')
    np.save(path / 'features.npy', features.to_numpy(), allow_pickle=False)
    write_json(path / 'schema.json', SCHEMA)
    write_json(path / 'item-stats.json', item_stats)
    write_json(path / 'recall-report.json', report)
    hashes = {name: sha256(path / name) for name in FILES}
    # 内容hash排除时间戳/run_id；同输入同列序可逐文件复验。
    write_json(path / 'manifest.json', {**record, 'status': 'success', 'kind': 'ranking_features',
        'schema_hash': SCHEMA_HASH, 'files': hashes, 'row_count': len(samples),
        'feature_count': len(FEATURE_COLUMNS),
        'sample_counts': {'positive': int(samples.label.sum()),
            'sampled_negative': int(samples.sampled_negative.sum()),
            'explicit_negative': int(((samples.label == 0) & ~samples.sampled_negative).sum())}})


def load_features(path, expected):
    record = read_json(path / 'manifest.json')
    if (record.get('status'), record.get('kind'), record.get('schema_hash')) != (
            'success', 'ranking_features', SCHEMA_HASH):
        raise ValueError("Not a compatible successful ranking_features run")
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Ranking feature version mismatch: {key}")
    for name in FILES:
        if sha256(path / name) != record.get('files', {}).get(name):
            raise ValueError(f"Ranking feature checksum mismatch: {name}")
    if read_json(path / 'schema.json') != SCHEMA:
        raise ValueError("Ranking schema mismatch")
    samples = pd.read_csv(path / 'samples.csv')
    validate_samples(samples)
    matrix = np.load(path / 'features.npy', allow_pickle=False)
    if matrix.shape != (len(samples), len(FEATURE_COLUMNS)):
        raise ValueError("Ranking feature matrix shape mismatch")
    features = pd.DataFrame(matrix, columns=FEATURE_COLUMNS)
    validate_features(features)
    if (record.get('row_count') != len(samples)
            or record.get('feature_count') != len(FEATURE_COLUMNS)):
        raise ValueError("Ranking feature manifest dimensions mismatch")
    return samples, features, record
