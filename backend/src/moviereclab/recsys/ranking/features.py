"""排序特征契约。训练和在线调用同一个选择入口。"""

import numpy as np
import pandas as pd
import torch

from ..features.schema import FEATURE_COLUMNS, validate_features
from ..recall.itemcf import select_seeds

COARSE_COLUMNS = ('item_rating_count', 'item_positive_rate', 'genre_cosine',
    'genre_missing', 'itemcf_score', 'itemcf_missing', 'mf_score', 'mf_missing',
    'rrf_score', 'source_count', 'popularity_missing', 'fallback')
FINE_COLUMNS = FEATURE_COLUMNS + ('history_embedding_score', 'genre_mf_cross',
                                  'activity_genre_cross')


def history_scores(context, candidates, mf):
    """冻结物品向量的最近正历史均值·候选向量；不使用已知用户向量或bias。"""
    seeds = select_seeds(context.history, context.as_of, mf.positive_threshold)
    indices = [mf.items[s.movie_id] for s in seeds if s.movie_id in mf.items]
    result = np.zeros(len(candidates), dtype=np.float32)
    if not indices or not candidates:
        return result
    with torch.no_grad():
        # MF的字段名与Day04一致；不构造用户×物品×特征张量。
        weights = mf.model.item_vectors.weight
        if context.history.attrs.get('online_seed_weights'):
            seed_weights = torch.tensor([s.weight for s in seeds if s.movie_id in mf.items],
                                        dtype=weights.dtype, device=weights.device)
            mean = (weights[indices] * seed_weights[:, None]).sum(dim=0) / seed_weights.sum()
        else:
            mean = weights[indices].mean(dim=0)
        for index, candidate in enumerate(candidates):
            if candidate.movie_id in mf.items:
                result[index] = float((mean * weights[mf.items[candidate.movie_id]]).sum())
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite history embedding score')
    return result


def select_features(frame: pd.DataFrame, stage: str, embedding_scores=None) -> pd.DataFrame:
    """练习1：返回固定排序列，float32，保持行序/index，不修改frame。

    frame必须先经validate_features；stage仅coarse/fine。
    coarse按COARSE_COLUMNS选列；不新增昂贵特征。
    fine按FINE_COLUMNS：原40列 + history_embedding_score（传入有限一维数组，
    长度等于frame）+ genre_cosine*mf_score + log1p(user_positive_count)*genre_cosine。
    空表也保留固定列。非法stage/embedding形状、负活跃度应抛ValueError。
    labels、weights、ID均不进入特征；不在C/D拟合统计。
    """
    validate_features(frame)
    # TODO：验证stage，显式选列，构造fine交叉，保持float32和固定列序。
    # TODO：用副本处理，空表也要验证参数；fine不能把缺失embedding参数偷偷填成0。
    import numpy as np
    
    # 1. 先执行Day05契约：固定40列、float32、全部有限。 即使只取12列，也不能用选择子集掩盖原始输入损坏。
    validate_features(frame)
    if stage not in ('coarse', 'fine'):
        raise ValueError('stage must be coarse or fine')
    if (frame['user_positive_count'] < 0).any():
        raise ValueError('user_positive_count cannot be negative')

    # 2. 列常量是tuple，转list后明确按指定列序选择。 copy保护原始base；保留index，使上游行位置仍可追踪。
    if stage == 'coarse':
        result = frame.loc[:, list(COARSE_COLUMNS)].copy()
    else:
        # 3. None是漏传参数；不能和“已明确计算为0”混为一谈。
        if embedding_scores is None:
            raise ValueError('fine stage requires embedding_scores')
        try:
            history = np.asarray(embedding_scores, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError('embedding_scores must be numeric') from exc
        if history.shape != (len(frame),) or not np.isfinite(history).all():
            raise ValueError('embedding_scores must be finite and match rows')
        
        result = frame.copy()
        result['history_embedding_score'] = history
        result['genre_mf_cross'] = frame['genre_cosine'].to_numpy(dtype = np.float64) * frame['mf_score'].to_numpy(dtype = np.float64)
        result['activity_genre_cross'] = np.log1p(frame['user_positive_count'].to_numpy(dtype = np.float64)) * frame['genre_cosine'].to_numpy(dtype = np.float64)
        result = result.loc[:, list(FINE_COLUMNS)]
        
    # 4. 中间以float64计算，再统一回到项目要求的float32。极端输入转换溢出也不能进入模型；转换后统一校验。
    with np.errstate(over='ignore', invalid='ignore'):
        result = result.astype(np.float32)
    validate_rank_features(result, stage)
    return result
    

def validate_rank_features(frame, stage):
    columns = COARSE_COLUMNS if stage == 'coarse' else FINE_COLUMNS if stage == 'fine' else ()
    if not columns or list(frame.columns) != list(columns):
        raise ValueError('Ranking feature column order mismatch')
    if any(d != np.dtype('float32') for d in frame.dtypes):
        raise ValueError('Ranking features must be float32')
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('Ranking features must be finite')


def validate_supervision(frame, labels, weights):
    y, w = np.asarray(labels), np.asarray(weights)
    if y.shape != (len(frame),) or w.shape != y.shape or len(y) == 0:
        raise ValueError('Supervision shape mismatch or empty training set')
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Binary training requires both classes')
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('Sample weights must be positive and finite')
    return y, w
