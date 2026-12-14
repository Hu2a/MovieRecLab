"""Day09学习区：窗口边界、配对统计、分组、来源互补和阶段损失。"""

import numpy as np  # noqa: F401 -- learner answer dependency
import pandas as pd  # noqa: F401 -- learner answer dependency

from ..contracts import TimeSplit  # noqa: F401
from .protocol import build_queries  # noqa: F401


def build_window_queries(split, threshold, window):
    """C用A+B、tB；D用A+B+C、tC。I_A始终仅A；保留无相关集用户，真值不依赖召回。仅C/D合法。"""
    # TODO：先手算边界，再按私人教程逐步实现；不修改测试期望。
    if window not in {'C', 'D'}:
        raise ValueError('Only C or D evaluation is allowed')
    if window == 'C':
        return build_queries(split, threshold)
    a = split.windows['A']
    history = pd.concat([split.windows['B'], split.windows['C']], ignore_index=True)
    # A保持不变，所以I_A和A冷用户定义不变；只把B+C作为已知历史。
    proxy = TimeSplit({'A': a, 'B': history, 'C': split.windows['D'], 'D': a.iloc[:0]},
                      (split.boundaries[0], split.boundaries[2], split.boundaries[2]), split.split_id)
    return build_queries(proxy, threshold)


def paired_bootstrap(baseline, treatment, seed=42, repeats=1000):
    """每行user_id/value，None为NA。用户集合及NA位置严格一致，重复ID/非有限数拒绝。返回users/delta/relative/ci95；空集合全部NA；基线零relative为None。"""
    # TODO：先手算边界，再按私人教程逐步实现；不修改测试期望。
    # 严格按用户ID配对，不能按列表行号或只取交集。
    if type(repeats) is not int or repeats <= 0:
        raise ValueError('repeats must be positive')
    def index(rows):
        result = {}
        for row in rows:
            uid, value = row['user_id'], row['value']
            if uid in result or (value is not None and not np.isfinite(value)):
                raise ValueError('Duplicate user or nonfinite metric')
            result[uid] = value
        return result
    left, right = index(baseline), index(treatment)
    if left.keys() != right.keys():
        raise ValueError('User pools differ')
    if any((left[u] is None) != (right[u] is None) for u in left):
        raise ValueError('Eligibility differs')
    users = sorted(u for u in left if left[u] is not None)
    if not users:
        return {'users': 0, 'delta': None, 'relative': None, 'ci95': None}
    delta = np.array([right[u]-left[u] for u in users], dtype=float)
    rng = np.random.default_rng(seed)
    # 一次重采样同一批用户差值，保留配对关系；逐次分配避免repeats*N的大矩阵。
    means = [float(rng.choice(delta, len(delta), replace=True).mean()) for _ in range(repeats)]
    mean = float(delta.mean())
    base = float(np.mean([left[u] for u in users]))
    return {'users': len(users), 'delta': mean,
            'relative': mean/base if base != 0 else None,
            'ci95': [float(x) for x in np.percentile(means, [2.5, 97.5])]}


def activity_group(a, user_id, threshold=4.):
    """按A中评分>=threshold的去重电影数：0/1-10/11-50/>50对应zero/low/medium/high。"""
    # TODO：先手算边界，再按私人教程逐步实现；不修改测试期望。
    count = a.loc[(a.user_raw_id == user_id) & (a.rating >= threshold), 'movie_raw_id'].nunique()
    if count == 0:
        return 'zero'
    if count <= 10:
        return 'low'
    if count <= 50:
        return 'medium'
    return 'high'


def source_diagnostics(routes, relevant):
    """routes为来源名到raw_id序列；返回每路hits、unique_hits、overlap字典。重复ID去重；空输入返回空字典。"""
    # TODO：先手算边界，再按私人教程逐步实现；不修改测试期望。
    # 来源输入是raw_id集合；unique指该路命中且其他路均未命中的真值。
    sets = {name: set(ids) for name, ids in routes.items()}
    result = {}
    for name, ids in sets.items():
        others = set().union(*(v for key, v in sets.items() if key != name))
        result[name] = {'hits': len(ids & relevant),
                        'unique_hits': len((ids-others) & relevant),
                        'overlap': {key: len(ids & value) for key, value in sets.items()}}
    return result

def stage_positive_loss(before, after, relevant):
    """raw_id序列；after必须是before子集；返回before_hits/after_hits/lost_ids，丢失ID升序。"""
    # TODO：先手算边界，再按私人教程逐步实现；不修改测试期望。
    # 阶段只能删选或换序；若增加候选，必须先调查协议而不是报负损失。
    previous, current = set(before), set(after)
    if not current <= previous:
        raise ValueError('Downstream stage introduced new candidates')
    return {'before_hits': len(previous & relevant), 'after_hits': len(current & relevant),
            'lost_ids': sorted((previous-current) & relevant)}
