"""Day06 同一候选排序，关闭阶段不重训；MMR留到Day07。"""

import time
from dataclasses import dataclass

import numpy as np

from ..contracts import RecallHit
from ..features.schema import FEATURE_VERSION
from .features import history_scores, select_features


@dataclass(frozen=True)
class RankedCandidate:
    candidate: object
    score: float
    rank: int


def rank_candidates(candidates, scores, limit):
    """练习5：一一对齐，分数降序/movie_id升序，截断到limit；不重复补齐。

    limit必须正Python int；scores有限一维、长度匹配、范围[0,1]。
    candidate.movie_id必须唯一正Python int；空输入仍校验参数。
    返回list[RankedCandidate]，rank从1开始，保留原Candidate全部来源/evidence。
    不修改candidates或scores；重复ID、NaN、越界概率、bool limit都抛ValueError。
    """
    # TODO：校验 -> 候选和分数绑定 -> 确定性排序 -> 截断 -> 编号。
    import numpy as np
    
    # 1. bool是int子类，所以用type(...) is int排除True/False。校验放在空列表返回之前，空输入也不能掩盖非法预算。
    if type(limit) is not int or limit <= 0:
        raise ValueError('Limit must be a positive integer')
    
    try:
        values = np.asarray(scores, dtype = np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError('Scores must be numeric') from exc
    if (values.shape != (len(candidates),)
            or not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 1).any()):
        raise ValueError('Scores must be finite probabilities with shape (N,)')

    # 2. 原始ID是身份，必须唯一；不在本函数悄悄去重或转换ID。
    used_ids = set()
    for candidate in candidates:
        movie_id = candidate.movie_id
        if type(movie_id) is not int or movie_id <= 0:
            raise ValueError('Movie IDs must be positive integers')
        if movie_id in used_ids:
            raise ValueError('Duplicate movie IDs are not allowed')
        used_ids.add(movie_id)
        
    # 3. 先把每部电影与它自己的分数绑定，再排序。sorted创建新列表，不对调用者的candidates执行原地sort。
    paired = list(zip(candidates, values, strict = True))
    ordered = sorted(paired, key = lambda pair:(-float(pair[1]), pair[0].movie_id))
    
    # 4. 阶段rank从1开始；candidate沿用原对象，不丢失来源或解释。
    return [
        RankedCandidate(candidate=candidate, score=float(score), rank=rank)
        for rank, (candidate, score) in enumerate(ordered[:limit], start=1)
    ]
    


def check_scores(values, count):
    scores = np.asarray(values, dtype=np.float64)
    if (scores.shape != (count,) or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any()):
        raise ValueError('Invalid ranking preference scores')
    return scores


class RankingPipeline:
    def __init__(self, recall, builder, coarse, fine, versions, coarse_limit=200, fine_limit=80):
        if any(type(v) is not int or v <= 0 for v in (coarse_limit, fine_limit)):
            raise ValueError('Ranking limits must be positive integers')
        self.retrieval, self.builder = recall, builder
        self.coarse, self.fine, self.versions = coarse, fine, versions
        self.coarse_limit, self.fine_limit = coarse_limit, fine_limit

    def run(self, context, allowed_ids=None, coarse_enabled=True, fine_enabled=True,
            candidates=None, recall_stages=None, report=None):
        if not coarse_enabled and not fine_enabled:
            raise ValueError('Use fusion for both ranking stages disabled')
        if coarse_enabled and self.coarse is None or fine_enabled and self.fine is None:
            raise ValueError('Required ranking model not selected')
        if candidates is None:
            candidates, recall_stages, report, _ = self.retrieval.run(context, allowed_ids)
        stages = list(recall_stages or [])
        start = time.perf_counter()
        base = self.builder.transform(context, candidates, FEATURE_VERSION, self.versions)
        stages.append({'stage': 'features', 'source': FEATURE_VERSION,
            'requested': len(candidates), 'returned': len(base),
            'elapsed_ms': (time.perf_counter()-start)*1000})
        current = list(candidates)
        details, score_type = {}, ''
        for stage, enabled, model, limit in (
                ('coarse', coarse_enabled, self.coarse, self.coarse_limit),
                ('fine', fine_enabled, self.fine, self.fine_limit)):
            if not enabled:
                continue
            start = time.perf_counter()
            indices = {c.movie_id: i for i, c in enumerate(candidates)}
            subset = base.iloc[[indices[c.movie_id] for c in current]].copy()
            embeddings = (history_scores(context, current, self.builder.routes['mf'])
                          if stage == 'fine' else None)
            features = select_features(subset, stage, embeddings)
            scores = check_scores(model.score(features), len(current))
            ranked = rank_candidates(current, scores, limit)
            for candidate, score in zip(current, scores, strict=True):
                details.setdefault(candidate.movie_id, {})[stage] = float(score)
            stages.append({'stage': stage, 'source': 'lr' if stage == 'coarse' else 'lightgbm',
                'requested': limit, 'input_count': len(current), 'returned': len(ranked),
                'elapsed_ms': (time.perf_counter()-start)*1000,
                'candidates': [{'movie_raw_id': r.candidate.movie_id, 'score': r.score,
                                'rank': r.rank, 'sources': list(r.candidate.sources)} for r in ranked]})
            current = [r.candidate for r in ranked]
            score_type = f'{stage}_sampled_preference'
        return current, stages, report, details, score_type

    def recall(self, context, limit, as_of):
        if context.as_of != as_of:
            raise ValueError('as_of mismatch')
        current, _, _, details, _ = self.run(context)
        return [RecallHit(c.movie_id, 'ranking', details[c.movie_id]['fine'], rank)
                for rank, c in enumerate(current[:limit], 1)]
