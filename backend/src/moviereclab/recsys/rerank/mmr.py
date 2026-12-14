"""Day07练习1–3。工程校验已给出，公式和贪心循环由学习者填写。"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType

import numpy as np

from ..features.schema import GENRES


def genre_vectors(movies):
    """目录类型映射；沿用Day05词表，不由C/D行为拟合类型。"""
    result = {}
    for row in movies.itertuples(index=False):
        labels = {"Children's" if g == 'Children' else g
                  for g in str(row.genres).split('|')}
        result[int(row.movie_raw_id)] = np.asarray([g in labels for g in GENRES], dtype=float)
    return GenreCatalog(result)


def validate_vectors(vectors):
    """统一multi-hot契约；空类型用全零向量，禁止NaN及长度错位。"""
    if isinstance(vectors, GenreCatalog):
        return vectors
    arrays = {}
    dimension = None
    for mid, vector in vectors.items():
        if type(mid) is not int or mid <= 0:
            raise ValueError('Movie IDs must be positive Python integers')
        try:
            values = np.asarray(vector, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError('Invalid genre vector') from exc
        if (values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all()
                or not np.isin(values, [0., 1.]).all()):
            raise ValueError('Expected finite nonempty multi-hot vectors')
        if dimension is not None and len(values) != dimension:
            raise ValueError('Genre vector dimensions differ')
        dimension = len(values)
        arrays[mid] = values
    return arrays


class GenreCatalog(Mapping):
    """工程层只验证一次并保存独立只读副本；普通dict仍逐次校验。"""

    def __init__(self, vectors):
        values = validate_vectors(dict(vectors))
        frozen = {}
        for mid, value in values.items():
            # bytes持有底层数据，调用方不能重新开启WRITEABLE或污染原始目录。
            frozen[mid] = np.frombuffer(value.astype(np.float64).tobytes(), dtype=np.float64)
        self._vectors = MappingProxyType(frozen)

    def __getitem__(self, mid):
        return self._vectors[mid]

    def __iter__(self):
        return iter(self._vectors)

    def __len__(self):
        return len(self._vectors)


def validate_ids(ids):
    if any(type(mid) is not int or mid <= 0 for mid in ids) or len(set(ids)) != len(ids):
        raise ValueError('Movie IDs must be unique positive Python integers')


def validate_request(k, lambda_):
    if type(k) is not int or k <= 0:
        raise ValueError('k must be a positive Python integer')
    if (isinstance(lambda_, bool) or not isinstance(lambda_, Real)
            or not math.isfinite(lambda_) or not 0 <= lambda_ <= 1):
        raise ValueError('lambda must be finite and in [0,1]')


def genre_cosine(left, right):
    """练习1：等长一维multi-hot余弦，任一全零返回0，不修改输入。

    调用方已校验向量；返回Python float，数值截到[0,1]避免浮点误差。
    """
    # TODO：两侧L2范数 -> 零范数分支 -> 点积除范数乘积 -> clip。
    # 显式float64，点积与范数在同一数值类型中计算。
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    
    # 无类型不是“与另一部无类型完全相同”，项目约定相似度为0。
    if nx == 0. or ny == 0.:
        return 0.
    similarity = float(np.dot(x, y) / (nx * ny))
    
    # 理论范围[0,1]，clip只修正浮点误差，不接受非法输入。
    return float(np.clip(similarity, 0., 1.))


def percentile_relevance(candidates):
    """练习2：输入已按末级排序分降序、原始ID升序排列且ID唯一。

    返回{movie_id: rel}。N>=2时零基位置i对应(N-1-i)/(N-1)；
    单候选rel=1，空输入{}。这是项目的百分位秩约定，不使用原始概率。
    同分候选已经由Day06按ID确定顺序；不在这里再次排序或重算分数。
    """
    # TODO：空/单项分支 -> enumerate保持上游顺序 -> 计算百分位秩。
    count = len(candidates)
    if count == 0:
        return {}
    if count == 1:
        return {candidates[0].movie_id: 1.}
    
    # 输入顺序已由Day06确定；第一名1，最后一名0，中间等距。 不按movie_id重新排序，也不将全库电影数作为分母。
    return {candidate.movie_id: (count - 1 - index) / (count - 1) for index, candidate in enumerate(candidates)}

@dataclass(frozen=True)
class RerankStep:
    candidate: object
    rank: int
    original_rank: int
    relevance: float
    redundancy: float
    mmr_score: float
    genre_missing: bool


def rerank(candidates, k, lambda_, vectors):
    """工程入口：非法参数/重复ID即报错，不偷偷去重；短列表不补齐。

    返回list[RerankStep]，candidate必须保留原对象，含sources/evidence。
    vectors缺少候选ID报错；全零为合法缺失类型。空候选仍先验证参数。
    """
    validate_request(k, lambda_)
    values = list(candidates)
    validate_ids([c.movie_id for c in values])
    arrays = validate_vectors(vectors)
    if not {c.movie_id for c in values} <= arrays.keys():
        raise ValueError('Candidate missing from genre catalog')
    return _greedy_mmr(values, min(k, len(values)), float(lambda_), arrays)


def _greedy_mmr(candidates, k, lambda_, vectors):
    """练习3：用增量最大相似度选择至多k项，返回完整逐步解释。

    每步argmax lambda*rel-(1-lambda)*redundancy；首轮冗余0。
    精确同分按rel降序，再movie_id升序。lambda=1必须还原输入前k项。
    每次选出一项后，更新剩余项max_similarity，不能只看最近选中的一项。
    时间O(K*C*G)，额外O(C)，不建C×C或全库两两矩阵。
    original_rank/rank均从1开始。记录的是选中当时的冗余与MMR值；
    mmr_score可为负，不是概率，也不能选完再按此分数排序。
    """
    # TODO：取练习2相关性；初始化剩余候选、原名次、最大冗余缓存。
    # TODO：循环选择 -> 保存RerankStep和缺失标记 -> 移除 -> 增量更新缓存。
    # TODO：调用练习1，保留原candidate引用，不修改传入列表或向量。
    relevance = percentile_relevance(candidates)
    
    # 新建容器，不在调用方列表上pop或sort；值仍是原Candidate对象。
    remaining = {candidate.movie_id: candidate for candidate in candidates}
    original_rank = {candidate.movie_id: index for index, candidate in enumerate(candidates, 1)}
    
    # 初始已选集合为空，所有候选最大相似度=0。
    redundancy = dict.fromkeys(remaining, 0.)
    steps = []
    for rank in range(1, k + 1):
        if not remaining:
            break
        # max按tuple从左到右比较；末项-id让较小原始ID胜出。
        # rel是明确的第二决胜键，lambda=0的首轮也保持确定性。
        mid = max(remaining, key=lambda item: (
            lambda_ * relevance[item] - (1 - lambda_) * redundancy[item],
            relevance[item], -item))
        score = lambda_ * relevance[mid] - (1 - lambda_) * redundancy[mid]
        steps.append(RerankStep(
            candidate = remaining.pop(mid), rank = rank, original_rank = original_rank[mid],
            relevance = float(relevance[mid]), redundancy = float(redundancy[mid]),
            mmr_score = float(score), genre_missing = not bool(np.any(vectors[mid]))))
        
        # max保留“与更早已选电影重复”的信息，不能覆盖成最近一对相似度。
        for other in remaining:
            similarity = genre_cosine(vectors[mid], vectors[other])
            redundancy[other] = max(redundancy[other], similarity)
    
    return steps


def apply_mmr(candidates, vectors, k=20, lambda_=.8):
    """HTTP/CLI与离线评估共同调用；计时仅含重排计算。"""
    import time

    start = time.perf_counter()
    steps = rerank(candidates, k, lambda_, vectors)
    explanation = {s.candidate.movie_id: {
        'rank': s.rank, 'original_rank': s.original_rank, 'relevance': s.relevance,
        'redundancy': s.redundancy, 'mmr_score': s.mmr_score,
        'genre_missing': s.genre_missing} for s in steps}
    trace = {'stage': 'mmr', 'source': 'genre_cosine_percentile_rank', 'requested': k,
        'input_count': len(candidates), 'returned': len(steps),
        'elapsed_ms': (time.perf_counter()-start)*1000, 'lambda_value': lambda_,
        'genre_missing_count': sum(not np.any(vectors[c.movie_id]) for c in candidates),
        'candidates': [{'movie_raw_id': s.candidate.movie_id, 'score': s.mmr_score,
            **explanation[s.candidate.movie_id], 'sources': list(s.candidate.sources)} for s in steps]}
    return [s.candidate for s in steps], trace, explanation
