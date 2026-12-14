"""Day05 召回工程编排；RRF 核心由学习者实现。ID 均为 MovieLens 原始ID。"""

from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
from typing import Protocol

from .contracts import RecallHit, UserContext
from .recall.popularity import build_seen

ROUTES = ("popularity", "itemcf", "mf")


class RecallRoute(Protocol):
    """Swing 后续实现此接口后显式注册；本日不以空列表冒充 Swing。"""

    def recall(self, context: UserContext, limit: int, as_of: int) -> list[RecallHit]: ...


@dataclass(frozen=True)
class Candidate:
    movie_id: int
    sources: tuple[str, ...]
    source_scores: dict[str, float]
    source_ranks: dict[str, int]
    rrf_score: float
    evidence: tuple = ()
    fallback: bool = False


def fuse_rrf(routes: dict[str, list[RecallHit]], limit: int = 400,
             weights: dict[str, float] | None = None, constant: float = 60.) -> list[Candidate]:
    """练习1：多路按 movie_id 合并，sum(weight_s/(constant+rank_s))，再裁 limit。

    路由键作为来源身份，mf 返回 history_embedding 时仍属于 mf 路。
    保留所有来源分数和名次；缺席来源不写键，不能填0。sources按来源名字典序。
    evidence按来源名字典序拼接；不直接相加原始分。按RRF降序、原始ID升序破同分。
    同一路重复movie_id或source_rank、rank非正整数、非有限分数抛ValueError。
    limit正Python int；constant有限且>0；weights若提供必须覆盖且仅覆盖routes，
    每个权重有限且>0；空路也校验参数。不修改输入，空routes返回[]。
    """
    # TODO：校验参数与每路唯一性；按电影汇聚原分/名次/证据。
    # TODO：仅用名次计算RRF，确定性排序并截断；缺席与真实0分分开。
    import math
    from numbers import Real
    
    # 1. bool是int子类，不能让True变成合法的Top1。
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive integer")
    if (isinstance(constant, bool) or not isinstance(constant, Real)
        or not math.isfinite(constant) or constant <= 0):
        raise ValueError
    
    # None表示默认等权；显式传空字典不是默认值，必须按契约检查。
    route_weights = dict.fromkeys(routes, 1.) if weights is None else dict(weights)
    if set(route_weights) != set(routes):
        raise ValueError
    for weight in route_weights.values():
        if (isinstance(weight, bool) or not isinstance(weight, Real)
            or not math.isfinite(weight) or weight <= 0):
            raise ValueError
    
    # 2. 聚合容器属于当前函数，不向传入RecallHit或列表写值。 路由名字排序固定证据与浮点累加次序，不依赖字典插入顺序。
    merged = {}
    for source in sorted(routes):
        used_ids, used_ranks = set(), set()
        for hit in routes[source]:
            mid, rank = hit.movie_id, hit.source_rank
            if type(mid) is not int or mid <= 0:
                raise ValueError
            if type(rank) is not int or rank <= 0:
                raise ValueError
            if mid in used_ids or rank in used_ranks:
                raise ValueError
            if (isinstance(hit.raw_score, bool) or not isinstance(hit.raw_score, Real)
                or not math.isfinite(hit.raw_score)):
                raise ValueError
            used_ids.add(mid)
            used_ranks.add(rank)
            
            row = merged.setdefault(mid,{"scores": {}, "ranks": {}, "parts": [], "evidence": []})
            # 使用source而不是hit.source：history_embedding依然属于mf路。
            row["scores"][source] = float(hit.raw_score)
            row["ranks"][source] = rank
            row["parts"].append(float(route_weights[source]) / (constant + rank))
            row["evidence"].extend(hit.evidence)
            
    # 3. 缺席来源不创建字典键；真实0分仍会在scores中出现。 fsum只对名次贡献求和，scores只用于展示/后续特征，不参与此求和。
    result = []
    for mid, row in merged.items():
        score = math.fsum(row["parts"])
        if not math.isfinite(score):
            raise ValueError
        result.append(Candidate(
            movie_id = mid,
            sources = tuple(sorted(row["scores"])),
            source_scores = row["scores"],
            source_ranks = row["ranks"],
            rrf_score = score,
            evidence = tuple(row["evidence"]),
        ))
        
    # 4. 先融合全部电影，再统一裁预算；平局按原始ID升序。
    result.sort(key = lambda candidate: (-candidate.rrf_score, candidate.movie_id))
    return result[:limit]


def source_report(routes, candidates):
    """只报告本次候选交集与独有数量；没有标签时不伪称独有正例。"""
    sets = {s: {h.movie_id for h in hits} for s, hits in routes.items()}
    return {
        "route_counts": {s: len(ids) for s, ids in sets.items()},
        "pair_intersections": {f"{a}&{b}": len(sets[a] & sets[b])
                               for a, b in combinations(sorted(sets), 2)},
        "unique_counts": {s: len(ids - set().union(*(v for k, v in sets.items() if k != s)))
                          for s, ids in sets.items()},
        "union_count": len(set().union(*sets.values())),
        "fused_count": len(candidates),
        "fallback_count": sum(c.fallback for c in candidates),
    }


class RecallPipeline:
    def __init__(self, routes, item_ids, route_limit=200, fused_limit=400):
        if set(routes) != set(ROUTES) or any(routes[s] is None for s in ROUTES):
            raise ValueError("Fusion requires loaded popularity, itemcf and mf models")
        if any(type(n) is not int or n <= 0 for n in (route_limit, fused_limit)):
            raise ValueError("Recall limits must be positive integers")
        self.routes, self.item_ids = routes, set(item_ids)
        self.route_limit, self.fused_limit = route_limit, fused_limit

    def run(self, context, allowed_ids=None):
        allowed = self.item_ids if allowed_ids is None else self.item_ids & set(allowed_ids)
        seen = build_seen(context.history, context.as_of)
        eligible = allowed - seen
        # 类型过滤必须在每路TopN之前发生。全库请求后过滤、重排名次、裁每路预算。
        routes, stages = {}, []
        for name in ROUTES:
            start = perf_counter()
            hits = self.routes[name].recall(context, len(self.item_ids), context.as_of)
            valid, used = [], set()
            for hit in hits:
                if hit.movie_id in eligible and hit.movie_id not in used:
                    used.add(hit.movie_id)
                    valid.append(RecallHit(hit.movie_id, hit.source, hit.raw_score,
                                           len(valid)+1, hit.evidence))
            routes[name] = valid[:self.route_limit]
            stages.append({"stage": "recall", "source": name,
                           "requested": self.route_limit, "returned": len(routes[name]),
                           "input_count": len(self.item_ids),
                           "elapsed_ms": (perf_counter()-start)*1000,
                           "candidates": [{'movie_raw_id': h.movie_id, 'score': h.raw_score,
                               'rank': h.source_rank, 'sources': [h.source]} for h in routes[name]]})
        start = perf_counter()
        candidates = fuse_rrf(routes, self.fused_limit)
        stages.append({"stage": "fusion", "source": "rrf", "requested": self.fused_limit,
                       "returned": len(candidates), 'input_count': sum(map(len, routes.values())),
                       'elapsed_ms': (perf_counter()-start)*1000,
                       'candidates': [{'movie_raw_id': c.movie_id, 'score': c.rrf_score,
                           'rank': rank, 'sources': list(c.sources),
                           'source_scores': c.source_scores, 'source_ranks': c.source_ranks}
                           for rank, c in enumerate(candidates, 1)]})
        # 只在多路模式补足，保持单路实验语义。补足不伪造三路TopN命中。
        used = {c.movie_id for c in candidates}
        fallback = []
        start = perf_counter()
        for hit in self.routes['popularity'].recall(context, len(self.item_ids), context.as_of):
            if len(candidates) + len(fallback) >= self.fused_limit:
                break
            if hit.movie_id in eligible and hit.movie_id not in used:
                used.add(hit.movie_id)
                fallback.append(Candidate(hit.movie_id, ("fallback",),
                    {"fallback": hit.raw_score}, {"fallback": hit.source_rank}, 0., fallback=True))
        candidates.extend(fallback)
        stages.append({"stage": "fallback", "source": "popularity",
                       "requested": self.fused_limit, "returned": len(fallback),
                       'elapsed_ms': (perf_counter()-start)*1000,
                       'candidates': [{'movie_raw_id': c.movie_id, 'score': c.rrf_score,
                           'rank': rank, 'sources': list(c.sources)}
                           for rank, c in enumerate(fallback, 1)]})
        return candidates, stages, source_report(routes, candidates), routes

    def recall(self, context, limit, as_of):
        if as_of != context.as_of:
            raise ValueError("as_of must match UserContext")
        candidates, _, _, _ = self.run(context)
        return [RecallHit(c.movie_id, "fusion", c.rrf_score, rank)
                for rank, c in enumerate(candidates[:limit], 1)]
