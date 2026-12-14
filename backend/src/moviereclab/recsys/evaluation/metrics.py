"""练习5：计算一次推荐的Recall和二元相关性NDCG。"""

from collections.abc import Sequence, Set
from math import log2


def _validate_inputs(recommended:Sequence[int], k: int) -> None:
    """两个指标共用的检查；不修改或自动去重输入。"""
    # 契约要求k为正整数；类型注解不会在运行时自动检查。
    # bool是int的子类，这里显式拒绝True和False。
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    
    # set去重只用来比较长度，真正计算仍使用原有顺序。
    # 检查整个列表：即使重复出现在前k项之外，也属于错误。
    if len(set(recommended)) != len(recommended):
        raise ValueError("recommended must not contain duplicate movie IDs")



def recall_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float | None:
    """TODO: hit count / len(relevant). Empty relevant -> None (not zero).
    k must be positive; duplicate recommended IDs raise ValueError (anywhere).
    Short lists are allowed; never pad with duplicates. Do not mutate inputs.
    """
    """命中相关电影数 / 相关电影总数；没有相关电影时返回None。"""
    # 先校验，再处理空真值，避免错误输入被提前返回掩盖。
    _validate_inputs(recommended, k)
    if not relevant:
        return None
    
    # 切片[:k]取前k项；不足k项时取全部，不补电影。
    # 列表已保证无重复，所以每命中一部就加1即可。
    hits = 0
    for movie_id in recommended[:k]:
        if movie_id in relevant:
            hits += 1
            
    # Python的/是真除法；例如1/2得到0.5。
    return hits / len(relevant)
    
    


def ndcg_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float | None:
    """TODO: binary DCG=sum(rel_r/log2(r+1)), rank starts at 1.
    IDCG uses min(k,len(relevant)), even when returned list is shorter than k.
    Empty relevant -> None. Validation is identical to recall_at_k.
    """
    """真实DCG / 理想DCG；相关性为0或1，无相关电影时返回None。"""
    _validate_inputs(recommended, k)
    if not relevant:
        return None
    
    dcg = 0.0
    # enumerate同时给出位置和电影；排名从1开始，不是从0开始。
    for rank, movie_id in enumerate(recommended[:k], start = 1):
        if movie_id in relevant:
            dcg += 1.0 / log2(rank + 1)
            # 不相关的电影贡献0，但仍占据这个排名位置。
    
    # 理想情况最多能放min(k,相关数)部相关电影。
    # 不使用len(recommended)，否则短列表会不合理地获得高分。
    ideal_hits = min(k, len(relevant))
    idcg = 0.0
    for rank in range(1, ideal_hits + 1):
        idcg += 1.0 / log2(rank + 1)
        
    # k>0且相关集合非空，因此idcg必定>0，不会除以0。
    return dcg / idcg
