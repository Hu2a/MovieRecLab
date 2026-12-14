"""Day03 ItemCF：工程外壳已接通，四个核心函数由学习者完成。"""

from dataclasses import dataclass
from typing import NamedTuple

import pandas as pd

from ..contracts import RecallHit, UserContext
from .popularity import build_seen, select_candidates

Neighbors = dict[int, list[tuple[int, float]]]


class Seed(NamedTuple):
    movie_id: int
    weight: float


@dataclass(frozen=True)
class Contribution:
    seed_movie_id: int
    similarity: float
    weight: float
    contribution: float


@dataclass(frozen=True)
class CandidateScore:
    score: float
    evidence: tuple[Contribution, ...]


def build_positive_histories(
    a_ratings: pd.DataFrame, positive_threshold: float = 4.0,
) -> dict[int, frozenset[int]]:
    """练习1：只从A构造二值正历史，返回 user_raw_id -> frozenset(movie_raw_id)。

    每个(user,movie)按(event_time_utc,source_row)取最新状态再判断>=threshold。
    无正反馈的用户不输出；空A返回{}；不修改输入。训练不使用评分权重。
    """
    # TODO 1：按时间和来源行号排序，同用户电影仅保留最后状态。
    # TODO 2：筛正反馈，按用户构造去重电影集合；键和值均用原始ID。
    
    """只从A构造每位用户的二值正反馈电影集合，不修改输入。"""
    # 1. 空A没有可以拟合的正历史。
    if a_ratings.empty:
        return {}
    
    # 2. 按事件时间升序排列；同一秒按原始来源行号升序排列。
    # sort_values返回新表，不会原地修改a_ratings。
    ordered = a_ratings.sort_values(
        ["event_time_utc", "source_row"],
        ascending = [True, True],
    )
    
    # 3. 排在最后的事件才是该用户对该电影的最新状态。
    # 不能只按movie去重，否则会把不同用户的反馈合并。
    latest = ordered.drop_duplicates(
        subset=["user_raw_id", "movie_raw_id"], 
        keep="last",
    )
    
    # 4. 必须在确定最新状态后再判断正反馈。
    # 用户先给5分、后给2分时，这部电影不能继续算作喜欢。
    positive = latest.loc[latest["rating"] >= positive_threshold]
    
    # 5. 每个用户对应一个不重复、不可变的电影ID集合。
    # frozenset只有是否出现的含义，不保存评分和顺序。
    # int把pandas/NumPy整数转成项目约定的Python原始ID。
    result: dict[int, frozenset[int]] = {}
    for user_id, group in positive.groupby("user_raw_id", sort = True):
        result[int(user_id)] = frozenset(
            int(movie_id) for movie_id in group["movie_raw_id"]
        )
        
    # 没有正反馈的用户不会出现在positive分组中，因此自然不输出。
    return result

              



def build_neighbors(
    histories: dict[int, frozenset[int]], item_ids: set[int], neighbor_limit: int = 100,
) -> Neighbors:
    """练习2：c_ij/sqrt(n_i*n_j)，返回 I_A 每部电影的TopL正相似邻居。

    item_ids包含A中全部电影（含零正反馈）；孤立电影返回[]，空I_A返回{}。
    清对角，只保留sim>0；按sim降序、邻居原始ID升序，逐行裁L。
    裁剪前相似度对称；独立TopL后不要求邻接表对称。L为正Python int，拒绝bool。
    不修改输入；histories中电影不属于item_ids时抛ValueError。
    禁止稠密用户×物品矩阵，建议CSR/逐行稀疏共现；不要先toarray全表。
    """
    # TODO 1：先验证L及电影全集，累计每部电影的正反馈用户数和非自身共现。
    # TODO 2：余弦归一化，去除对角和零值；不要给零频次除零。
    # TODO 3：稳定排序逐行裁邻居，保留全集中的空行；监测中间共现规模。
    
    """用物品到用户的倒排索引逐行算余弦，只保存每行TopL。"""
    from math import sqrt
    
    # 1. 先校验L，空输入也不能掩盖非法参数。
    # bool是int的子类，type(...) is int会明确拒绝True/False。
    if type(neighbor_limit) is not int or neighbor_limit <= 0:
        raise ValueError("neighbor_limit must be a positive integer")
    
    # 2. 给I_A中的每部电影建立空用户集合，保留零正反馈电影。
    # 这是字典，不会用稀疏的原始movie_id直接当数组位置。
    item_users: dict[int, set[int]] = {int(mid): set() for mid in item_ids}
    for user_id, liked_items in histories.items():
        if not liked_items.issubset(item_ids):
            raise ValueError("History contains a movie outside item_ids")
        for movie_id in liked_items:
            item_users[movie_id].add(user_id)
            
    # 3. 某电影的正反馈人数就是倒排集合的大小。
    # 同用户同电影最多在集合中出现一次；训练不乘4/5分权重。
    frequencies = {mid: len(users) for mid, users in item_users.items()}
    neighbors: Neighbors = {int(mid): [] for mid in sorted(item_ids)}
    
    # 4. 一次只构建一部电影的共现行，处理完就释放该临时行。
    for movie_id in sorted(item_ids):
        if frequencies[movie_id] == 0:
            continue
        
        co_counts: dict[int, int] = {}
        for user_id in sorted(item_users[movie_id]):
            for other_id in histories[user_id]:
                if other_id == movie_id:
                    continue
                co_counts[other_id] = co_counts.get(other_id, 0) + 1
                
        # 5. 余弦 = 共同正反馈人数 / sqrt(两部电影人数的乘积)。
        row: list[tuple[int, float]] = []
        for other_id, common_users in co_counts.items():
            denominator = sqrt(frequencies[movie_id] * frequencies[other_id])
            if denominator == 0:
                continue
            similarity = common_users / denominator
            if similarity > 0:
                row.append((int(other_id), float(similarity)))
        
        # 6. 相似度高的在前，相同相似度按原始电影ID从小到大。
        # 对集合的遍历顺序不作假设，最终结果由这两个排序键确定。
        row.sort(key = lambda pair: (-pair[1], pair[0]))
        neighbors[int(movie_id)] = row[:neighbor_limit]
        
    return neighbors


def select_seeds(
    history: pd.DataFrame, as_of: int, positive_threshold: float = 4.0,
    history_limit: int = 100,
) -> list[Seed]:
    """练习3：严格早于as_of的最新正状态，最近H部作为种子。

    先过滤event_time_utc<as_of，再按(user,movie)取最新状态，筛正反馈。
    排序(event_time_utc降序,source_row降序,movie_raw_id升序)，再截H。
    权重为rating-positive_threshold+1（默认4分=1，5分=2）。
    返回Seed列表；空历史[]；H正Python int，拒绝bool；不修改输入。
    history是单用户画像；种子可不在I_A，score_history忽略无邻居的种子。
    """
    # TODO：截点、最新状态、筛正反馈、最近排序、截H、构造Seed；次序不能颠倒。
    
    """从截点前的最新正状态中，选最近H部电影作为带权种子。"""
    # 1. 参数检查放在空输入处理之前，避免空表绕过非法H。
    if type(history_limit) is not int or history_limit <= 0:
        raise ValueError("history_limit must be a positive integer")
    
    # 2. 严格小于as_of；边界事件和未来事件都不能进入当前画像。
    # 必须先截时间，否则未来低分可能错误撤销当前可见的高分。
    visible = history.loc[history['event_time_utc'] < as_of]
    if visible.empty:
        return []
    
    # 3. 在可见历史中按时间/source_row确认每个用户电影的最新状态。
    ordered = visible.sort_values(
        ["event_time_utc", "source_row"],
        ascending = [True, True]
        )
    latest = ordered.drop_duplicates(
        subset = ["user_raw_id", "movie_raw_id"],
        keep = "last"
    )
    
    # 4. 最新状态达到阈值才可作种子，最新低分会撤销旧正反馈。
    positive = latest.loc[latest['rating'] >= positive_threshold]
    
    # 5. 先按最近排序，再截H；不能直接取原始表的前H行。
    # 同秒优先source_row较大的；再用movie_id升序稳定破同分。
    recent = positive.sort_values(
        ["event_time_utc", "source_row", "movie_raw_id"],
        ascending = [False, False, True]
    ).head(history_limit)
    
    # 6. 本函数输入为单用户画像，返回顺序明确的Seed列表。
    # 默认阈值4：4分权重1，5分权重2；阈值5时5分权重为1。
    seeds: list[Seed] = []
    for row in recent.itertuples(index = False):
        seeds.append(Seed(
            movie_id = int(row.movie_raw_id),
            weight = float(history.attrs.get('online_seed_weights', {}).get(int(row.movie_raw_id), row.rating - positive_threshold + 1.0))
        ))
    return seeds


def score_history(history: list[Seed], neighbors: Neighbors) -> dict[int, CandidateScore]:
    """练习4：沿每个种子的邻居累加weight*similarity，并逐项记录贡献。

    返回候选ID -> CandidateScore(score, tuple[Contribution,...])，仅正分候选。
    evidence按传入种子顺序，score必须等于贡献和。未知种子忽略；空输入{}。
    此层不做seen过滤或TopK；一部种子在输入中出现多次时抛ValueError。
    不修改history/neighbors，不补热门，不读取未来反馈或数据库。
    """
    # TODO 1：验证重复种子，遍历其邻居，记录seed、sim、weight和乘积。
    # TODO 2：对同一候选汇总总分，使用CandidateScore/Contribution返回。
    
    """沿种子邻居记录逐项贡献，再按候选电影汇总分数。"""
    # 1. 输入种子不能重复，否则同一部历史电影会被计算多次。
    # 先检查完整输入：即便重复的是未知种子，也不能静默忽略错误。
    seen_seed_ids:set[int] = set()
    for seed in history:
        if seed.movie_id in seen_seed_ids:
            raise ValueError("Duplicate seed found")
        seen_seed_ids.add(seed.movie_id)
        
    # 2. 临时字典：候选ID -> 该候选收到的逐种子贡献列表。
    # 新建自己的列表，不向history或neighbors写入内容。
    evidence_by_movie: dict[int, list[Contribution]] = {}
    for seed in history:
        # get默认[]：B中新电影等未知种子无邻居时，直接不产生贡献。
        for movie_id, similarity in neighbors.get(seed.movie_id, []):
            contribution = float(seed.weight * similarity)
            if contribution <= 0:
                continue
            
            # setdefault仅为本地候选建立列表，随后按种子输入顺序追加。
            evidence_by_movie.setdefault(int(movie_id), []).append(
                Contribution(
                    seed_movie_id = int(seed.movie_id),
                    similarity = float(similarity),
                    weight = float(seed.weight),
                    contribution = contribution,
                )
            )
    
    # 3. 从实际保存的证据求和，让分数与解释使用完全相同的贡献项。
    scores: dict[int, CandidateScore] = {}
    for movie_id, evidence in evidence_by_movie.items():
        total = float(sum(part.contribution for part in evidence))
        if total > 0:
            scores[movie_id] = CandidateScore(
                score = total,
                evidence = tuple(evidence),
            )
    
    # 此处不排序、不取TopK、不做seen过滤，交给已有ItemCF.recall外壳。
    # 空history或所有种子均未知时，循环不产生候选，结果自然为{}。
    return scores

class ItemCF:
    """编排、过滤与统一接口；核心计算只调用上面四个练习。"""

    def __init__(self, neighbors: Neighbors, neighbor_limit=100, history_limit=100,
                 positive_threshold=4.0, allowed_ids: set[int] | None = None):
        self.neighbors = neighbors
        self.neighbor_limit = neighbor_limit
        self.history_limit = history_limit
        self.positive_threshold = positive_threshold
        self.allowed_ids = set(neighbors) if allowed_ids is None else set(neighbors) & allowed_ids

    @classmethod
    def fit(cls, train_snapshot, config):
        histories = build_positive_histories(train_snapshot, config.positive_threshold)
        item_ids = {int(mid) for mid in train_snapshot.movie_raw_id}
        neighbors = build_neighbors(histories, item_ids, config.itemcf.neighbor_limit)
        return cls(neighbors, config.itemcf.neighbor_limit, config.itemcf.history_limit,
                   config.positive_threshold)

    def recall(self, context: UserContext, limit: int, as_of: int) -> list[RecallHit]:
        if as_of != context.as_of:
            raise ValueError("as_of must match UserContext")
        seeds = select_seeds(context.history, as_of, self.positive_threshold, self.history_limit)
        scores = score_history(seeds, self.neighbors)
        ranked = sorted(scores, key=lambda mid: (-scores[mid].score, mid))
        ids = select_candidates(ranked, self.allowed_ids, build_seen(context.history, as_of), limit)
        return [RecallHit(mid, "itemcf", float(scores[mid].score), rank, scores[mid].evidence)
                for rank, mid in enumerate(ids, 1)]

    def save(self, path, manifest):
        from ...itemcf_store import save_itemcf
        save_itemcf(path, self, manifest)

    @classmethod
    def load(cls, path, expected_mapping_hash):
        from ...itemcf_store import load_itemcf
        return load_itemcf(path, {"mapping_hash": expected_mapping_hash})[0]
