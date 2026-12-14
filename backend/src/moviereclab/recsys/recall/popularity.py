"""Day02 练习1—4：只提供契约，不提供算法答案。"""

from collections.abc import Sequence

import pandas as pd

from ..contracts import RecallHit, UserContext


def fit_counts(a_ratings: pd.DataFrame, positive_threshold: float = 4.0) -> dict[int, int]:
    """练习1：返回 I_A 每部电影的正反馈人数，包含零计数电影。

    调用方只传 A。重复(user,movie)按(event_time_utc,source_row)取最后状态；
    最新评分 >= threshold 才贡献1，同用户同电影最多一次。原始ID作键。
    空A返回{}；不修改输入。不得读取B/C/D。
    """
    # TODO 1：记录 A 中出现过的全部电影，初始化计数为0。
    # TODO 2：确定每个用户电影的最后状态，再筛正反馈。
    # TODO 3：统计人数，返回 Python int 键和值。
    
    #1. 空A没有训练电影，直接返回空字典。
    if a_ratings.empty:
        return {}
    
    #2. 先保存A出现过的全部电影，而不是只保存高分电影。
    counts = {int(movie_id): 0 for movie_id in a_ratings["movie_raw_id"].unique()}
    
    # 3. 按时间从早到晚排序；同一秒内，source_row较大的事件排在后面。
    ordered = a_ratings.sort_values(
        ["event_time_utc", "source_row"],
        ascending = [True, True],
    )
    
    # 4. 每个“用户—电影”只保留排序后的最后一行。
    latest = ordered.drop_duplicates(
        subset = ["user_raw_id", "movie_raw_id"],
        keep = "last",
    )
    
    # 5. >=包含恰好等于阈值的评分，例如默认阈值下4分也算正反馈。
    positive = latest.loc[latest["rating"] >= positive_threshold]
    
    # 6. 按电影分组，统计不同用户的人数。
    positive_counts = positive.groupby("movie_raw_id")["user_raw_id"].nunique()
    
    # 7. 只更新有正反馈的电影，其余电影保留初始化时的0。
    for movie_id, user_count in positive_counts.items():
        counts[int(movie_id)] = int(user_count)
        
    return counts
    
    
    

def rank_movies(counts: dict[int, int]) -> list[int]:
    """练习2：count降序、原始ID升序；零计数保留，空字典返回[]。"""
    # TODO：明确两个排序键；不改输入，不把ID当数组下标。
    # Python按元组从左到右比较：
    # 第一项用负人数，让人数多的排在前面；
    # 第一项相同时，第二项用电影ID本身，让ID小的排在前面。
    return sorted(
        counts,
        key = lambda movie_id: (-counts[movie_id], movie_id)
    )




def build_seen(history: pd.DataFrame, as_of: int) -> set[int]:
    """练习3：返回 event_time_utc < as_of 的全部已评分电影，包含低分。

    允许history含边界及未来事件，但它们不能进入seen。空表使用规范评分列。
    """
    # TODO：先按严格时间截点过滤，再构造原始电影ID集合。
    # 1. 只看严格早于截点的事件。
    visible = history.loc[history["event_time_utc"] < as_of]
    
    # 2. 不检查rating：低分、中性分、高分都代表“已经评分”。
    return {int(movie_id) for movie_id in visible["movie_raw_id"]}


def select_candidates(
    ranked_ids: Sequence[int], allowed_ids: set[int], seen: set[int], limit: int
) -> list[int]:
    """练习4：保持输入顺序，过滤非法/seen/重复，继续扫描直到limit。

    不足limit返回实际短列表；不补重复电影。空输入返回[]。
    limit必须是正Python整数，拒绝bool。所有输入保持原样。
    """
    # TODO：检查limit；维护结果及已输出集合；过滤后再判断数量。
    # 1. 必须先校验参数，即使候选为空也不能跳过非法limit。
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive integer")
    
    # 2. 列表保存推荐顺序；集合用于快速判断是否已经输出。创建自己的容器，不修改ranked_ids、allowed_ids或seen。
    result: list[int] = []
    selected: set[int] = set()
    
    # 3. 从排名最前的电影开始扫描，不能提前只截前limit项。
    for movie_id in ranked_ids:
        if movie_id not in allowed_ids:
            continue
        
        if movie_id in seen:
            continue
        
        if movie_id in selected:
            continue
        
        result.append(movie_id)
        selected.add(movie_id)
        
        # 加够limit部就停止；被跳过的项不占推荐名额。
        if len(result) >= limit:
            break
        
    return result    
    


class Popularity:
    """工程外壳：调用你的函数；持久化由 model_store 负责。"""

    def __init__(self, counts: dict[int, int], ranked_ids: list[int]):
        self.counts = counts
        self.ranked_ids = ranked_ids

    @classmethod
    def fit(cls, train_snapshot: pd.DataFrame, config) -> "Popularity":
        counts = fit_counts(train_snapshot, config.positive_threshold)
        return cls(counts, rank_movies(counts))

    def recall(self, context: UserContext, limit: int, as_of: int) -> list[RecallHit]:
        if as_of != context.as_of:
            raise ValueError("as_of must match UserContext")
        seen = build_seen(context.history, as_of)
        ids = select_candidates(self.ranked_ids, set(self.counts), seen, limit)
        return [RecallHit(mid, "popularity", float(self.counts[mid]), rank)
                for rank, mid in enumerate(ids, 1)]

    def save(self, path, manifest):
        from ...model_store import save_model
        save_model(path, self, manifest)

    @classmethod
    def load(cls, path, expected_mapping_hash):
        from ...model_store import load_model
        return load_model(path, {"mapping_hash": expected_mapping_hash})[0]
