"""Day05练习2：B只提供标签；本模块不构造任何特征。"""

import pandas as pd

SAMPLE_COLUMNS = ["user_raw_id", "movie_raw_id", "label", "sample_weight", "sampled_negative"]


def build_ranking_samples(a: pd.DataFrame, b: pd.DataFrame, seed: int = 42,
                          negative_ratio: int = 4, positive_threshold: float = 4.) -> pd.DataFrame:
    """输出固定 SAMPLE_COLUMNS，按(user_raw_id,movie_raw_id)升序，无重复用户电影。

    I_A含A中全部电影；A已评分目标全部排除。B先按(time,source_row)取最新状态，
    >=threshold为正例(label=1,weight=1)，<=2为显式负例(0,1)，3分等中性不输出。
    B新增/冷电影不输出。B每个用户的采样池=I_A减去该用户A/B所有已评分电影，
    包括B中已被撤销的旧评分；不能使用C/D。仅有显式负例的B用户也保留。
    每用户对其正例数*negative_ratio抽样，无放回，池不足取全池，不复制补齐；
    用np.random.default_rng(seed)，按用户升序遍历、池先按ID升序，最终行排序。
    采样负例label=0,weight=.25,sampled_negative=True；其余标记False。
    空B返回固定列空表；不修改输入；负采样比须正Python int，seed非负int。
    """
    # TODO：I_A和A seen；B最新状态与完整B seen分别计算，不能混为一份。
    # TODO：筛可推荐目标，生成正例/显式负例，再从合法池可复现采样。
    # TODO：固定列序、稳定行序、权重和来源标记；禁止给中性电影贴负标签。
    import numpy as np
    
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a non-negative integer")
    if type(negative_ratio) is not int or negative_ratio <= 0:
        raise ValueError("Negative ratio must be a positive integer")
    
    # 明确空表dtype，避免空结果中的bool列退化为object。
    dtypes = {"user_raw_id": "int64", "movie_raw_id": "int64", "label": "int8", "sample_weight": "float64", "sampled_negative": "bool"}
    if b.empty:
        return pd.DataFrame(columns = SAMPLE_COLUMNS).astype(dtypes)
    
    # 1. I_A不是A正例集合：低分/中性电影也属于可训练目录。
    catalog = {int(mid) for mid in a.movie_raw_id}
    a_seen = {int(u): set(map(int, g.movie_raw_id)) for u, g in a.groupby("user_raw_id", sort = False)}
    b_seen = {int(u): set(map(int, g.movie_raw_id)) for u, g in b.groupby("user_raw_id", sort = False)}
    
    
    # 2. 最新状态仅用于标签，不能用它替代上面“全部已评分”集合。
    latest = b.sort_values(["event_time_utc", "source_row"]).drop_duplicates(
        ["user_raw_id", "movie_raw_id"], keep="last"
    )
    rng = np.random.default_rng(seed)
    rows = []
    for user_id, group in latest.groupby("user_raw_id", sort = True):
        user_id = int(user_id)
        seen_before = a_seen.get(user_id, set())
        positive_count = 0
        
        # 3. A已评分目标、I_A外冷电影、中性评分都不输出标签行。
        for event in group.sort_values("movie_raw_id").itertuples(index=False):
            mid = int(event.movie_raw_id)
            if mid not in catalog or mid in seen_before:
                continue
            if event.rating >= positive_threshold:
                label = 1
                positive_count += 1
            elif event.rating <= 2:
                label = 0
            else:
                continue
            rows.append([user_id, mid, label, 1., False])
            
        # 4. 即使某B评分最后变为中性，也不能把那部电影抽成未评分负例。  池先排序；每个用户只构建一次，不为每个正例重复求全集差集。
        pool = sorted(catalog - seen_before - b_seen[user_id])
        size = min(positive_count * negative_ratio, len(pool))
        if size:
            negatives = rng.choice(pool, size=size, replace=False)
            rows.extend([user_id, int(mid), 0, .25, True] for mid in negatives)
            
    # 全部用户遍历后统一返回；不能在循环中只返回第一位用户。
    # 没有正例但有显式负例的用户，其真实负例行仍在rows中。
    result = pd.DataFrame(rows, columns=SAMPLE_COLUMNS).astype(dtypes)
    return result.sort_values(["user_raw_id", "movie_raw_id"]).reset_index(drop=True)
                                 
    
