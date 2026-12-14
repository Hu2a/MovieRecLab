"""Day04：负采样只接收当前训练窗，禁止传入未来历史。"""
import numpy as np  # noqa: F401 - learner uses local RNG and int64 output


def sample_negative(user_ids, allowed_items, seen, seed):
    """返回 int64[N] 原始电影ID，每个正例独立均匀有放回采一个负例。

    allowed_items为训练窗电影全集；seen包含该窗所有评分（含低分/中性）。
    输出顺序对应user_ids；固定seed可复现，不修改输入。空用户返回空数组。
    任一请求用户没有可采负例时抛ValueError，不能无限拒绝采样。
    排序候选后使用np.random.default_rng(seed)，避免集合顺序影响结果。
    """
    # TODO 1：为每个不同用户缓存负例池，避免每个正例重复构建全集差集；计算 sorted(set(allowed_items) - seen.get(user,set()))。
    # TODO 2：先检查空池；使用局部随机数生成器，逐个用户独立抽取。
    # TODO 3：返回np.asarray(..., dtype=np.int64)，不读取B/C/D。
    
    # 1. 保留请求顺序；同一用户可能出现多次，对应不同正例。
    users = list(user_ids)
    if not users:
        return np.empty(0, dtype = np.int64)
    
    # 2. 每个不同用户只建立一次池，避免每个正例都重复求差集。 seen必须包含训练窗所有评分，不能只包含正反馈。
    catalog = set(allowed_items)
    pools = {}
    for user_id in users:
        if user_id in pools:
            continue
        # 排序让随机数相同的时候，集合遍历顺序不影响采样结果。
        pool = np.asarray(
            sorted(catalog - set(seen.get(user_id, ()))), dtype = np.int64
        )
        if pool.size == 0:
            # 在开始抽样前检查所有请求用户，避免无限拒绝采样。
            raise ValueError(f"No valid negative items for user {user_id}")
        pools[user_id] = pool
        
    # 3. 使用局部生成器，不修改NumPy的全局随机状态。
    rng = np.random.default_rng(seed)
    # 每次choice独立调用：重复用户可以抽到相同电影，这是有放回采样。
    return np.asarray(
        [rng.choice(pools[user_id]) for user_id in users], dtype = np.int64
    )
    
    
