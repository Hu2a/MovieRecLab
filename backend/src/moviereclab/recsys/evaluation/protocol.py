"""Day02练习5—6：查询与汇总也由学习者实现。"""
import pandas as pd

from ..contracts import EvaluationQuery, TimeSplit, UserContext
from ..recall.popularity import build_seen


def build_queries(split: TimeSplit, positive_threshold: float = 4.0) -> list[EvaluationQuery]:
    """仅构造C查询，按C中user_raw_id升序，每个用户一个查询（包含无相关集者）。

    I_A=A全部电影；历史=A+B中该用户事件；as_of=tB。
    candidate=I_A减去历史全部已评分电影；relevant=C中评分>=阈值且在candidate的
    去重电影。不可用正例数=C正例去重集合减I_A的大小。
    cold_user表示A无该用户评分。空C返回[]；不改输入，不读D。
    context.account_id=None，profile_version=0。
    """
    # TODO：先固定 I_A 和 tB；按用户构造历史、seen、相关集及诊断字段。
    a = split.windows["A"]
    b = split.windows["B"]
    c = split.windows["C"]
    
    # 1. 没有验证事件，就没有需要评估的用户。
    if c.empty:
        return []
    # boundaries顺序是(tA, tB, tC)，C起点是第二个边界tB。
    as_of = int(split.boundaries[1])
    
    
    # 2. 训练电影全集包括A中的零正反馈电影，不可扩充为A+B+C目录。
    item_ids = {int(mid) for mid in a["movie_raw_id"]}
    train_users = {int(uid) for uid in a["user_raw_id"]}
    
    
    # 3. 画像只来自A+B，而且严格早于tB；不将C行为加入历史。
    history = pd.concat([a, b], ignore_index = True)
    history = history.loc[history["event_time_utc"] < as_of]
    # 一次按用户分组，避免对每个C用户都重新扫描整张A+B历史表。
    history_by_user = {
        int(uid): group.copy()
        for uid, group in history.groupby("user_raw_id", sort = False)
    }
    empty_history = history.iloc[:0].copy()
    queries: list[EvaluationQuery] = []
    
    
    # 4. sort=True按原始用户ID升序；只遍历C实际出现的用户。不先筛高分，否则无正例用户会从诊断结果中消失。
    for user_id, user_events in c.groupby("user_raw_id", sort = True):
        user_id = int(user_id)
        user_history = history_by_user.get(user_id, empty_history).copy()
        
        # 所有已评分电影都过滤，低分也包括在内。
        seen = build_seen(user_history, as_of)
        candidates = item_ids - seen
        
        # 5. C窗口内达到阈值的电影取集合，重复正例只算一次.本题按C中的正例事件定义真值，不套用练习一的最后状态规则。
        positives = {
            int(mid)
            for mid in user_events.loc[
                user_events["rating"] >= positive_threshold, "movie_raw_id"
            ]
        }
        
        # 6. 真值由完整合法候选决定，与模型实际召回了什么无关。
        relevant = positives & candidates
        unavailable_count = len(positives - item_ids)
        
        context = UserContext(
            account_id = None,   # MovieLens离线用户，不是网站账户。
            dataset_user_id = user_id,
            history = user_history,
            as_of = as_of,
            profile_version = 0
        )
        queries.append(
            EvaluationQuery(
                context = context,
                relevant = frozenset(relevant),
                candidate_count = len(candidates),
                unavailable_positive_count = unavailable_count,
                cold_user = user_id not in train_users  
            )
        )
    
    return queries


def summarize(per_user: list[dict], ks: tuple[int, ...] = (10, 20)) -> dict:
    """输入每行含user_id,relevant_count,candidate_count,unavailable_positive_count,
    cold_user及recall@K/ndcg@K。返回：queries,eligible_users,excluded_users,
    cold_users,unavailable_positive_count,mean_candidate_count与各指标宏平均。
    relevant_count>0才进入指标平均；mean_candidate_count对所有查询平均。
    空输入：计数0，平均值None；无合格用户时指标None，不填0，不改输入。
    """
    # TODO：计数与主指标分母分别处理；复用已经算好的每用户指标。
    # 1. 所有查询都计数；是否能参与主指标，仅由相关集是否非空决定。
    query_count = len(per_user)
    eligible = [row for row in per_user if row["relevant_count"] > 0]
    eligible_count = len(eligible)
    
    
    # 2. 诊断统计覆盖全部查询，不只看eligible。
    result = {
        "queries": query_count,
        "eligible_users": eligible_count,
        "excluded_users": query_count - eligible_count,
        "cold_users": sum(1 for row in per_user if row["cold_user"]),
        "unavailable_positive_count": sum(
            row["unavailable_positive_count"] for row in per_user
        ),
        # 候选均值的分母是全部查询数；空输入才返回None。
        "mean_candidate_count":(
            sum(row["candidate_count"] for row in per_user) / query_count
            if query_count > 0 
            else None
        ),
    }
    
    
    # 3. 根据传入的K动态生成键，既支持默认10/20，也支持测试里的2。
    for k in ks:
        for metric in ("recall", "ndcg"):
            key = f"{metric}@{k}"
            # 每位合格用户权重相同，零命中产生的0也必须参与平均。
            # 无合格用户时返回None，不写成0、NaN，也不做除零运算。
            result[key] = (
                sum(row[key] for row in eligible) / eligible_count
                if eligible_count > 0
                else None
            )
            
    return result

def evaluate(model, split: TimeSplit, threshold: float) -> tuple[dict, list[dict]]:
    """工程编排：调用你的查询函数和Day01指标。"""
    from .metrics import ndcg_at_k, recall_at_k

    per_user = []
    for query in build_queries(split, threshold):
        context = query.context
        ids = [hit.movie_id for hit in model.recall(context, 20, context.as_of)]
        row = {
            "user_id": context.dataset_user_id,
            "relevant_count": len(query.relevant),
            "candidate_count": query.candidate_count,
            "unavailable_positive_count": query.unavailable_positive_count,
            "cold_user": query.cold_user,
        }
        for k in (10, 20):
            row[f"recall@{k}"] = recall_at_k(ids, query.relevant, k)
            row[f"ndcg@{k}"] = ndcg_at_k(ids, query.relevant, k)
        per_user.append(row)
    return summarize(per_user), per_user
