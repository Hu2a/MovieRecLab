"""Day08 学习核心。SQL/HTTP在外层；答案仅放私人手把手教程。"""

import math
from dataclasses import replace  # noqa: F401 -- 练习2及私人答案使用

import pandas as pd

from ..db.models import MovieState
from ..recsys.contracts import RATING_COLUMNS  # noqa: F401 -- 练习3及私人答案使用


def validate_action(kind, value):
    if kind not in {'like', 'favorite', 'rating', 'click'}:
        raise ValueError('Unknown interaction kind')
    if kind in {'like', 'favorite'} and type(value) is not bool:
        raise ValueError('Like/favorite requires a boolean')
    if kind == 'click' and value is not None:
        raise ValueError('Click value must be null')
    if kind == 'rating' and value is not None:
        if (type(value) not in {int, float} or not math.isfinite(value)
                or not .5 <= value <= 5 or value * 2 != int(value * 2)):
            raise ValueError('Rating requires half stars from 0.5 to 5 or null')


def effective_weight(state: MovieState, base_rating: float | None = None) -> float:
    """练习1：网站rating优先，否则继承底层评分；<=2压制所有正状态。

    4/5分权重1/2，3及3.5为0；点赞1、收藏1.5，与评分取max不求和。
    rating>=4时权重rating-3（兼容4.5分）；无信号0。不修改输入。
    外层已校验状态；base_rating为历史最新评分或None。
    """
    # TODO：先确定有效评分；先处理低分优先，再合并三种正权重。
    rating = state.rating if state.rating is not None else base_rating
    if rating is not None and rating <= 2:
        return 0.
    rating_weight = float(rating - 3.) if rating is not None and rating >= 4 else 0.
    return max(rating_weight, 1. if state.liked else 0., 1.5 if state.favorited else 0.)

def reduce_state(state: MovieState, kind: str, value) -> MovieState:
    """练习2：绝对设置单个字段；取消只清该字段；click返回原状态。

    必须调用validate_action；不可原地修改、toggle或清除其他字段。
    重复设置产生值相等的状态；工程层负责判断是否递增version。
    """
    # TODO：校验；kind映射到字段；replace创建新状态。click不改变画像。
    # 提示：文件顶部已导入dataclasses.replace，练习完成后使用。
    validate_action(kind, value)
    if kind == 'click':
        return state
    field = {'like': 'liked', 'favorite': 'favorited', 'rating': 'rating'}[kind]
    return replace(state, **{field: value})



def merge_history(base: pd.DataFrame, overlays: list[dict], as_of: int,
                  dataset_id: str, user_id: int | None) -> pd.DataFrame:
    """练习3：返回仅用于在线推理的RATING_COLUMNS新表，不写ml_ratings。

    base先严格<as_of，再按(time,source_row)取每电影最新评分。
    overlays已按原始movie_raw_id唯一，含state:MovieState与updated_at。
    空网站状态跳过，恢复base。活跃状态继承/覆盖base评分并调用练习1。
    用rating=3+weight编码正权重，weight=0时rating=3，兼容旧seen/种子接口。
    这不是新MovieLens评分；3也只代表seen且无正权重。网站点击不在overlays。
    活跃网站行替换该电影base行，event_time_utc=updated_at（必须<as_of），
    source_row从base最大值+1按movie_raw_id升序编号；user_raw_id统一user_id或0。
    非活跃状态不改base时间；最后按(time,source_row)排序并重置index。
    不能改变输入、读取D、把account_id当ML用户ID、把网站状态写入离线训练。
    """
    # TODO：截点后取base最新状态；建立按原始ID索引的独立行字典。
    # TODO：按ID遍历覆盖层；跳过全空，检查updated_at，继承底层评分算weight。
    # TODO：生成在线偏好代理行；固定列序、稳定排序；空表也保留规范列。
    visible = base.loc[base.event_time_utc < as_of]
    latest = visible.sort_values(['event_time_utc', 'source_row']).drop_duplicates(['movie_raw_id'], keep = 'last')
    
    rows = {int(r['movie_raw_id']): dict(r) for r in latest.to_dict('records')}
    next_row = int(visible.source_row.max()) + 1 if not visible.empty else 1
    for overlay in sorted(overlays, key=lambda r: r['movie_raw_id']):
        mid, state = overlay['movie_raw_id'], overlay['state']
        if state == MovieState():
            continue
        ts = overlay['updated_at']
        if ts >= as_of:
            raise ValueError('Website state must precede the as_of timestamp')
        inherited = rows[mid]['rating'] if mid in rows else None
        weight = effective_weight(state, inherited)
        
        rows[mid] = {'dataset_id': dataset_id,
                     'user_raw_id': user_id if user_id is not None else 0,
                     'movie_raw_id': mid, 'rating': 3. + weight,
                     'event_time_utc': ts, 'source_row': next_row}
        next_row += 1
    result = pd.DataFrame(list(rows.values()), columns = RATING_COLUMNS)
    if not result.empty:
        result['user_raw_id'] = user_id if user_id is not None else 0
    return result.sort_values(['event_time_utc', 'source_row']).reset_index(drop = True)

    

def compare_lists(before: list[int], after: list[int]) -> dict:
    """练习4：唯一原始ID列表；added按after、removed按before、kept按after。

    changed比较完整顺序，重排也算变化；同列表changed=False。
    拒绝重复、bool、非正Python int。不修改输入；空列表有效。
    """
    # TODO：先校验两个列表；集合判断身份，原列表保持次序；区分换序与换片。
    for values in (before, after):
        if any(type(mid) is not int or mid <= 0 for mid in values):
            raise ValueError('Lists must contain raw integer IDs')
        if len(values) != len(set(values)):
            raise ValueError('Duplicates raw IDa')
    old, new = set(before), set(after)
    
    return {'added': [mid for mid in after if mid not in old],
            'removed': [mid for mid in before if mid not in new],
            'kept': [mid for mid in after if mid in old],
            'changed': before != after}
