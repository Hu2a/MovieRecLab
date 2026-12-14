"""练习4：全局时间切分，同一秒的事件进入同一个窗口。"""

import hashlib
import json
import math

import pandas as pd

from ..contracts import RATING_COLUMNS, TimeSplit


def split_by_time(
    ratings: pd.DataFrame, quantiles: tuple[float, float, float] = (0.6, 0.8, 0.9)
) -> TimeSplit:
    """TODO: sort timestamps; choose boundary at zero-based floor(q*N),
    capped at N-1. A:t<tA; B:tA<=t<tB; C:tB<=t<tC; D:t>=tC.
    Validate 0<q1<q2<q3<1. Empty input raises ValueError. Coincident boundaries
    may produce empty windows: report them, never split ties to force ratios.
    Preserve original source_row. Windows must not mutate input.
    split_id = SHA256 canonical JSON of {boundaries:[...], quantiles:[...],
    events:[sorted [dataset_id,user_raw_id,movie_raw_id,rating,event_time_utc,source_row]]}.
    Use UTF-8 JSON, ensure_ascii=False, separators=(',', ':'); normalize NumPy scalars.
    """
    
    # 返回四个独立窗口、三个边界时间和可复现的切分指纹。
    # 1. 先检查输入；空表没有可供选择的边界，不能回退为随机切分。
    if ratings.empty:
        raise ValueError("Cannot split empty ratings")
    
    # 转成Python float，避免JSON中出现NumPy标量。
    # 正确参数必须恰好有3个，严格递增，并且全部位于0与1之间。
    quantiles = tuple(float(q) for q in quantiles)
    if len(quantiles) != 3 or not 0 < quantiles[0] < quantiles[1] < quantiles[2] < 1:
        raise ValueError("Require 0 < q1 < q2 < q3 < 1")
    
    
    # 2. 创建按时间排序的新表，不原地修改ratings。
    # 同秒时按原始来源行号排序，使输出顺序明确；source_row本身保持原值。
    ordered = ratings.sort_values(
        ["event_time_utc", "source_row"], kind = "stable"
    )
    n = len(ordered)
    
    
    # 3. 先算零基位置，再取该位置的实际时间戳。
    # 例如N=10，q=0.6：位置为6，取到70秒。
    # min(..., n-1)确保位置不超过最后一行。
    positions = [min(math.floor(q * n), n - 1) for q in quantiles]
    boundaries = tuple(
        int(ordered["event_time_utc"].iloc[position])
        for position in positions
    )
    t_a, t_b, t_c = boundaries
    
    # 4. 按时间条件生成布尔掩码，等号归右侧窗口。
    # &表示“同时满足”，每个比较表达式分别用括号包住。
    times = ordered["event_time_utc"]
    masks = {
        "A": times < t_a,
        "B": (times >= t_a) & (times < t_b),
        "C": (times >= t_b) & (times < t_c),
        "D": times >= t_c
    }
    
    # .loc[mask]选出符合条件的行；.copy()让每个窗口拥有独立数据。
    # 同秒事件满足相同条件，自然不会被拆到两个窗口。
    # 边界重合时允许出现空窗，不删除记录，也不强行补齐比例。
    windows = {
        name: ordered.loc[mask].copy()
        for name,mask in masks.items()
    }
    
    
    # 5. 按固定六列提取全部事件，明确转换为Python基础类型。
    # itertuples(index=False, name=None)每次返回一行值，不包含DataFrame索引。
    # source_row是事件的一部分，仍保留原始来源行号。
    events = [       
        [str(dataset), int(user), int(movie), float(score), int(time), int(source)]
        for dataset, user, movie, score, time, source in ratings.loc[
            :, list(RATING_COLUMNS)
        ].itertuples(index = False, name = None)
    ]
    
    # 对事件列表排序，消除输入行顺序对哈希的影响。
    # 这里不使用set去重，重复事件仍然必须保留在指纹中。
    events.sort()
    
    # 6. 固定JSON键顺序和格式，再计算SHA256。
    # ensure_ascii=False保留非ASCII文本；separators去掉额外空格。
    canonical_json = json.dumps(
        {
            "boundaries": list(boundaries),
            "quantiles": list(quantiles),
            "events": events,
        },
        ensure_ascii = False,
        separators = (",",":"),
    )
    split_id = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    
    # TimeSplit是contracts.py中已有的数据类。
    # 函数返回数据；显示窗口大小、报告空窗和保存文件由调用方负责。
    return TimeSplit(
        windows = windows,
        boundaries = boundaries,
        split_id = split_id,
    )
    
       
