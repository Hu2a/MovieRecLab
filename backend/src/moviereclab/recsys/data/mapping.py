"""Exercise 3: mappings fitted on A only, with explicit UNK."""

import hashlib
import json
from collections.abc import Iterable

import pandas as pd

from ..contracts import IdMappings


def build_mappings(a_ratings: pd.DataFrame) -> IdMappings:
    """TODO: sorted unique raw IDs -> indices 1..N. Reserve 0 for UNK.
    Hash canonical UTF-8 JSON {"users":[sorted IDs],"movies":[sorted IDs]},
    using separators=(',', ':') and SHA256. Row order must not change mappings/hash.
    No B/C/D entities may be used. Empty A maps are valid.
    """
    
    """输入已经划分好的 A；返回用户字典、电影字典和映射指纹。"""
    # 调用者负责只传 A；函数本身无法判断有没有误传 B/C/D。
    # unique() 去掉重复ID，不会删除或修改原始评分表中的记录。
    # int() 把 pandas/NumPy 的整数转换为 Python 整数，方便 JSON 序列化。
    # sorted() 按整数大小排序，让映射不受输入行顺序影响。
    user_ids = sorted(int(value) for value in a_ratings["user_raw_id"].unique())
    movie_ids = sorted(int(value) for value in a_ratings["movie_raw_id"].unique())
    
    # enumerate(..., start=1) 生成 (1, 第一个ID)、(2, 第二个ID)……
    # 字典的键是原始ID，值是内部索引；索引0留给未知实体。
    user_to_index = {
        raw_id: index for index,raw_id in enumerate(user_ids, start = 1)
    }
    movie_to_index = {
        raw_id: index for index,raw_id in enumerate(movie_ids, start = 1)
    }
    
    # 这是映射的“内容指纹”，用于核对模型和映射版本是否匹配。
    # 严格遵循函数契约：users在前、movies在后，列表已排序。
    # separators 去掉 JSON 默认的额外空格，确保相同内容得到相同字节。
    # 不要擅自加 sort_keys=True，它会改变本项目约定的键顺序。
    
    canonical_json = json.dumps(
        {"users": user_ids, "movies": movie_ids},
        separators=(",",":"),
    )
    mapping_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    
    # IdMappings 是 contracts.py 中已经定义好的数据类。
    # 返回数据，由调用方决定是否显示、存文件或交给模型使用。
    return IdMappings(
        user_to_index=user_to_index,
        movie_to_index=movie_to_index,
        mapping_hash=mapping_hash,
        unknown_index = 0,
    )   
    
     
    
    
def encode_ids(raw_ids: Iterable[int], mapping: dict[int, int]) -> tuple[list[int], list[bool]]:
    """TODO: return aligned indices and missing flags; unknown -> (0, True)."""
    
    """按输入顺序查字典；未知 ID 返回索引0和 missing=True。"""
    indices = []
    missing = []
    
    # 逐个处理，既支持列表，也支持只能遍历一次的生成器
    for raw_id in raw_ids:
        if raw_id in mapping:
            indices.append(mapping[raw_id])
            missing.append(False)
        else:
            indices.append(0)
            missing.append(True)
    
    return indices, missing
            
