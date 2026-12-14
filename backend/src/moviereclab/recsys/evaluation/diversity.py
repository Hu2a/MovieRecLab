"""Day07练习4。类型缺失约定沿用MMR，不将类型多样性解释为满意度。"""

from ..rerank.mmr import (
    genre_cosine,  # noqa: F401 -- 练习4a实现时使用
    validate_ids,
    validate_request,
    validate_vectors,
)


def validate_list(movie_ids, vectors, k):
    validate_request(k, 1.)
    ids = list(movie_ids)
    validate_ids(ids)
    arrays = validate_vectors(vectors)
    if not set(ids) <= arrays.keys():
        raise ValueError('Movie missing from genre catalog')
    return ids[:k], arrays


def ild_at_k(movie_ids, vectors, k=20):
    """练习4a：实际前K项无序电影对的mean(1-cosine)。少于2项返回None。

    校验已给出；全零类型与任何电影cosine=0，仍纳入对数分母，另报缺失数。
    相同ID拒绝，不能去重后偷偷更改分母；返回float或None，不能NaN。
    """
    ids, arrays = validate_list(movie_ids, vectors, k)
    # TODO：遍历i<j；使用genre_cosine；总距离除以n*(n-1)/2。
    count = len(ids)
    if count < 2:
        return None
    total = 0
    for index, left in enumerate(ids):
        for right in ids[index + 1:]:
            total += 1. - genre_cosine(arrays[left], arrays[right])
    return float(total / (count * (count - 1) / 2))

            
    


def genre_coverage_at_k(movie_ids, vectors, k=20):
    """练习4b：前K项出现的类型数 / 当前I_A目录出现的类型总数。

    vectors必须由调用方限制为I_A，不是整张movies目录或每个用户候选。
    分母为0返回None；分母>0而推荐为空返回0。不是物品Coverage@K。
    """
    ids, arrays = validate_list(movie_ids, vectors, k)
    # TODO：分别累计目录类型并集和TopK类型并集，按固定全局分母计算。
    catalog_genres = {index for vector in arrays.values() for index, value in enumerate(vector) if value != 0}
    
    if not catalog_genres:
        return None
    selected_genres = {index for mid in ids for index, value in enumerate(arrays[mid]) if value != 0}
    
    return float(len(selected_genres) / len(catalog_genres))
