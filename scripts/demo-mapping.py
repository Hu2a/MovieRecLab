"""Exercise 3: inspect mappings on a synthetic, explicitly supplied A window.

From backend: uv run --locked python ../scripts/demo-mapping.py
This does not split real data or save a production mapping.
"""

import pandas as pd

from moviereclab.recsys.data.mapping import build_mappings, encode_ids


def main() -> int:
    # 只准备本练习需要的两列；明确把这张合成表作为 A 窗口。
    # 它不是从真实 MovieLens 切出来的 A，也不是完整评分表。
    a = pd.DataFrame({
        "user_raw_id": [9, 1, 9, 1],
        "movie_raw_id": [42, 10, 42, 30],
    })
    try:
        mapping = build_mappings(a)
        print("A (synthetic):")
        print(a.to_string(index=False))
        print("user_to_index:", mapping.user_to_index)
        print("movie_to_index:", mapping.movie_to_index)
        print("unknown_index:", mapping.unknown_index)
        print("mapping_hash:", mapping.mapping_hash)

        # 99 在 A 中没有出现；这里只查字典，不能把它加进字典。
        requested = [42, 99, 10, 42]
        indices, missing = encode_ids(requested, mapping.movie_to_index)
        print("requested movies:", requested)
        print("indices:", indices)
        print("missing:", missing)

        # 同一批 A 记录反过来排列，映射及指纹都应该相同。
        reversed_mapping = build_mappings(a.iloc[::-1])
        print("row-order stable:", mapping == reversed_mapping)
        print("99 added to mapping:", 99 in mapping.movie_to_index)

        # 空 A 也合法；没有已知实体时，任意查询均为未知。
        empty_mapping = build_mappings(a.iloc[:0])
        print("empty A users:", empty_mapping.user_to_index)
        print("empty A movies:", empty_mapping.movie_to_index)
        print("empty A query:", encode_ids([42], empty_mapping.movie_to_index))
        return 0
    except NotImplementedError as exc:
        print(f"未完成：{exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
