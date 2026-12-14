"""Exercise 5 runner. From backend: uv run --locked python ../scripts/demo-metrics.py.

Calls the learner's metrics on synthetic examples; does not train or evaluate a model.
"""

from moviereclab.recsys.evaluation.metrics import ndcg_at_k, recall_at_k


def main() -> int:
    examples = [
        ("hand calculation", [1, 2, 3], {1, 3}, 2),
        ("short list", [1], {1, 3}, 2),
        ("hit at rank 2", [2, 1], {1, 3}, 2),
        ("perfect order", [1, 3], {1, 3}, 2),
        ("no hits", [8, 9], {1, 3}, 2),
        ("empty recommendations", [], {1, 3}, 2),
        ("empty relevant set", [1], set(), 2),
    ]
    try:
        for label, recommended, relevant, k in examples:
            recall = recall_at_k(recommended, relevant, k)
            ndcg = ndcg_at_k(recommended, relevant, k)
            print(f"{label}: recommended={recommended}, relevant={sorted(relevant)}, k={k}")
            print(f"  Recall={recall}, NDCG={ndcg}")

        # 即使重复出现在Top-K之外，也应该拒绝；空真值不能掩盖错误输入。
        for metric in (recall_at_k, ndcg_at_k):
            for recommended, relevant, k in (([1, 2, 2], {1}, 1), ([1], set(), 0)):
                try:
                    metric(recommended, relevant, k)
                except ValueError as exc:
                    print(f"{metric.__name__}: rejected invalid input: {exc}")
                else:
                    print(f"ERROR: {metric.__name__} accepted invalid input")
                    return 1
        return 0
    except NotImplementedError as exc:
        print(f"未完成：{exc}；请先按教程保存 metrics.py。")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
