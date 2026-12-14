"""固定B标签演示；只调用学习函数，原始评分不写磁盘。"""

import sys

import pandas as pd

from moviereclab.recsys.contracts import RATING_COLUMNS
from moviereclab.recsys.data.ranking_samples import build_ranking_samples


def main():
    def frame(rows):
        return pd.DataFrame([['ml-1m', *row, i] for i, row in enumerate(rows, 1)],
                            columns=RATING_COLUMNS)
    a = frame([[1, 10, 5., 1], [2, 20, 4., 2], [2, 30, 2., 3], [2, 40, 4., 4]])
    b = frame([[1, 20, 5., 10], [1, 30, 1., 11]])
    try:
        print(build_ranking_samples(a, b).to_string(index=False))
        print('预期：20正例权重1，30显式负例权重1，40采样负例权重.25；10已见排除。')
        return 0
    except NotImplementedError as exc:
        print(f'未完成：{exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
