"""固定手算RRF；调用学习函数，不附参考实现。"""

import sys

from moviereclab.recsys.contracts import RecallHit
from moviereclab.recsys.pipeline import fuse_rrf


def main():
    routes = {'popularity': [RecallHit(10, 'popularity', 100., 1),
                             RecallHit(20, 'popularity', 2., 2)],
              'itemcf': [RecallHit(20, 'itemcf', .1, 1)],
              'mf': [RecallHit(30, 'mf', -3., 1)]}
    try:
        for candidate in fuse_rrf(routes):
            print(candidate)
        print('手算预期：20第一，RRF=1/62+1/61；10与30同分，ID10在前。')
        return 0
    except NotImplementedError as exc:
        print(f'未完成：{exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
