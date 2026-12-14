"""Day07独立手算演示；TODO退出2，算法无需启动API或数据库。"""

import sys

from moviereclab.recsys.evaluation.diversity import genre_coverage_at_k, ild_at_k
from moviereclab.recsys.pipeline import Candidate
from moviereclab.recsys.rerank.mmr import apply_mmr


def main():
    candidates = [Candidate(mid, ('mf',), {'mf': 1.}, {'mf': rank}, .01)
                  for rank, mid in enumerate((10, 20, 30), 1)]
    vectors = {10: [1, 0], 20: [1, 0], 30: [0, 1]}
    for value in (1., .8, .5, .2):
        selected, trace, _ = apply_mmr(candidates, vectors, 2, value)
        ids = [c.movie_id for c in selected]
        print({'lambda': value, 'ids': ids, 'ild@2': ild_at_k(ids, vectors, 2),
            'genre_coverage@2': genre_coverage_at_k(ids, vectors, 2),
            'steps': trace['candidates']})
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except NotImplementedError as exc:
        print(f'未完成：{exc}', file=sys.stderr)
        raise SystemExit(2) from None
