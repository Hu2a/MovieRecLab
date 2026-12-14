"""Day08合成手算演示；无数据库、HTTP或真实数据。未完成退出2。"""

import json

import pandas as pd

from moviereclab.db.models import MovieState
from moviereclab.recsys.contracts import RATING_COLUMNS
from moviereclab.recsys.recall.itemcf import select_seeds
from moviereclab.recsys.recall.popularity import build_seen
from moviereclab.services.profile import (
    compare_lists,
    effective_weight,
    merge_history,
    reduce_state,
)


def main():
    try:
        state = reduce_state(MovieState(True, True, 5.), 'favorite', False)
        assert effective_weight(state) == 2.
        history = merge_history(pd.DataFrame(columns=RATING_COLUMNS), [
            {'movie_raw_id': 10, 'state': MovieState(False, True), 'updated_at': 99}],
            100, 'ml-1m', None)
        assert select_seeds(history, 100)[0].weight == 1.5
        assert build_seen(history, 100) == {10}
        diff = compare_lists([10, 11], [11, 12])
        assert diff['added'] == [12] and diff['removed'] == [10]
    except NotImplementedError as exc:
        print(json.dumps({'status': 'learning_incomplete', 'message': str(exc)}))
        return 2
    print(json.dumps({'status': 'synthetic_passed', 'diff': diff}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
