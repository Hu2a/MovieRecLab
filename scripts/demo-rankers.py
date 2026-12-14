"""Day06合成演示；未填写时退出2，不启动Web或访问真实数据。"""

import sys

import numpy as np
import pandas as pd

from moviereclab.recsys.features.schema import FEATURE_COLUMNS
from moviereclab.recsys.ranking.coarse_lr import CoarseLR
from moviereclab.recsys.ranking.features import select_features
from moviereclab.recsys.ranking.fine_lgbm import FineLGBM


def main():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(np.zeros((80, len(FEATURE_COLUMNS)), dtype=np.float32),
                         columns=FEATURE_COLUMNS)
    frame['genre_cosine'] = rng.random(80).astype(np.float32)
    y = (frame.genre_cosine > .5).astype(int).to_numpy()
    weights = np.ones(80)
    x = select_features(frame, 'coarse')
    lr = CoarseLR.fit(x, y, weights)
    fine_x = select_features(frame, 'fine', np.zeros(80))
    tree = FineLGBM.fit(fine_x, y, weights, n_estimators=20, min_child_samples=2)
    print('合成LR/树偏好分（非CTR）：', lr.score(x.iloc[:4]), tree.score(fine_x.iloc[:4]))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except NotImplementedError as exc:
        print(f'未完成：{exc}', file=sys.stderr)
        raise SystemExit(2) from None
