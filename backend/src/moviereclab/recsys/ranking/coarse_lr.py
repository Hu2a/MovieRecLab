"""Day06 练习2/3：库负责优化，学习者负责标准化、权重和fit/score连接。"""

from dataclasses import dataclass

import numpy as np

from .features import COARSE_COLUMNS, validate_rank_features, validate_supervision


@dataclass
class CoarseLR:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def __post_init__(self):
        n = len(COARSE_COLUMNS)
        if any(np.asarray(v).shape != (n,) for v in (self.mean, self.scale, self.coef)):
            raise ValueError('LR parameter dimensions mismatch')
        if not all(np.isfinite(v).all() for v in (self.mean, self.scale, self.coef)):
            raise ValueError('Nonfinite LR parameters')
        if (self.scale <= 0).any() or not np.isfinite(self.intercept):
            raise ValueError('Invalid LR scale/intercept')

    @classmethod
    def fit(cls, frame, labels, weights, seed=42, c=1., max_iter=500):
        validate_rank_features(frame, 'coarse')
        y, w = validate_supervision(frame, labels, weights)
        if not np.isfinite(c) or c <= 0 or type(max_iter) is not int or max_iter <= 0:
            raise ValueError('Invalid LR hyperparameters')
        return cls._fit(frame, y, w, seed, c, max_iter)

    @classmethod
    def _fit(cls, frame, labels, weights, seed, c, max_iter):
        """练习2：仅B训练frame拟合StandardScaler（不按标签或sample_weight拟合）。

        用transform后的矩阵训练LogisticRegression(C=c, solver='lbfgs',
        max_iter=max_iter, random_state=seed)，fit必须传sample_weight=weights。
        不加class_weight='balanced'；不fit C/D，不把Scaler.fit写在score。
        常数列scale为1。检测ConvergenceWarning并转ValueError，不能假称已收敛。
        提取scaler.mean_/scale_、model.coef_[0]/intercept_[0]构造cls。
        参数保存float64副本；不返回sklearn对象，不修改输入。
        """
        # TODO：B训练标准化 -> 带采样权重拟合LR -> 拷贝四组参数。
        import warnings

        import numpy as np
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        
        # 1. 转float64副本给训练库，不覆盖输入DataFrame。 外层fit已校验维度、列序、dtype、标签和权重。
        x = frame.to_numpy(dtype=np.float64, copy=True)
        y = np.asarray(labels)
        sample_weights = np.asarray(weights, dtype=np.float64)
        
        # 2. Scaler只拟合本次传入的B训练特征，不使用标签或样本权重。StandardScaler会为常数列保存scale=1，避免除零。
        scaler = StandardScaler()
        standardized = scaler.fit_transform(x)
        
        # 3. 库负责优化。这里不叠加class_weight，保留既有采样权重口径。
        estimator = LogisticRegression(C=c, solver='lbfgs', max_iter=max_iter, random_state=seed)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                estimator.fit(standardized, y, sample_weight=sample_weights)
        except ConvergenceWarning as exc:
            raise ValueError('LR did not converge, inspect data or max_iter') from exc
        
        # 4. 返回轻量数值封装；不保存pickle，不依赖完整sklearn对象推理。  二分类coef_形状(1,F)，intercept_形状(1,)，提取后对应练习3公式。
        return cls(
        mean=np.asarray(scaler.mean_, dtype=np.float64).copy(),
        scale=np.asarray(scaler.scale_, dtype=np.float64).copy(),
        coef=np.asarray(estimator.coef_[0], dtype=np.float64).copy(),
        intercept=float(estimator.intercept_[0]),
    )

    
    def score(self, frame):
        validate_rank_features(frame, 'coarse')
        return self._score(frame)

    def _score(self, frame):
        """练习3：z=((X-mean)/scale)@coef+intercept，返回稳定sigmoid(z)。

        可用scipy.special.expit。输出float64 ndarray shape(n,)，范围[0,1]且有限。
        空表返回shape(0,)；不得重新拟合或覆盖参数；概率仅为采样偏好分，不叫CTR。
        """
        # TODO：复用冻结mean/scale做transform，点积+bias，稳定sigmoid。
        import numpy as np
        from scipy.special import expit
        
        # 1. 空输入仍经过外层score的schema校验；这里返回正确的一维空数组。
        if len(frame) == 0:
            return np.empty(0, dtype=np.float64)
        
        # 2. 不fit任何对象。shape(N,F)与shape(F,)按列广播。
        x = frame.to_numpy(dtype=np.float64, copy=True)
        standardized = (x - self.mean) / self.scale
        logits = standardized @ self.coef + self.intercept
        
        # 3. expit内部处理极端logit，保持每个输入行对应一个输出分数。
        scores = np.asarray(expit(logits), dtype=np.float64)
        if (scores.shape != (len(frame),)
                or not np.isfinite(scores).all()
                or (scores < 0).any()
                or (scores > 1).any()):
            raise ValueError('LR scores must be finite probabilities with shape (N,)')
        return scores