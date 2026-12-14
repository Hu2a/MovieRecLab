"""Day06 练习4：LightGBM二分类连接，不使用pickle。"""

from dataclasses import dataclass

from .features import FINE_COLUMNS, validate_rank_features, validate_supervision


@dataclass
class FineLGBM:
    booster: object

    def __post_init__(self):
        if (self.booster.num_feature() != len(FINE_COLUMNS)
                or self.booster.feature_name() != list(FINE_COLUMNS)
                or self.booster.params.get('objective') != 'binary'):
            raise ValueError('LightGBM feature/objective mismatch')

    @classmethod
    def fit(cls, frame, labels, weights, seed=42, **params):
        validate_rank_features(frame, 'fine')
        y, w = validate_supervision(frame, labels, weights)
        return cls._fit(frame, y, w, seed, params)

    @classmethod
    def _fit(cls, frame, labels, weights, seed, params):
        """练习4a：LGBMClassifier(objective='binary',random_state=seed,n_jobs=1,
        deterministic=True,force_col_wise=True,verbosity=-1,**params)。
        fit(frame,labels,sample_weight=weights)，返回cls(model.booster_)。
        Day06默认固定树数200；没有独立验证数据时不把训练集当eval_set早停。
        不标准化树特征，不额外class_weight/scale_pos_weight，不改标签和样本池。
        """
        # TODO：构造CPU二分类器，带sample_weight训练，返回原生Booster封装。
        import numpy as np
        from lightgbm import LGBMClassifier
        
        # 1. 保留DataFrame列名：Booster将保存这43个特征的名称与顺序。 不在这里做标准化，也不修改上游params字典。
        estimator = LGBMClassifier(
            objective = 'binary',
            random_state = seed,
            n_jobs = 1,
            deterministic = True,
            force_col_wise = True,
            verbosity = -1,
            **params,
        )
        
        # 2. 使用原样本权重。不额外叠加class_weight或scale_pos_weight。 params来自工程侧RankingSettings；不在本函数随机改负样本池。
        estimator.fit(frame, np.asarray(labels), sample_weight=np.asarray(weights, dtype = np.float64))
        
        # 3. 返回项目封装，不保存整个sklearn包装器。 cls的__post_init__会再验证binary objective和完整特征名。
        return cls(estimator.booster_)
    
    def score(self, frame):
        validate_rank_features(frame, 'fine')
        return self._score(frame)

    def _score(self, frame):
        """练习4b：Booster.predict的binary概率，float64 shape(n,)；空表直接空数组。
        raw_score=False，列序已由外壳验证，不重新fit，不把特征重要性当推荐理由。
        """
        # TODO：原生Booster概率预测；空表不调用LightGBM，检查形状与有限值。
        import numpy as np
        
        # 1. 空输入仍经过外层score的schema检查；不用启动库的空预测。
        if len(frame) == 0:
            return np.empty(0, dtype=np.float64)

        # 2. raw_score=False取得概率尺度，而不是加法树的原始margin。
        scores = np.asarray(self.booster.predict(frame, raw_score=False), dtype = np.float64)
        
        # 3. 不用ravel盲目压平来掩盖错误输出；二分类应天然是一维。
        if (scores.shape != (len(frame),)
                or not np.isfinite(scores).all()
                or (scores < 0).any()
                or (scores > 1).any()):
            raise ValueError('LightGBM scores must be finite probabilities with shape (N,)')
        return scores