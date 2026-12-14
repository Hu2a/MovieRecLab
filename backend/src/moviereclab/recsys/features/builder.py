"""Day05练习3—5：特征计算留白；工程壳确保时间与模型版本固定。"""

import pandas as pd

from ..contracts import UserContext
from ..pipeline import ROUTES, Candidate
from .schema import FEATURE_VERSION, validate_features


def fit_item_stats(a: pd.DataFrame, positive_threshold: float = 4.) -> dict[int, dict]:
    """练习3：I_A每部电影 -> {rating_count: int, positive_rate: float}。

    同(user,movie)先按(time,source_row)取最新；count为最新状态人数，
    rate=(达到阈值人数+1)/(count+2)。零正反馈电影也保留。不改输入，空A={}。
    """
    # TODO：只从传入A统计，先最新状态再正反馈，不能统计B标签。
    if a.empty:
        return {}
    
    # 1. 每个用户电影只贡献一个最新状态；sort/drop_duplicates返回新表。
    latest = a.sort_values(["event_time_utc", "source_row"]).drop_duplicates(["user_raw_id", "movie_raw_id"], keep="last")
    
    # 2. 先按全部最新状态分组，因此零正反馈电影不会丢失。
    result = {}
    for movie_id, group in latest.groupby("movie_raw_id", sort = True):
        count = len(group)
        positives = int((group.rating >= positive_threshold).sum())
        result[int(movie_id)] = {"rating_count": int(count), "positive_rate": float((positives + 1) / (count + 2))}
    
    return result
                        


def build_user_profile(history: pd.DataFrame, movies: pd.DataFrame, as_of: int,
                       positive_threshold: float = 4.) -> dict:
    """练习4：返回positive_count、recent_length、genre_vector(tuple len(GENRES))。

    严格<as_of再取最新状态，再筛正反馈。positive_count统计全部最新正状态，
    recent_length=min(100,positive_count)。按时间降序/source_row降序/ID升序取最近100；
    对每部种子已知类型multi-hot求和后L2归一化（不加评分权重），空向量全0。
    未知类型忽略；small的Children统一映射为Children's；(no genres listed)无类型。
    不改输入，边界/未来事件不得撤销当前正反馈。
    """
    # TODO：时间截断 -> 最新状态 -> 正例 -> 最近100 -> 类型累计与L2归一化。
    import numpy as np

    from .schema import GENRES
    
    # 1. 必须先截时间：未来低分无权撤销当前可见的喜欢。
    visible = history.loc[history.event_time_utc < as_of]
    latest = visible.sort_values(["event_time_utc", "source_row"]).drop_duplicates(["user_raw_id", "movie_raw_id"], keep="last")
    positive = latest.loc[latest.rating >= positive_threshold]
    recent = positive.sort_values(["event_time_utc", "source_row", "movie_raw_id"], ascending=[False, False, True]).head(100)
    
    # 2. 固定列位置，不能按本次画像碰巧出现的类型动态建列。
    positions = {genre: index for index, genre in enumerate(GENRES)}
    metadata = movies.set_index("movie_raw_id")["genres"].to_dict()
    vector = np.zeros(len(GENRES), dtype = np.float64)
    for movie_id in recent.movie_raw_id:
        raw = metadata.get(int(movie_id), "")
        tokens = raw.split("|") if isinstance(raw, str) else []
        # 每部电影先变为multi-hot集合，重复类型只能贡献一次。
        genres = {"Children's" if token == "Children" else token for token in tokens}
        for genre in genres:
            if genre in positions:
                vector[positions[genre]] += history.attrs.get('online_seed_weights', {}).get(int(movie_id), 1.)
        
    # 3. L2范数非零才除；空画像/未知类型始终是全零向量。
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector /= norm
    return{
        "positive_count": int(len(positive)),  # 全部最新正电影数量。
        "recent_length": int(len(recent)),    # 参与类型画像，最多100。
        "genre_vector": tuple(float(value) for value in vector),
    }


class FeatureBuilder:
    def __init__(self, a, movies, routes, t_a, model_version, positive_threshold=4.):
        if set(routes) != set(ROUTES) or not model_version:
            raise ValueError("FeatureBuilder requires three frozen model versions")
        if not a.empty and (a.event_time_utc >= t_a).any():
            raise ValueError("Feature statistics must use A strictly before tA")
        self.movies = movies.copy()
        self.item_ids = set(int(m) for m in a.movie_raw_id)
        self.item_stats = fit_item_stats(a, positive_threshold)
        self.routes, self.t_a = routes, t_a
        self.model_version = model_version
        self.positive_threshold = positive_threshold

    def transform(self, context: UserContext, candidates: list[Candidate],
                  feature_version=FEATURE_VERSION, model_version=None) -> pd.DataFrame:
        if feature_version != FEATURE_VERSION or model_version != self.model_version:
            raise ValueError("Feature/model version mismatch")
        if context.as_of < self.t_a:
            raise ValueError("Feature request predates frozen A models")
        # 同一个实现用于B离线和后续在线；禁止另写一份线上特征公式。
        frame = self._transform(context, candidates)
        validate_features(frame)
        if len(frame) != len(candidates):
            raise ValueError("Feature rows must match candidate order")
        return frame

    def _transform(self, context: UserContext, candidates: list[Candidate]) -> pd.DataFrame:
        """练习5：按候选输入顺序返回 FEATURE_COLUMNS 的 float32 DataFrame。

        用户特征复用build_user_profile；电影热度从self.item_stats，年份解析title末尾
        (YYYY)，缺年用0+missing。genre_*为固定GENRES的multi-hot；用户向量与电影
        类型余弦，空任一向量得0，genre_missing只表示候选无已知类型。
        itemcf_score/mf_score应从冻结模型对当前画像的全候选打分取得：每用户各算一次，
        而非每电影重新计算；即使不在TopN仍保留有效分数（0分不是缺失）。
        ItemCF无贡献视为合法0；MF未知且无有效种子才missing=1、score=0。
        source_mask为popularity=1/itemcf=2/mf=4的按位或，fallback不占位。
        ranks仅用Candidate.source_ranks，缺席=0+missing=1；mf_missing表示MF分数
        缺失，不代表TopN缺席，mf rank缺席可由mf_rank=0识别。
        itemcf_missing表示ItemCF路TopN缺席；source_count不含fallback；fallback显式标记。
        user_cold=原始用户不在MF训练映射；item_unknown=候选不在I_A；未知项统计0、
        两个分数missing=1。无候选也返回固定列float32空表。不修改context/候选/模型。
        """
        # TODO：一次构造用户画像、ItemCF全分数和MF全分数，用原始ID映射查值。
        # TODO：结合A统计、metadata、Candidate来源，显式编码缺失、固定列序/float32。
        # 提示：ItemCF select_seeds/score_history；MF score_all与model.items映射可复用。
        # FEATURE_COLUMNS/GENRES为schema常量，不要按本批次观察到的类型动态建列。
        import re

        import numpy as np

        from ..recall.itemcf import score_history, select_seeds
        from ..recall.mf import score_all
        from .schema import FEATURE_COLUMNS, GENRES
        
        # 1. 空候选也要维持列顺序和dtype；不启动无意义的全库推理。
        if not candidates:
            return pd.DataFrame(columns=FEATURE_COLUMNS, dtype=np.float32)
        
        profile = build_user_profile(context.history, self.movies, context.as_of, self.positive_threshold)
        user_genres = np.asarray(profile["genre_vector"], dtype = np.float64)
        user_norm = float(np.linalg.norm(user_genres))
        
        # 2. ItemCF不通过recall(..., TopN)取分，否则未召回电影的有效贡献会被截掉。与冻结ItemCF本身使用相同阈值、最近历史预算和邻居版本。
        itemcf = self.routes["itemcf"]
        cf_seeds = select_seeds(context.history, context.as_of, itemcf.positive_threshold, itemcf.history_limit)
        cf_scores = score_history(cf_seeds, itemcf.neighbors)
        
        # 3. MF也直接算一次全库分数。这里的item索引来自MF包，绝不是原始ID。MFRecall现有约定：未知用户只用最近100正种子中可映射物品的向量均值。
        mf = self.routes["mf"]
        mf_seeds = select_seeds(context.history, context.as_of, mf.positive_threshold)
        history_indices = [mf.items[seed.movie_id] for seed in mf_seeds if seed.movie_id in mf.items]
        user_index = mf.users.get(context.dataset_user_id)
        if context.history.attrs.get('online_seed_weights'):
            history_weights = [seed.weight for seed in mf_seeds if seed.movie_id in mf.items]
            values = score_all(mf.model, user_index, history_indices, history_weights)
        else:
            values = score_all(mf.model, user_index, history_indices)
        mf_scores = None
        if values is not None:
            mf_scores = values.detach().cpu().numpy()
            if mf_scores.shape != (len(mf.item_ids),) or not np.isfinite(mf_scores).all():
                raise ValueError("Invalid MF full-catalog scores")
        # 索引0是合法已知用户；必须判断None，不能写not user_index。
        user_cold = int(user_index is None)
        
        # 4. metadata只做每次transform的一次字典索引，候选循环里不反复扫描整表。
        metadata = {int(row.movie_raw_id): row for row in self.movies.itertuples(index=False)}
        positions = {genre: index for index, genre in enumerate(GENRES)}
        source_bits = {"popularity": 1, "itemcf": 2, "mf": 4}
        rows = []
        for candidate in candidates:
            mid = int(candidate.movie_id)
            known_item = mid in self.item_ids
            stats = self.item_stats.get(mid, {}) if known_item else {}
            movie = metadata.get(mid)

            # 电影multi-hot也必须和练习4采用同样的Children别名与未知类型规则。
            raw_genres = getattr(movie, "genres", "")
            tokens = raw_genres.split("|") if isinstance(raw_genres, str) else []
            genres = {"Children's" if token == "Children" else token for token in tokens}
            item_genres = np.zeros(len(GENRES), dtype=np.float64)
            for genre in genres:
                if genre in positions:
                    item_genres[positions[genre]] = 1.
            item_norm = float(np.linalg.norm(item_genres))
            genre_cosine = (
                float(np.dot(user_genres, item_genres) / (user_norm * item_norm))
                if user_norm > 0 and item_norm > 0 else 0.
            )

            # 只解析末尾括号年份，不能把电影名中间的四位数字当发行年。
            title = getattr(movie, "title", "")
            match = re.search(r"\((\d{4})\)\s*$", title) if isinstance(title, str) else None
            year = int(match.group(1)) if match else 0

            # 5. rank的“缺席”和原分的“不可计算”是两个问题。
            ranks = candidate.source_ranks
            popularity_rank = int(ranks.get("popularity", 0))
            itemcf_rank = int(ranks.get("itemcf", 0))
            mf_rank = int(ranks.get("mf", 0))
            cf_value = cf_scores.get(mid) if known_item else None
            # I_A内无贡献是合法0分，不以是否有贡献决定TopN缺席标记。
            itemcf_score = float(cf_value.score) if cf_value is not None else 0.
            mf_index = mf.items.get(mid)
            has_mf_score = known_item and mf_scores is not None and mf_index is not None
            mf_score = float(mf_scores[mf_index]) if has_mf_score else 0.

            # fallback是额外来源，不计入正常三路来源数量或位掩码。
            normal_sources = set(candidate.sources) & set(source_bits)
            source_mask = 0
            for source in normal_sources:
                source_mask |= source_bits[source]

            # 6. 先用有含义的键装一行，再按FEATURE_COLUMNS投影；不依赖字典插入顺序。
            row = {
                "user_positive_count": profile["positive_count"],
                "recent_history_length": profile["recent_length"],
                "item_rating_count": stats.get("rating_count", 0),
                "item_positive_rate": stats.get("positive_rate", 0.),
                "item_year": year,
                "item_year_missing": int(match is None),
                "genre_cosine": genre_cosine,
                "genre_missing": int(item_norm == 0),
                "itemcf_score": itemcf_score,
                "itemcf_missing": int(not known_item or itemcf_rank == 0),
                "mf_score": mf_score,
                "mf_missing": int(not has_mf_score),
                "rrf_score": candidate.rrf_score,
                "source_count": len(normal_sources),
                "source_mask": source_mask,
                "popularity_rank": popularity_rank,
                "popularity_missing": int(popularity_rank == 0),
                "itemcf_rank": itemcf_rank,
                "mf_rank": mf_rank,
                "fallback": int(candidate.fallback),
                "user_cold": user_cold,
                "item_unknown": int(not known_item),
            }
            row.update({f"genre_{genre}": float(item_genres[index])
                        for index, genre in enumerate(GENRES)})
            rows.append([row[column] for column in FEATURE_COLUMNS])

        # 标签、权重、用户ID和电影ID都不混进矩阵，它们在samples.csv中独立对齐。
        return pd.DataFrame(rows, columns=FEATURE_COLUMNS, dtype=np.float32)
        