"""Shared CLI/HTTP recommendation entry; no alternate filtering implementation."""

from dataclasses import asdict
from uuid import uuid4

from ..artifacts import run_directory, runtime_versions
from ..itemcf_store import load_itemcf
from ..model_store import load_model
from ..recsys.contracts import UserContext
from ..recsys.recall.itemcf import ItemCF
from ..recsys.recall.popularity import Popularity


class RecommendationService:
    def _context(self, user_id, account_id, profile_version):
        if account_id is not None:
            from .interactions import account_context
            return account_context(self.store, account_id)
        as_of = self.store.metadata()['as_of']
        return UserContext(None, user_id, self.store.history(user_id), as_of, profile_version)

    def __init__(self, store, config, prepared, model_run: str | None,
                 itemcf_model_run: str | None = None, mf_model_run: str | None = None,
                 ranking_model_run: str | None = None):
        self.mf_model_run = mf_model_run
        self.mf_model = None
        self.mf_error = None
        if mf_model_run:
            from ..mf_store import load_mf
            try:
                self.mf_model, _ = load_mf(run_directory(config.artifacts.root, mf_model_run)/'checkpoint',
                    {**prepared.identity, **runtime_versions(), "run_id": mf_model_run,
                     "dataset_id": config.dataset.name, "positive_threshold": config.positive_threshold})
                if set(self.mf_model.item_ids) != {int(k) for k in prepared.mapping['movie_to_index']}:
                    raise ValueError("MF candidate catalog differs from I_A")
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.mf_model = None
                self.mf_error = str(exc)
        self.store = store
        self.config = config
        self.prepared = prepared
        self.model = None
        self.model_error = None
        self.model_run = model_run
        self.itemcf_model_run = itemcf_model_run
        self.itemcf_model = None
        self.itemcf_error = None
        if model_run:
            try:
                self.model, _ = load_model(
                    run_directory(config.artifacts.root, model_run),
                    {**prepared.identity, **runtime_versions(), "run_id": model_run,
                     "dataset_id": config.dataset.name,
                     "positive_threshold": config.positive_threshold},
                )
                if set(self.model.counts) != {int(k) for k in prepared.mapping["movie_to_index"]}:
                    raise ValueError("Model candidate catalog differs from I_A")
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.model = None
                self.model_error = str(exc)
        if itemcf_model_run:
            try:
                self.itemcf_model, _ = load_itemcf(
                    run_directory(config.artifacts.root, itemcf_model_run),
                    {**prepared.identity, **runtime_versions(), "run_id": itemcf_model_run,
                     "dataset_id": config.dataset.name,
                     "positive_threshold": config.positive_threshold})
                if set(self.itemcf_model.neighbors) != {
                    int(k) for k in prepared.mapping["movie_to_index"]
                }:
                    raise ValueError("ItemCF candidate catalog differs from I_A")
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.itemcf_model = None
                self.itemcf_error = str(exc)

        self.ranking_model_run = ranking_model_run
        self.ranking_pipeline = None
        self.ranking_error = None
        if ranking_model_run:
            from ..day05 import load_routes
            from ..day06 import make_pipeline, ranking_identity
            from ..ranking_store import load_ranking
            try:
                runs = {'popularity': model_run, 'itemcf': itemcf_model_run, 'mf': mf_model_run}
                routes, lineage = load_routes(config, prepared, runs)
                coarse, fine, _ = load_ranking(run_directory(config.artifacts.root, ranking_model_run),
                    {**ranking_identity(config, prepared, runs, lineage),
                     'run_id': ranking_model_run, 'prepare_run': prepared.path.name})
                self.ranking_pipeline = make_pipeline(config, prepared, routes, runs, coarse, fine)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.ranking_error = str(exc)

    def recommend(self, user_id=None, k=20, genres=(), account_id=None, profile_version=0,
                  strategy="popularity", coarse_enabled=True, fine_enabled=True,
                  mmr_lambda=None):
        if strategy not in {"popularity", "itemcf", "mf", "fusion", "ranking", "mmr"}:
            raise ValueError("Unknown strategy")
        if type(k) is not int or not 1 <= k <= 50:
            raise ValueError("k must be between 1 and 50")
        if strategy == 'mmr':
            from ..recsys.rerank.mmr import validate_request
            value = self.config.mmr_lambda if mmr_lambda is None else mmr_lambda
            validate_request(k, value)
            return self._recommend_fusion(user_id, k, genres, account_id, profile_version,
                True, coarse_enabled, fine_enabled, mmr=True, mmr_lambda=value)
        if strategy in {"fusion", "ranking"}:
            return self._recommend_fusion(user_id, k, genres, account_id, profile_version,
                strategy == 'ranking', coarse_enabled, fine_enabled)
        model = self.model if strategy == "popularity" else self.itemcf_model
        model_error = self.model_error if strategy == "popularity" else self.itemcf_error
        model_run = self.model_run if strategy == "popularity" else self.itemcf_model_run
        if strategy == "mf":
            model, model_error, model_run = self.mf_model, self.mf_error, self.mf_model_run
        if model_error:
            raise ValueError("Model package incompatible or damaged; inspect server configuration")
        # Without a model, probe only learner completion on an empty synthetic A.
        # This may raise NotImplementedError, but never fabricates a recommendation.
        if model is None:
            if strategy == "mf":
                raise ValueError("No MF model selected; complete Day04 then train and pass --mf-model-run")
            algorithm = Popularity if strategy == "popularity" else ItemCF
            algorithm.fit(self.store.history(None), self.config)
            raise ValueError("No model selected; train then pass --model-run")
        if user_id is not None and not self.store.has_user(user_id):
            raise LookupError("Historical user does not exist")
        context = self._context(user_id, account_id, profile_version)
        as_of, profile_version, user_id = context.as_of, context.profile_version, context.dataset_user_id
        if genres:
            with self.store.connect() as db:
                permitted = {r["raw_id"] for r in db.execute("SELECT raw_id,genres FROM movies")
                             if all(g in r["genres"].split("|") for g in genres)}
            # Genre restriction is an engineering request constraint. seen/dedup/TopK
            # still go exclusively through the learner's recall implementation.
            if strategy == "popularity":
                model = Popularity({i: n for i, n in model.counts.items() if i in permitted},
                                   [i for i in model.ranked_ids if i in permitted])
            elif strategy == "mf":
                from ..recsys.recall.mf import MFRecall
                model = MFRecall(model.model, model.user_ids, model.item_ids,
                                 model.positive_threshold, permitted)
            else:
                model = ItemCF(model.neighbors, model.neighbor_limit, model.history_limit,
                               model.positive_threshold, permitted)
        hits = model.recall(context, k, as_of)
        with self.store.connect() as db:
            catalog = {r["raw_id"]: r for r in db.execute("SELECT * FROM movies")}
        items = []
        for hit in hits:
            if hit.movie_id not in catalog:
                raise ValueError("Model returned a movie missing from the database")
            items.append({**self.store.movie(catalog[hit.movie_id]), "sources": [hit.source],
                          "source_scores": {hit.source: hit.raw_score},
                          "source_ranks": {hit.source: hit.source_rank}, "fallback": False,
                          "raw_score": hit.raw_score, "source_rank": hit.source_rank,
                          "score_type": "positive_user_count" if strategy == "popularity"
                          else "mf_dot_product_plus_bias" if strategy == "mf" else "weighted_cosine_sum",
                          "evidence": [{**asdict(e),
                                        "seed_title": catalog[e.seed_movie_id]["title"]
                                        if e.seed_movie_id in catalog else None}
                                       for e in hit.evidence]})
        request_id = uuid4().hex
        return {"request_id": request_id, "trace_id": request_id, "items": items,
                "strategy": strategy, "fallback": "none", "source_report": None,
                "stages": [{"stage": "recall", "source": strategy,
                            "requested": k, "returned": len(items)}],
                "model_version": model_run, "profile_version": profile_version,
                "dataset_id": self.config.dataset.name, "as_of": as_of,
                "mode": "historical_demo" if user_id is not None else "cold_start",
                "shortfall_reason": ("no_positive_history_or_neighbors"
                                     if strategy == "itemcf" and not items
                                     else "insufficient_available_candidates")
                if len(items) < k else None}

    def _recommend_fusion(self, user_id, k, genres, account_id, profile_version,
                          ranking=False, coarse_enabled=True, fine_enabled=True,
                          mmr=False, mmr_lambda=.8):
        from ..recsys.pipeline import RecallPipeline

        if any((self.model_error, self.itemcf_error, self.mf_error)):
            raise ValueError("Fusion model package incompatible or damaged")
        if user_id is not None and not self.store.has_user(user_id):
            raise LookupError("Historical user does not exist")
        pipeline = RecallPipeline({'popularity': self.model, 'itemcf': self.itemcf_model,
            'mf': self.mf_model}, {int(m) for m in self.prepared.mapping['movie_to_index']},
            self.config.recall.limit, self.config.recall.fused_limit)
        context = self._context(user_id, account_id, profile_version)
        as_of, profile_version, user_id = context.as_of, context.profile_version, context.dataset_user_id
        with self.store.connect() as db:
            catalog = {r['raw_id']: r for r in db.execute('SELECT * FROM movies')}
        permitted = {mid for mid, row in catalog.items()
                     if all(g in row['genres'].split('|') for g in genres)}
        if ranking:
            if self.ranking_error or self.ranking_pipeline is None:
                raise ValueError('Ranking model unavailable; train and select --ranking-model-run')
            candidates, stages, report, rank_scores, score_type = self.ranking_pipeline.run(
                context, permitted, coarse_enabled, fine_enabled)
        else:
            candidates, stages, report, _ = pipeline.run(context, permitted)
            rank_scores, score_type = {}, 'rrf'
        rerank_details = {}
        if mmr:
            import pandas as pd

            from ..recsys.rerank.mmr import apply_mmr, genre_vectors
            # 关闭精排时仍用同一个80预算，不把200候选作为MMR消融对照。
            pool = candidates[:self.config.fine_limit]
            if not fine_enabled:
                stages.append({'stage': 'rerank_pool', 'source': 'coarse',
                    'requested': self.config.fine_limit, 'input_count': len(candidates),
                    'returned': len(pool)})
            vectors = genre_vectors(pd.DataFrame([
                {'movie_raw_id': mid, 'genres': row['genres']} for mid, row in catalog.items()
                if mid in pipeline.item_ids]))
            candidates, stage, rerank_details = apply_mmr(pool, vectors, k, mmr_lambda)
            stages.append(stage)
            score_type = 'mmr_objective'
        items = []
        for rank, candidate in enumerate(candidates[:k], 1):
            if candidate.movie_id not in catalog:
                raise ValueError("Fusion returned a movie missing from database")
            items.append({**self.store.movie(catalog[candidate.movie_id]),
                'sources': list(candidate.sources), 'source_scores': candidate.source_scores,
                'source_ranks': candidate.source_ranks, 'fallback': candidate.fallback,
                'raw_score': (rerank_details[candidate.movie_id]['mmr_score'] if mmr else
                    rank_scores[candidate.movie_id]['fine' if fine_enabled else 'coarse']
                    if ranking else candidate.rrf_score),
                'source_rank': rank, 'score_type': score_type,
                'ranking_scores': rank_scores.get(candidate.movie_id, {}),
                **({'rerank': rerank_details[candidate.movie_id]} if mmr else {}),
                'rrf_score': candidate.rrf_score,
                'evidence': [{**asdict(e), 'seed_title': catalog[e.seed_movie_id]['title']
                    if e.seed_movie_id in catalog else None} for e in candidate.evidence]})
        strategy = 'mmr' if mmr else 'ranking' if ranking else 'fusion'
        stages.append({'stage': 'topk', 'source': strategy, 'requested': k, 'returned': len(items)})
        request_id = uuid4().hex
        versions = {'popularity': self.model_run, 'itemcf': self.itemcf_model_run, 'mf': self.mf_model_run}
        return {'request_id': request_id, 'trace_id': request_id, 'items': items,
            'strategy': strategy, **({'mmr_lambda': mmr_lambda} if mmr else {}),
            'fallback': 'popularity' if report['fallback_count'] else 'none',
            'stages': stages, 'source_report': report,
            'model_version': '|'.join(f'{s}={versions[s]}' for s in sorted(versions))
                + (f'|ranking={self.ranking_model_run}' if ranking else ''),
            'profile_version': profile_version, 'dataset_id': self.config.dataset.name,
            'as_of': as_of, 'mode': 'historical_demo' if user_id is not None else 'cold_start',
            'shortfall_reason': 'insufficient_available_candidates' if len(items) < k else None}
