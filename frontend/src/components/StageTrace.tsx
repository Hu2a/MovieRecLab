import type { RecommendationItem, Recommendations } from '../api/client';

export function ContributionList({ item }: { item: RecommendationItem }) {
  return <div className="contributions"><p>来源 {item.sources.join(' / ')} · {item.score_type === 'mmr_objective' ? '本步 MMR 目标值' : item.score_type.endsWith('_sampled_preference') ? '当前排序分' : item.score_type === 'rrf' ? '当前融合分' : '原始分'} {item.raw_score.toFixed(6)}</p>
    {item.rerank && <p>MMR 第 {item.rerank.rank} 位 ← 原排序第 {item.rerank.original_rank} 位 ·
      百分位相关性 {item.rerank.relevance.toFixed(6)} · 最大类型相似度 {item.rerank.redundancy.toFixed(6)} ·
      本步目标值 {item.rerank.mmr_score.toFixed(6)}{item.rerank.genre_missing ? ' · 类型缺失' : ''}。
      目标值可为负，按贪心选择顺序展示，不是概率。</p>}
    {(item.score_type === 'rrf' || item.ranking_scores) && <ul>{Object.entries(item.source_scores ?? {}).map(([source, score]) =>
      <li key={source}>{source} · 原始分 {score.toFixed(6)} · 路内排名 {item.source_ranks?.[source] ?? '缺席'}</li>)}</ul>}
    {item.ranking_scores && Object.keys(item.ranking_scores).length > 0 && <p>采样偏好分（非 CTR）：{Object.entries(item.ranking_scores).map(([stage, score]) => `${stage} ${score.toFixed(6)}`).join(' / ')} · RRF {item.rrf_score?.toFixed(6)}</p>}
    {item.evidence.length ? <><ul>{item.evidence.map(e => <li key={e.seed_movie_id}>
      {e.seed_title ?? `电影 ${e.seed_movie_id}`}（原始 ID {e.seed_movie_id}）<br />
      相似度 {e.similarity.toFixed(6)} × 权重 {e.weight.toFixed(2)} = {e.contribution.toFixed(6)}
    </li>)}</ul><p>ItemCF 召回贡献合计 {item.evidence.reduce((sum, e) => sum + e.contribution, 0).toFixed(6)}</p></>
      : <p className="muted">{item.score_type === 'positive_user_count' ? '热门分数为 A 期正反馈人数，没有历史种子贡献。'
        : item.score_type === 'rrf' ? '融合分基于来源名次，不直接相加各路原始分。'
        : item.score_type.endsWith('_sampled_preference') ? '排序分由已训练的 LR 或 LightGBM 给出；召回来源分数另列。当前候选没有 ItemCF 种子贡献。'
        : 'MF 分数为向量点积加物品偏置，不提供逐种子余弦贡献。'}</p>}</div>;
}

export function StageTrace({ data, onOpen }: { data: Recommendations; onOpen: (id: number) => void }) {
  return <details className="stage-trace"><summary>阶段诊断与来源贡献 · 当前请求</summary>
    <p className="muted">模型 {data.model_version} · 策略 {data.strategy} · 兜底 {data.fallback}</p>
    {data.mmr_lambda != null && <p>本次 MMR λ={data.mmr_lambda} · λ=1 恢复上游排序 ·
      类型缺失候选 {data.stages.find(s => s.stage === 'mmr')?.genre_missing_count ?? 0}</p>}
    <div className="trace-scroll"><table><caption>本次已执行阶段</caption>
      <thead><tr><th>阶段</th><th>来源</th><th>请求数量</th><th>返回数量</th><th>输入数量</th><th>阶段耗时 ms</th></tr></thead>
      <tbody>{data.stages.map(s => <tr key={`${s.stage}-${s.source}`}><td>{s.stage}</td><td>{s.source}</td>
        <td>{s.requested}</td><td>{s.returned}</td><td>{s.input_count ?? '—'}</td><td>{s.elapsed_ms?.toFixed(2) ?? '—'}</td></tr>)}</tbody></table>
      <table><caption>当前 TopK 候选，展开查看每项贡献</caption><thead><tr><th>排名</th><th>电影</th>
        <th>当前策略分</th><th>来源说明</th></tr></thead><tbody>{data.items.map(item => <tr key={item.movie_id}>
          <td>{item.source_rank}</td><td><button className="text-link" onClick={() => onOpen(item.movie_id)}>{item.title}</button></td>
          <td>{item.raw_score.toFixed(6)}</td><td><details><summary>{item.sources.join(' / ')}</summary>
            <ContributionList item={item} /></details></td></tr>)}</tbody></table></div>
    {data.stages.filter(s => s.candidates).map(s => <details key={`${s.stage}-${s.source}`}><summary>{s.stage} / {s.source} 保留候选与分数</summary><ol>{s.candidates?.map(c => <li key={c.movie_raw_id}>MovieLens {c.movie_raw_id} · {c.score.toFixed(6)} · 来源 {c.sources?.join(' / ') ?? s.source}
      {c.original_rank != null && <> · 原第{c.original_rank}位 · rel {c.relevance?.toFixed(4)} ·
        冗余 {c.redundancy?.toFixed(4)}{c.genre_missing ? ' · 类型缺失' : ''}</>}</li>)}</ol></details>)}
    {data.source_report && <div><p>三路并集 {data.source_report.union_count} · 补足后总数 {data.source_report.fused_count}
      · 热门补足 {data.source_report.fallback_count}</p><ul>{Object.entries(data.source_report.pair_intersections)
        .map(([pair, count]) => <li key={pair}>{pair} 交集：{count}</li>)}</ul></div>}
    <p className="muted">仅展示本次画像已执行的阶段；完整候选评估保存在离线产物中。</p>
  </details>;
}
