import { useState } from 'react';
import { Day09Experiments } from '../components/Day09Experiments';
import { request } from '../api/client';

type Metrics = { lambda_value: number; eligible_users: number; 'ndcg@20': number | null;
  'recall@20': number | null; 'ild@20': number | null; 'genre_coverage@20': number | null;
  'ild_users@20': number; 'genre_coverage_users@20': number;
  latency_ms: { mmr: { p95: number | null } } };
type Comparison = { manifest: Record<string, string>; comparison: Record<string, Metrics> };
const number = (v: number | null) => v == null ? 'NA' : v.toFixed(4);
function range(values: number[]): [number, number] {
  if (!values.length) return [0, 1];
  const low = Math.min(...values), high = Math.max(...values);
  const padding = Math.max(high - low, .05) * .2;
  return [Math.max(0, low - padding), Math.min(1, high + padding)];
}

export function Experiments() {
  const [runId, setRunId] = useState('');
  const [data, setData] = useState<Comparison | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function load() {
    setData(null); setError(''); setBusy(true);
    try { setData(await request<Comparison>(`/admin/experiments?run_id=${encodeURIComponent(runId)}`)); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  const rows = Object.values(data?.comparison ?? {});
  const points = rows.filter(r => r['ild@20'] != null && r['ndcg@20'] != null);
  const xRange = range(points.map(r => r['ild@20']!));
  const yRange = range(points.map(r => r['ndcg@20']!));
  const x = (value: number) => 60 + 440 * (value - xRange[0]) / (xRange[1] - xRange[0]);
  const y = (value: number) => 260 - 220 * (value - yRange[0]) / (yRange[1] - yRange[0]);
  return <section id="experiments"><h2>MMR 配置对比</h2>
    <p>读取已完成的 C 窗口实验。每位用户的四组 λ 复用同一个精排候选池；没有运行结果时不绘图。</p>
    <form className="inline-form" onSubmit={e => { e.preventDefault(); void load(); }}>
      <label htmlFor="experiment-run">实验运行编号</label><input id="experiment-run" required maxLength={101}
        pattern="[A-Za-z0-9][A-Za-z0-9_-]*" placeholder="mmr-evaluation-…" value={runId}
        onChange={e => setRunId(e.target.value)} /><button className="secondary" disabled={busy}>读取实验</button></form>
    {busy && <p role="status">正在校验实验文件…</p>}{error && <p role="alert">{error}</p>}
    {data && <><p className="muted">运行 {data.manifest.run_id} · 数据 {data.manifest.dataset_id} ·
      窗口 {data.manifest.label_window} · 排序模型 {data.manifest.ranking_model_run}</p>
      <p className="muted">源码 {data.manifest.code_hash} · 切分 {data.manifest.split_id}。
        这是所选历史运行的结果，网页当前模型可能不同。</p>
      <div className="trace-scroll"><table><caption>真实 C 窗口汇总</caption><thead><tr><th>λ</th><th>NDCG@20</th>
        <th>Recall@20</th><th>ILD@20</th><th>类型覆盖</th><th>有效相关性用户</th><th>ILD 用户</th>
        <th>类型覆盖用户</th><th>MMR p95 ms</th></tr></thead><tbody>{rows.map(r => <tr key={r.lambda_value}>
        <td>{r.lambda_value}</td><td>{number(r['ndcg@20'])}</td><td>{number(r['recall@20'])}</td>
        <td>{number(r['ild@20'])}</td><td>{number(r['genre_coverage@20'])}</td><td>{r.eligible_users}</td>
        <td>{r['ild_users@20']}</td><td>{r['genre_coverage_users@20']}</td>
        <td>{number(r.latency_ms.mmr.p95)}</td></tr>)}</tbody></table></div>
      <svg className="mmr-chart" viewBox="0 0 560 320" role="img" aria-label="NDCG 与 ILD 实测散点图">
        <path d="M60 30 V260 H510" fill="none" stroke="currentColor" />
        <text x="240" y="310">ILD@20</text><text x="65" y="20">NDCG@20</text>
        {[0, .5, 1].map(fraction => {
          const vx = xRange[0] + fraction * (xRange[1] - xRange[0]);
          const vy = yRange[0] + fraction * (yRange[1] - yRange[0]);
          return <g key={fraction}>
            <path d={`M${x(vx)} 30 V260 M60 ${y(vy)} H510`} fill="none" stroke="currentColor" opacity=".15" />
            <text x={x(vx)} y="283" textAnchor="middle">{vx.toFixed(3)}</text>
            <text x="51" y={y(vy) + 4} textAnchor="end">{vy.toFixed(3)}</text>
          </g>;
        })}
        {points.map(r => <g key={r.lambda_value}>
          <title>λ={r.lambda_value} · ILD={number(r['ild@20'])} · NDCG={number(r['ndcg@20'])}</title>
          <circle cx={x(r['ild@20']!)} cy={y(r['ndcg@20']!)} r="5" fill="#ad552b" />
          <text x={x(r['ild@20']!) + 8} y={y(r['ndcg@20']!) - 10}>λ={r.lambda_value}</text>
        </g>)}
      </svg><p className="muted">坐标范围按本次结果展开，以轴上刻度为准。无相关集用户不进入 NDCG 均值；ILD 对实际返回至少两部的全部查询计算。
        类型缺失按零向量，余弦记 0；缺失多可能抬高 ILD。类型多样性不能证明满意度提高。</p></>}
  <Day09Experiments /></section>;
}
