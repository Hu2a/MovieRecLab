import { useState } from 'react';
import { request } from '../api/client';
type Result = { manifest: { run_id: string; label_window: string; freeze_run: string | null };
  summary: Record<string, { eligible_users: number; 'ndcg@20': number | null;
    'recall@20': number | null; 'ild@20': number | null }>;
  paired: Record<string, { delta: number | null; ci95: number[] | null }> };
const fmt = (n: number | null | undefined) => n == null ? 'NA' : n.toFixed(4);
export function Day09Experiments() {
  const [run, setRun] = useState('');
  const [data, setData] = useState<Result | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  return <section><h3>Day09 离线策略对照</h3>
    <p>C选择配置，冻结后D仅报告。所有差值相对full；没有结果时显示NA。</p>
    <form className="inline-form" onSubmit={async e => {
      e.preventDefault(); setBusy(true); setError(''); setData(null);
      try { setData(await request<Result>(`/admin/experiments/day09?run_id=${encodeURIComponent(run)}`)); }
      catch (e) { setError((e as Error).message); } finally { setBusy(false); }
    }}><label>Day09运行编号<input required value={run} onChange={e => setRun(e.target.value)} /></label>
      <button disabled={busy}>读取Day09结果</button></form>
    {busy && <p role="status">正在读取…</p>}{error && <p role="alert">{error}</p>}
    {data && <><p>{data.manifest.run_id} · {data.manifest.label_window} · 冻结 {data.manifest.freeze_run ?? '尚未冻结'}</p>
      <div className="trace-scroll"><table><caption>成功实验与配对区间</caption><thead><tr>
        <th>策略</th><th>用户数</th><th>NDCG@20</th><th>Recall@20</th><th>ILD@20</th>
        <th>差值</th><th>95%区间</th></tr></thead><tbody>
        {Object.entries(data.summary).map(([s, row]) => <tr key={s}><td>{s}</td>
          <td>{row.eligible_users}</td><td>{fmt(row['ndcg@20'])}<br />{row['ndcg@20'] != null && <meter min={0} max={1} value={row['ndcg@20']!} aria-label={`${s} NDCG@20`} />}</td><td>{fmt(row['recall@20'])}</td>
          <td>{fmt(row['ild@20'])}</td><td>{fmt(data.paired[s]?.delta)}</td>
          <td>{data.paired[s]?.ci95?.map(fmt).join(' ～ ') ?? 'NA'}</td></tr>)}
      </tbody></table></div><p>这是历史离线对照，不能证明点击率或业务收益。诊断计时排除共享召回，不能作为端到端延迟。</p></>}
  </section>;
}
