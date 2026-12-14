import { useEffect, useRef, useState } from 'react';
import { Account, Movie, ApiError, request } from '../api/client';

import { MovieCard } from '../components/MovieCard';
import { Icon } from '../components/Visuals';
type State = { liked: boolean; favorited: boolean; rating: number | null };
type StateResult = { movie_id: number; state: State; profile_version: number };
type Action = { movie_id: number; kind: string; value: boolean | number | null;
  idempotency_key: string; expected_version: number };
type ProfileData = { recent_views?: {movie_id:number;title:string;ts:number}[]; profile_version: number; ml_user_id: number | null; seen_ids: number[];
  seeds: { movie_id: number; weight: number }[];
  states: { movie_id: number; movie_raw_id: number; title: string; liked: number;
    favorited: number; rating: number | null }[];
  events: { event_id: number; movie_id: number; kind: string; value_json: string; ts: number }[] };

export function InteractionControls({ movieId, version, onChanged }: {
  movieId: number; version: number; onChanged: (version: number) => void;
}) {
  const [data, setData] = useState<StateResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [reload, setReload] = useState(0);
  const pending = useRef<Action | null>(null);
  const target = useRef(movieId); target.current = movieId;
  useEffect(() => {
    const abort = new AbortController();
    setData(null); setError(''); setNotice(''); pending.current = null;
    request<StateResult>(`/me/interactions/${movieId}`, { signal: abort.signal })
      .then(setData).catch(e => { if (!abort.signal.aborted) setError(e.message); });
    return () => abort.abort();
  }, [movieId, version, reload]);

  async function send(kind: string, value: boolean | number | null, retry = false) {
    if (!data || busy) return;
    const old = data;
    const action = retry && pending.current ? pending.current : {
      movie_id: movieId, kind, value, idempotency_key: crypto.randomUUID(),
      expected_version: data.profile_version,
    };
    pending.current = action;
    setBusy(true); setError(''); setNotice('');
    const field = action.kind === 'like' ? 'liked' : action.kind === 'favorite' ? 'favorited' : 'rating';
    setData({ ...data, state: { ...data.state, [field]: action.value } });
    try {
      const result = await request<StateResult & { changed: boolean }>('/interactions', {
        method: 'POST', body: JSON.stringify(action),
      });
      if (target.current !== action.movie_id) return;
      setData(result); pending.current = null;
      onChanged(result.profile_version);
      setNotice(result.changed ? '偏好已保存，正在刷新推荐。' : '当前偏好已是这个状态。');
    } catch (e) {
      if (target.current !== action.movie_id) return;
      setData(old); setError((e as Error).message);
      if (e instanceof ApiError && e.status === 409) pending.current = null;
    } finally { setBusy(false); }
  }
  return <fieldset className="interaction-controls"><legend>我的偏好</legend>
    {!data && !error && <p role="status">正在读取偏好…</p>}
    {data && <><div className="actions">
      <button disabled={busy} aria-pressed={data.state.liked} onClick={() => void send('like', !data.state.liked)}>
        {data.state.liked ? '取消点赞' : '点赞'}</button>
      <button disabled={busy} aria-pressed={data.state.favorited} onClick={() => void send('favorite', !data.state.favorited)}>
        {data.state.favorited ? '取消收藏' : '收藏'}</button>
      <label>我的评分 <select aria-label="我的评分" disabled={busy} value={data.state.rating ?? ''}
        onChange={e => void send('rating', e.target.value === '' ? null : Number(e.target.value))}>
        <option value="">未评分</option>{Array.from({ length: 10 }, (_, i) => (i + 1) / 2)
          .map(n => <option key={n} value={n}>{n} 分</option>)}</select></label>
    </div><p className="muted">低评分会优先表达不喜欢；取消点赞、收藏或评分只撤销对应操作。</p></>}
    {error && <p role="alert">保存或读取失败：{error}
      {pending.current && <button disabled={busy} onClick={() => void send('', null, true)}>重试同一操作</button>}
      <button disabled={busy} onClick={() => setReload(n => n + 1)}>重新读取状态</button></p>}
    {notice && <p role="status">{notice}</p>}
  </fieldset>;
}

export function Profile({ version, onOpen, account }: { version: number; onOpen: (id: number) => void; account:Account }) {
 const [data,setData]=useState<ProfileData|null>(null);const [movies,setMovies]=useState<Record<number,Movie>>({});const [error,setError]=useState('');const [retry,setRetry]=useState(0);
 useEffect(()=>{const abort=new AbortController();setError('');request<ProfileData>('/me/profile',{signal:abort.signal}).then(async d=>{if(abort.signal.aborted)return;setData(d);const ids=[...new Set([...d.states.map(s=>s.movie_id),...(d.recent_views??[]).map(v=>v.movie_id)])];const results=await Promise.allSettled(ids.map(id=>request<Movie>(`/movies/${id}`,{signal:abort.signal})));if(!abort.signal.aborted)setMovies(Object.fromEntries(results.flatMap(r=>r.status==='fulfilled'?[[r.value.movie_id,r.value]]:[])));}).catch(e=>{if(!abort.signal.aborted)setError(e.message);});return()=>abort.abort();},[version,retry]);
 const favorites=data?.states.filter(s=>s.favorited)??[];const rated=data?.states.filter(s=>s.rating!==null)??[];
 return <section id="profile">{error?<p role="alert">{error}<button onClick={()=>setRetry(v=>v+1)}>重试</button></p>:!data?<p role="status">正在加载个人中心…</p>:<>
 <div className="member-card"><span className="avatar"><Icon name="user"/></span><div><h2>{account.username_norm}</h2><p>MovieRecLab 会员 · 我的观影足迹</p></div><div className="member-stat"><Icon name="bookmark"/><strong>{favorites.length}</strong><span>已收藏</span></div><div className="member-stat"><Icon name="clock"/><strong>{data.recent_views?.length??0}</strong><span>最近浏览</span></div><div className="member-stat"><Icon name="star"/><strong>{rated.length}</strong><span>已评分</span></div></div>
 <div className="section-heading"><div><p className="eyebrow">MY COLLECTION</p><h2><Icon name="bookmark"/>收藏电影 <small>({favorites.length})</small></h2></div></div>
 <div className="movie-grid collection-grid">{favorites.map(s=>movies[s.movie_id]?<MovieCard key={s.movie_id} movie={movies[s.movie_id]} onOpen={onOpen}/>:<button key={s.movie_id} onClick={()=>onOpen(s.movie_id)}>{s.title}</button>)}</div>{!favorites.length&&<p className="empty-state">还没有收藏。找到喜欢的电影，在详情中点击收藏吧。</p>}
 <div className="section-heading"><div><p className="eyebrow">RECENTLY BROWSED</p><h2><Icon name="clock"/>最近浏览 <small>({data.recent_views?.length??0})</small></h2></div><a className="text-link" href="/#catalog">继续探索 ›</a></div>
 <div className="movie-grid">{data.recent_views?.map(v=>movies[v.movie_id]?<div key={v.movie_id}><MovieCard movie={movies[v.movie_id]} onOpen={onOpen}/><p className="muted">{new Date(v.ts*1000).toLocaleString('zh-CN')}</p></div>:<button key={v.movie_id} onClick={()=>onOpen(v.movie_id)}>{v.title}</button>)}</div>{!data.recent_views?.length&&<p className="empty-state">浏览电影后，你的足迹会出现在这里。</p>}
 <details className="profile-ratings"><summary>我的点赞与评分 ({data.states.filter(s=>s.liked||s.rating!==null).length})</summary><div className="profile-movies">{data.states.filter(s=>s.liked||s.rating!==null).map(s=><button key={s.movie_id} onClick={()=>onOpen(s.movie_id)}>{s.title} · {s.liked?'已点赞 ':''}{s.rating!==null?`${s.rating} 分`:''}</button>)}</div></details>
 </>}</section>;
}
