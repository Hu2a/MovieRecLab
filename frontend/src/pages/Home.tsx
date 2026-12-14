import { useEffect, useRef, useState } from 'react';
import { Account, ApiError, Catalog, Movie, request } from '../api/client';
import { MovieCard } from '../components/MovieCard';
import { InteractionControls, Profile } from './Profile';
import { CinemaArt, Icon, genreLabel } from '../components/Visuals';

type Feed = { request_id: string; items: Movie[]; profile_version: number };
function VisibleMovie({ movie, position, feed, loggedIn, onOpen }: {
  movie: Movie; position: number; feed: Feed; loggedIn: boolean;
  onOpen: (id: number, exposure?: Promise<string>) => void;
}) {
  const element = useRef<HTMLDivElement>(null);
  const exposure = useRef<Promise<string> | undefined>(undefined);
  function expose() {
    if (!loggedIn) return undefined;
    if (!exposure.current) exposure.current = request<{exposure_id: string}>('/exposures', {
      method: 'POST', body: JSON.stringify({ request_id: feed.request_id, movie_id: movie.movie_id, position }),
    }).then(r => r.exposure_id).catch(e => { exposure.current = undefined; throw e; });
    return exposure.current;
  }
  useEffect(() => {
    const observer = new IntersectionObserver(entries => {
      if (entries.some(e => e.isIntersecting && e.intersectionRatio >= .5)) void expose()?.catch(() => {});
    }, { threshold: .5 });
    if (element.current) observer.observe(element.current);
    return () => observer.disconnect();
  }, [loggedIn, feed.request_id]);
  return <div className="recommendation-card" ref={element}><MovieCard movie={movie} onOpen={id => onOpen(id, expose())} />
    <p className="muted">{movie.explanation}</p></div>;
}

export function Home() {
  const [view, setView] = useState(location.pathname === '/profile' || location.hash === '#account' ? 'profile' : 'home');
  const [menu, setMenu] = useState(false);
  useEffect(()=>{const close=(event:KeyboardEvent)=>{if(event.key==='Escape')setMenu(false);};window.addEventListener('keydown',close);return()=>window.removeEventListener('keydown',close);},[]);
  useEffect(() => { const sync=()=>{setView(location.pathname === '/profile' || location.hash === '#account' ? 'profile' : 'home');setMenu(false);}; window.addEventListener('popstate',sync); window.addEventListener('hashchange',sync); return()=>{window.removeEventListener('popstate',sync);window.removeEventListener('hashchange',sync);}; },[]);
  function navigate(next:string){history.pushState({},'',next==='profile'?'/profile':'/');setView(next);setMenu(false);window.scrollTo(0,0);}
  const [account, setAccount] = useState<Account | null>(null);
  const [version, setVersion] = useState(0);
  const [feed, setFeed] = useState<Feed | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [genres, setGenres] = useState<string[]>([]);
  const [preferences, setPreferences] = useState<string[]>([]);
  const [feedKind, setFeedKind] = useState('personal');
  const [q, setQ] = useState(''); const [draft, setDraft] = useState('');
  const [genre, setGenre] = useState(''); const [page, setPage] = useState(1);
  const [username, setUsername] = useState(''); const [password, setPassword] = useState('');
  const [feedError, setFeedError] = useState('');
  const [catalogError, setCatalogError] = useState('');
  const [error, setError] = useState(''); const [notice, setNotice] = useState('');
  const [movie, setMovie] = useState<Movie | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const refresh = () => setVersion(v => v+1);
  useEffect(() => {
    let active = true;
    request<Account>('/me').then(a => { if (active) setAccount(a); }).catch(e => {
      if (!active) return;
      if (e instanceof ApiError && e.status === 401) setAccount(null); else setError(e.message);
    });
    return () => { active = false; };
  }, [version]);
  useEffect(() => { request<{items: string[]}>('/genres').then(r => setGenres(r.items)).catch(e => setError(e.message)); }, []);
  useEffect(() => {
    const abort = new AbortController(); setFeed(null); setFeedError('');
    request<Feed>(`/recommendations?k=10&feed=${feedKind}`, {signal: abort.signal})
      .then(setFeed).catch(e => { if (!abort.signal.aborted) setFeedError(e.message); });
    return () => abort.abort();
  }, [version, account?.id, feedKind]);
  useEffect(() => {
    const abort = new AbortController();
    setCatalogError(''); setCatalog(null);
    const query = new URLSearchParams({q, page: String(page), page_size: '20'});
    if (genre) query.append('genres', genre);
    request<Catalog>(`/movies?${query}`, {signal: abort.signal}).then(setCatalog)
      .catch(e => { if (!abort.signal.aborted) setCatalogError(e.message); });
    return () => abort.abort();
  }, [q, genre, page, version]);
  async function action(fn: () => Promise<unknown>) {
    setError('');
    try { await fn(); refresh(); } catch(e) { setError((e as Error).message); }
  }
  async function openMovie(id: number, exposure?: Promise<string>) {
    try {
      const data = await request<Movie>(`/movies/${id}`); setMovie(data); dialog.current?.showModal();
      if (account) {
        await request('/detail-views', {method: 'POST', body: JSON.stringify({movie_id: id, event_key: crypto.randomUUID()})});
        if (exposure) {
          const exposureId = await exposure;
          const result = await request<{changed: boolean}>('/recommendation-clicks', {
            method: 'POST', body: JSON.stringify({exposure_id: exposureId}),
          });
          if (result.changed) { setNotice('已更新你的兴趣，下次推荐将参考这次浏览。'); refresh(); }
        } else refresh();
      }
    } catch(e) { setError((e as Error).message); }
  }
  return <><header className="site-header"><a className="brand" href="/">MovieRec<span>Lab</span></a>
    <nav><a href="/#recommendations">发现电影</a><a href="/#catalog">电影库</a><div className="account-menu"><button className="avatar-toggle" aria-label="用户菜单" aria-expanded={menu} onClick={()=>setMenu(!menu)}><span className="avatar"><Icon name="user"/></span><span className="account-name">{account?.username_norm ?? '登录 / 注册'}</span><span>⌄</span></button>{menu&&<><button className="menu-scrim" aria-label="关闭用户菜单" onClick={()=>setMenu(false)}/><div className="user-dropdown"><button onClick={()=>navigate('profile')}><Icon name="user"/>个人中心 <span>›</span></button><button onClick={()=>{navigate('profile');requestAnimationFrame(()=>(()=>{const editor=document.getElementById('preferences');if(editor instanceof HTMLDetailsElement)editor.open=true;editor?.scrollIntoView();})());}}><Icon name="star"/>偏好设置</button>{account?.role==='admin'&&<a href="/admin"><Icon name="layers"/>管理工作台</a>}{account&&<button onClick={()=>void action(async()=>{await request('/auth/logout',{method:'POST'});setMenu(false);navigate('home');})}><Icon name="arrow"/>退出登录</button>}</div></>}</div></nav></header>
    <main className="cinema-main">{view==='home'&&<><section className="hero"><div><p className="eyebrow">DISCOVER GREAT FILMS</p>
      <h1>发现好电影，<br/>遇见更多<span>电影之美。</span></h1><p>在经典与新作之间，发现属于你的下一部好电影。</p>
      <a className="primary" href="#recommendations">▶ 开始探索 <span>›</span></a></div><CinemaArt reel/><div className="hero-posters" aria-hidden="true">{catalog?.items.filter(m=>m.poster_url).slice(0,3).map(m=><img key={m.movie_id} src={m.poster_url!} alt=""/>)}</div></section></>}
    {view==='profile'&&<div className="profile-hero"><CinemaArt reel/><p className="eyebrow">MY MOVIES</p><h1>我的电影<span>空间</span></h1><p>管理你的观影足迹、收藏与偏好，发现更多契合你口味的好电影。</p></div>}
    {error && <p role="alert" className="form-error">{error} <button onClick={() => {setError(''); refresh();}}>重试</button></p>}
    {notice && <p role="status">{notice}</p>}
    <div hidden={view!=='home'}><section id="recommendations"><div className="section-heading"><div><p className="eyebrow">CURATED FOR YOU</p><h2><Icon name="film"/>{feedKind === 'personal' ? '为你推荐' : '热门推荐'}</h2></div>
      <div className="actions"><button aria-pressed={feedKind==='personal'} onClick={() => setFeedKind('personal')}>为你推荐</button>
      <button aria-pressed={feedKind==='popular'} onClick={() => setFeedKind('popular')}>热门推荐</button><button onClick={refresh}>刷新推荐</button></div></div>
      {feedError ? <p role="alert">{feedError} <button onClick={refresh}>重试推荐</button></p> : !feed ? <div className="skeleton-grid" role="status" aria-label="正在发现电影">{Array.from({length:5},(_,i)=><div className="skeleton" key={i}/>)}</div> : <div className="movie-grid" tabIndex={0} aria-label="推荐电影，左右滚动查看更多">{feed.items.map((m, i) =>
        <VisibleMovie key={`${feed.request_id}-${m.movie_id}`} movie={m} position={i+1} feed={feed} loggedIn={!!account}
          onOpen={(id, exposure) => void openMovie(id, exposure)} />)}</div>}
      {feed && !feed.items.length && <p>暂时没有匹配电影，可以先浏览电影库。</p>}</section>
    <section id="catalog"><div className="catalog-heading"><div><p className="eyebrow">THE COLLECTION</p><h2><Icon name="layers"/>探索电影库</h2></div><form className="search-bar" onSubmit={e => {e.preventDefault(); setQ(draft); setPage(1);}}>
      <input aria-label="搜索电影" placeholder="搜索电影原始标题，例如 Toy Story…" value={draft} onChange={e => setDraft(e.target.value)}/>
      <select aria-label="电影类型" value={genre} onChange={e => {setGenre(e.target.value); setPage(1);}}><option value="">全部类型</option>
        {genres.map(g => <option key={g} value={g}>{genreLabel(g)}</option>)}</select><button className="primary">搜索 ›</button></form></div>
      {catalogError&&<p role="alert">{catalogError}<button onClick={refresh}>重试电影库</button></p>}{!catalog&&!catalogError&&<p role="status">正在加载电影库…</p>}<div className="movie-grid">{catalog?.items.map(m => <MovieCard key={m.movie_id} movie={m} onOpen={id => void openMovie(id)}/>)}</div>
      {catalog?.total === 0 && <p>没有匹配电影。<button onClick={()=>{setDraft('');setQ('');setGenre('');setPage(1);}}>重置筛选</button></p>}
      <div className="pagination"><button disabled={page===1} onClick={() => setPage(p => p-1)}>上一页</button><span>第 {page} 页</span>
      <button disabled={!catalog || page*20>=catalog.total} onClick={() => setPage(p => p+1)}>下一页</button></div></section>
    </div><div hidden={view!=='profile'}><section id="account" className={'user-account '+(account?'logged-account':'')}><h2>{!account&&'建立你的观影身份'}</h2>
      {account ? <details id="preferences" className="preference-editor"><summary><Icon name="star"/> 我的观影偏好 <span>编辑偏好 ⌄</span></summary><p>选择最多三个喜欢的类型，或在电影详情中点赞喜欢的电影。</p><div className="actions">
        {genres.map(g => <label key={g}><input type="checkbox" checked={preferences.includes(g)}
          disabled={!preferences.includes(g) && preferences.length>=3} onChange={e => setPreferences(v => e.target.checked ? [...v,g] : v.filter(x => x!==g))}/>{genreLabel(g)}</label>)}</div>
        <div className="actions"><button onClick={() => void action(async () => {
          await request('/me/onboarding', {method:'PUT',body:JSON.stringify({genres:preferences})}); setNotice('兴趣偏好已保存。');
        })}>保存偏好</button><button onClick={() => void action(() => request('/auth/logout',{method:'POST'}))}>退出登录</button></div></details>
        : <form onSubmit={e => { e.preventDefault(); void action(async () => {await request('/auth/login',{method:'POST',body:JSON.stringify({username,password})});setPassword('');}); }}>
          <label>用户名<input required minLength={3} maxLength={32} autoComplete="username" placeholder="3–32 位字母、数字或 _ . -" value={username} onChange={e=>setUsername(e.target.value)}/></label>
          <label>密码<input required type="password" minLength={8} maxLength={128} autoComplete="current-password" value={password} onChange={e=>setPassword(e.target.value)}/></label>
          <div className="actions"><button className="primary">登录</button><button type="button" onClick={() => void action(async () => {
            const body=JSON.stringify({username,password}); await request('/auth/register',{method:'POST',body});
            await request('/auth/login',{method:'POST',body}); setPassword('');
          })}>注册并登录</button></div></form>}</section>
      {account && view==='profile' && <Profile key={account.id} account={account} version={version+account.version} onOpen={id => void openMovie(id)}/>}</div>
      <footer><p>MovieRecLab · MovieLens 本地电影推荐项目</p><p>电影资料来源 <a href="https://www.themoviedb.org">TMDB</a></p>
        <p>This product uses the TMDB API but is not endorsed or certified by TMDB.</p>
        <a href="https://www.themoviedb.org"><img width="100" alt="TMDB" src="/tmdb.svg"/></a></footer></main>
    <dialog ref={dialog} aria-label="电影详情"><button className="close" aria-label="关闭详情" onClick={() => dialog.current?.close()}>×</button>
      {movie && <><h2>{movie.display_title || movie.title}</h2>{movie.poster_url && <img className="detail-poster" src={movie.poster_url} alt={movie.title}/>}
        <p>{movie.year} · {movie.genres.map(genreLabel).join(' / ')}</p><p>{movie.overview || '暂无简介'}</p>
        <p>导演：{movie.directors?.join('、') || '暂无资料'}</p><p>主演：{movie.cast?.join('、') || '暂无资料'}</p>
        {movie.source_url && <a href={movie.source_url} target="_blank" rel="noreferrer">查看资料来源</a>}
        {account ? <InteractionControls key={`${account.id}-${movie.movie_id}`} movieId={movie.movie_id} version={version+account.version} onChanged={refresh}/>
          : <p>登录后可以点赞、收藏和评分。</p>}</>}</dialog></>;
}
