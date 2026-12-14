import { useEffect, useState } from 'react';
import { Movie, request } from '../api/client';
import { Icon } from './Visuals';
export function UserTaste({seeds}:{seeds:{movie_id:number;weight:number}[]}){
 const [movies,setMovies]=useState<{movie:Movie;weight:number}[]>([]),[error,setError]=useState('');
 useEffect(()=>{const abort=new AbortController();setError('');setMovies([]);Promise.allSettled(seeds.slice(0,20).map(async s=>({movie:await request<Movie>(`/movies/${s.movie_id}`,{signal:abort.signal}),weight:s.weight}))).then(results=>{if(abort.signal.aborted)return;setMovies(results.flatMap(r=>r.status==='fulfilled'?[r.value]:[]));if(results.some(r=>r.status==='rejected'))setError('部分电影资料未能读取');});return()=>abort.abort();},[seeds]);
 const genres:Record<string,number>={},eras:Record<string,number>={};for(const {movie,weight} of movies){for(const g of movie.genres)genres[g]=(genres[g]??0)+weight/Math.max(1,movie.genres.length);if(movie.year){const era=`${Math.floor(movie.year/10)*10}s`;eras[era]=(eras[era]??0)+weight;}}
 const bars=(values:Record<string,number>)=>{const sum=Object.values(values).reduce((s,v)=>s+v,0);return Object.entries(values).sort((a,b)=>b[1]-a[1]).slice(0,4).map(([name,n])=><div className="taste-row" key={name}><span>{name}</span><div className="bar-track"><i style={{width:`${sum?n/sum*100:0}%`}}/></div><b>{sum?(n/sum*100).toFixed(0):0}%</b></div>);};
 return <div className="panel user-taste"><h2><Icon name="user"/> 用户兴趣画像 <small>User Profile</small></h2><div className="taste-columns"><div><h3>偏好类型</h3>{bars(genres)}</div><div><h3>偏好年代</h3>{bars(eras)}</div></div><p className="muted">依据当前前 {Math.min(seeds.length,20)} 部显式正反馈电影汇总。</p>{error&&<p role="status">{error}</p>}<h3>代表性兴趣条目</h3><div className="chips">{movies.slice(0,5).map(({movie})=><span key={movie.movie_id}><Icon name="film"/> {movie.display_title||movie.title}</span>)}</div>{!seeds.length&&<p className="muted">暂无显式正反馈，先点赞、收藏或给予高评分，再重新运行。</p>}</div>;
}
