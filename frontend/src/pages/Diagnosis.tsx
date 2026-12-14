import { useEffect, useState } from 'react';
import { Recommendations, request } from '../api/client';
import { ContributionList, StageTrace } from '../components/StageTrace';
import { UserTaste } from '../components/UserTaste';
import { Icon } from '../components/Visuals';
import { InteractionControls } from './Profile';

type Profile={profile_version:number;ml_user_id:number|null;seen_ids:number[];seeds:{movie_id:number;weight:number}[];states:{movie_id:number;title:string;liked:number;favorited:number;rating:number|null}[]};
type Snapshot={data:Recommendations;profile:Profile;config:string;at:string;modelSet:string};
const labels:Record<string,string>={recall:'召回',fusion:'融合',fallback:'热门补足',features:'特征',coarse:'粗排',fine:'精排',mmr:'多样性重排',topk:'最终截取'};
export function Diagnosis({feedback=false}:{feedback?:boolean}){
 const [user,setUser]=useState('635');const [strategy,setStrategy]=useState('fusion');const [coarse,setCoarse]=useState(true);const [fine,setFine]=useState(true);const [lambda,setLambda]=useState(.8);
 useEffect(()=>{request<Record<string,string>>('/health').then(h=>{if(h.dataset_id==='ml-latest-small')setUser('1');}).catch(()=>{});},[]);
 const [strategyBaseline,setStrategyBaseline]=useState<Snapshot|null>(null);
 const [baselineMovie,setBaselineMovie]=useState<number|null>(null);
 const [snapshot,setSnapshot]=useState<Snapshot|null>(null);const [baseline,setBaseline]=useState<Snapshot|null>(null);const [selected,setSelected]=useState<number|null>(null);const [busy,setBusy]=useState(false);const [error,setError]=useState('');const [notice,setNotice]=useState('');
 async function run(bind=false){setBusy(true);setError('');try{
  if(bind) {if(!/^\d+$/.test(user)||Number(user)<1)throw Error('请输入有效历史用户 ID');await request('/me/demo-profile',{method:'PUT',body:JSON.stringify({ml_user_id:Number(user)})});}
  const modelKeys=['dataset_id','prepare_run','model_run','itemcf_model_run','mf_model_run','ranking_model_run'];
  const health=await request<Record<string,string>>('/health');const modelSet=JSON.stringify(modelKeys.map(k=>health[k]));
  const before=await request<Profile>('/me/profile');
  const q=new URLSearchParams({strategy,k:'20'});
  if(strategy==='ranking'||strategy==='mmr'){q.set('coarse_enabled',String(coarse));q.set('fine_enabled',String(fine));}
  if(strategy==='mmr')q.set('mmr_lambda',String(lambda));
  const data=await request<Recommendations>(`/admin/stages?${q}`);const after=await request<Profile>('/me/profile');
  const healthAfter=await request<Record<string,string>>('/health');
  if(modelSet!==JSON.stringify(modelKeys.map(k=>healthAfter[k])))throw Error('服务模型集合发生变化，请重新运行。');
  if(before.profile_version!==data.profile_version||after.profile_version!==data.profile_version||before.ml_user_id!==after.ml_user_id)throw Error('计算期间画像发生变化，请重新运行以获取一致的诊断。');
  setSnapshot({data,profile:before,modelSet,config:q.toString(),at:new Date().toLocaleString('zh-CN')});setSelected(data.items[0]?.raw_id??null);setNotice('');
 }catch(e){setError((e as Error).message);}finally{setBusy(false);}}
 const data=snapshot?.data;const item=data?.items.find(m=>m.raw_id===selected);
 const stages=data?.stages.filter(s=>s.stage!=='features')??[];
 const sameContext=baseline&&snapshot&&baseline.profile.ml_user_id===snapshot.profile.ml_user_id;
 const comparable=sameContext&&baseline?.config===snapshot?.config&&baseline?.data.model_version===snapshot?.data.model_version;
 const added=comparable?data?.items.filter(m=>!baseline!.data.items.some(b=>b.raw_id===m.raw_id))??[]:[];
 return <section className={'diagnosis '+(feedback?'feedback-page':'')}><div className="page-intro"><p className="eyebrow">{feedback?'FEEDBACK LOOP':'REQUEST INSPECTOR'}</p><h1>{feedback?'从一次反馈，看见兴趣变化':'追踪一条推荐的产生'}</h1><p>选择管理员本人的演示画像，运行一次真实请求。预览不产生用户曝光，也不会发布策略。</p></div>
 <form className="panel controls" onSubmit={e=>{e.preventDefault();void run(true);}}><label>历史用户 ID<input aria-label="历史用户 ID" type="number" min="1" value={user} onChange={e=>setUser(e.target.value)}/></label>
 <label>预览策略<select aria-label="推荐策略" value={strategy} onChange={e=>setStrategy(e.target.value)}>{['popularity','itemcf','mf','fusion','ranking','mmr'].map(s=><option key={s}>{s}</option>)}</select></label>
 {(strategy==='ranking'||strategy==='mmr')&&<fieldset><legend>排序阶段</legend><label><input type="checkbox" checked={coarse} disabled={!fine} onChange={e=>setCoarse(e.target.checked)}/>LR 粗排</label><label><input type="checkbox" checked={fine} disabled={!coarse} onChange={e=>setFine(e.target.checked)}/>LightGBM 精排</label></fieldset>}
 {strategy==='mmr'&&<label>MMR λ {lambda}<input aria-label="MMR lambda" type="range" min="0" max="1" step=".05" value={lambda} onChange={e=>setLambda(Number(e.target.value))}/></label>}
 <button className="primary" disabled={busy}>绑定并运行诊断</button><button type="button" disabled={busy} onClick={()=>void run()}>以当前画像重算</button>{snapshot&&data&&<div className="snapshot-meta"><span>历史用户 {snapshot.profile.ml_user_id??'未绑定'}</span><span>画像 v{data.profile_version}</span><span>已见 {snapshot.profile.seen_ids.length} 部</span><span>正兴趣种子 {snapshot.profile.seeds.length} 部</span><span>{snapshot.at}</span></div>}</form>
 {error&&<p className="error-state" role="alert">{error}</p>}{busy&&<p role="status">正在读取画像与计算候选，请稍候…</p>}
 {!snapshot&&!busy&&<div className="empty-panel"><span>01 → 02 → 03</span><h2>每个数字，都对应一次真实计算</h2><p>运行后展开阶段，查看候选如何进入最终列表。尚未运行时不展示虚构数量。</p></div>}
 {snapshot&&data&&<>
 <div className="panel provenance"><strong>请求 {data.request_id}</strong><p>实际策略 {data.strategy} · 模型 {data.model_version} · 截点 {new Date(data.as_of*1000).toLocaleString('zh-CN')}</p><small>本卡片及下方轨迹冻结于同一响应。控件改变后需重新运行，才会更新结果。</small></div>
 <div className="pipeline">{stages.map((s,i)=><div key={i} title={s.input_count!=null?`输入 ${s.input_count} → 返回 ${s.returned}`:`实际返回 ${s.returned}`}><small>{String(i+1).padStart(2,'0')} · {s.source}</small><Icon name={s.stage==='recall'?'layers':s.stage==='fallback'?'pulse':'chart'}/><strong>{labels[s.stage]??s.stage}</strong><b>{s.returned}</b><span>{s.input_count!=null?`输入 ${s.input_count} → 返回`: '实际返回数量'}</span></div>)}</div>

 {data.source_report&&<div className="panel source-report"><h2><Icon name="layers"/> 召回路线的互补性 <small>并集 {data.source_report.union_count} · 补足 {data.source_report.fallback_count}</small></h2><div className="intersection-bars">{Object.entries(data.source_report.pair_intersections).map(([pair,n])=><div key={pair}><span>{pair.replaceAll('&',' / ')} 交集 <b>{n}</b></span><div className="bar-track"><i style={{width:`${n/Math.max(1,...Object.values(data.source_report!.route_counts))*100}%`}}/></div></div>)}</div><details><summary>各路候选与独有数量</summary><div className="chips">{Object.entries(data.source_report.route_counts).map(([name,n])=><span key={name}>{name} {n} · 独有 {data.source_report?.unique_counts[name]??'未记录'}</span>)}</div></details></div>}
 <div className="diagnosis-columns"><div className="panel"><h2>最终 Top{data.items.length}</h2><p className="muted">选择一部电影，沿各阶段查看它的位置。</p><div className="candidate-list">{data.items.map((m,i)=><button className={selected===m.raw_id?'selected':''} key={m.raw_id} onClick={()=>setSelected(m.raw_id)}><span>{String(i+1).padStart(2,'0')}</span>{m.poster_url?<img src={m.poster_url} alt=""/>:<Icon name="film"/>}<div><strong>{m.title}</strong><small>{m.sources.join(' · ')}</small></div><b>↗</b></button>)}</div>{!data.items.length&&<p>没有可用候选，请检查历史兴趣与当前策略。</p>}</div>
 <div className="panel candidate-detail"><h2>推荐条目诊断详情</h2>{item?.poster_url&&<img className="candidate-poster" src={item.poster_url} alt=""/>}<h2>{item?.title??'候选详情'}</h2>{item&&<><p className="muted">不同阶段分数语义不同，请比较路内排名，不能直接相加。</p><div className="rank-path">{stages.map((s,i)=>{const c=s.candidates?.find(c=>c.movie_raw_id===item.raw_id)??(s.stage==='topk'?{rank:data.items.findIndex(m=>m.raw_id===item.raw_id)+1,score:item.raw_score}:undefined);return <div key={i}><span>{labels[s.stage]??s.stage} / {s.source}</span><strong>{c?`#${c.rank}`:s.candidates?'未入本阶段':'未记录候选'}</strong><small>{c?`本阶段分 ${c.score.toFixed(6)}`:'—'}</small></div>;})}</div><ContributionList item={item}/>
 {feedback&&<InteractionControls key={item.movie_id} movieId={item.movie_id} version={data.profile_version} onChanged={()=>setNotice('反馈已保存。点击“以当前画像重算”观察真实变化。')}/>}</>}</div>{feedback&&<UserTaste seeds={snapshot.profile.states.filter(s=>s.liked||s.favorited||(s.rating??0)>=4).map(s=>({movie_id:s.movie_id,weight:1}))}/>}</div>
 <div className="panel comparison-panel"><h2>同一配置的反馈前后对照</h2><p>保存当前快照，执行收藏或评分，再以当前画像重算。比较期间保持配置和历史用户一致。</p><button onClick={()=>{setBaseline(snapshot);setBaselineMovie(item?.movie_id??null);}}>保存为对照快照</button>{notice&&<p role="status">{notice}</p>}
 {baseline&&<p>对照请求 {baseline.data.request_id} · 画像 v{baseline.data.profile_version}</p>}
 {baseline&&(!comparable?<p>用户、配置或模型不同，暂不作反馈因果对照。</p>:<div className="comparison-result"><strong>画像 v{baseline.data.profile_version} → v{data.profile_version}</strong><p>新增 {added.length} 部 · {baseline.data.items.map(m=>m.raw_id).join(',')===data.items.map(m=>m.raw_id).join(',')?'TopK 与顺序保持不变，输入更新不保证换片。':'TopK 或顺序发生变化。'} 模型版本保持。</p><p>新进入：{added.map(m=>m.title).join('、')||'无'}</p><details><summary>共有电影的策略分变化</summary><p className="muted">同配置同模型的本策略分，非点击概率；仅比较两次请求都返回的电影。</p><div className="trace-scroll"><table><thead><tr><th>电影</th><th>对照分</th><th>当前分</th><th>差值</th></tr></thead><tbody>{data.items.filter(m=>baseline.data.items.some(b=>b.raw_id===m.raw_id&&b.score_type===m.score_type)).map(m=>{const b=baseline.data.items.find(b=>b.raw_id===m.raw_id)!;return <tr key={m.raw_id}><td>{m.title}</td><td>{b.raw_score.toFixed(6)}</td><td>{m.raw_score.toFixed(6)}</td><td>{(m.raw_score-b.raw_score).toFixed(6)}</td></tr>;})}</tbody></table></div></details><p>兴趣种子 {baseline.profile.seeds.length} → {snapshot.profile.seeds.length}；正反馈权重与逐项分数可在当前请求明细中核对。</p></div>)}</div>
 {baseline&&comparable&&<details className="panel"><summary>核对兴趣种子权重与撤销反馈</summary><div className="trace-scroll"><table><thead><tr><th>原始电影 ID</th><th>对照权重</th><th>当前权重</th></tr></thead><tbody>{Array.from(new Set([...baseline.profile.seeds.map(s=>s.movie_id),...snapshot.profile.seeds.map(s=>s.movie_id)])).slice(0,20).map(id=><tr key={id}><td>{id}</td><td>{baseline.profile.seeds.find(s=>s.movie_id===id)?.weight??'无种子'}</td><td>{snapshot.profile.seeds.find(s=>s.movie_id===id)?.weight??'无种子'}</td></tr>)}</tbody></table></div>{feedback&&baselineMovie&&<InteractionControls movieId={baselineMovie} version={data.profile_version} onChanged={()=>setNotice('已保存撤销或修改，请重算观察恢复情况。')}/>}</details>}
 <div className="panel comparison-panel"><h2>同一上下文的策略参照</h2><p>保存一份请求，切换策略后运行。只在画像、时间截点和模型集合一致时比较 TopK；各路分数不跨算法相加。</p><button onClick={()=>setStrategyBaseline(snapshot)}>保存当前为策略参照</button>{strategyBaseline&&<><p>参照 {strategyBaseline.data.strategy} · {strategyBaseline.data.request_id}</p>{strategyBaseline.profile.ml_user_id===snapshot.profile.ml_user_id&&strategyBaseline.data.profile_version===data.profile_version&&strategyBaseline.data.as_of===data.as_of&&strategyBaseline.modelSet===snapshot.modelSet?<><p>上下文一致 · TopK 重合 {data.items.filter(m=>strategyBaseline.data.items.some(b=>b.raw_id===m.raw_id)).length} 部；候选池是否一致请核对阶段明细。</p><div className="diagnosis-columns">{[strategyBaseline,snapshot].map((s,i)=><div key={i}><h3>{s.data.strategy}</h3><ol>{s.data.items.slice(0,10).map(m=><li key={m.raw_id}>{m.title}</li>)}</ol></div>)}</div></>:<p>画像、截点或模型集合不同，不能据此归因策略差异。历史演示可使用独立无覆盖层的管理员账户保持截点一致。</p>}</>}</div>
 <StageTrace data={data} onOpen={id=>setSelected(data.items.find(m=>m.movie_id===id)?.raw_id??null)}/></>}
 </section>;
}
