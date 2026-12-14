import { useEffect, useState } from 'react';
import { Account, request } from '../api/client';
import { AdminTools } from './AdminTools';
import { Diagnosis } from './Diagnosis';
import { Evidence, Overview, useEvidence } from './Evidence';
import { CinemaArt, Icon } from '../components/Visuals';
const navIcons=['home','chart','flask','users','layers','box','database'];
const pages=[['overview','项目总览','01'],['diagnosis','推荐诊断','02'],['experiments','实验对比','03'],['behavior','行为与画像','04'],['policies','策略发布与回退','05'],['models','模型状态','06'],['metadata','电影资料维护','07']];
export function Admin(){const [account,setAccount]=useState<Account|null>(null);const [loading,setLoading]=useState(true);const [error,setError]=useState('');const [page,setPage]=useState(()=>pages.some(p=>p[0]===location.hash.slice(1))?location.hash.slice(1):'overview');const evidence=useEvidence();
 useEffect(()=>{const change=()=>setPage(pages.some(p=>p[0]===location.hash.slice(1))?location.hash.slice(1):'overview');window.addEventListener('hashchange',change);return()=>window.removeEventListener('hashchange',change);},[]);
 async function loginState(){setLoading(true);setError('');try{setAccount(await request<Account>('/me'));}catch(e){setError((e as Error).message);}finally{setLoading(false);}}
 useEffect(()=>{void loginState();},[]);
 useEffect(()=>{window.scrollTo({top:0,behavior:'instant'});},[page]);
 useEffect(()=>{document.body.classList.add('workbench');return()=>document.body.classList.remove('workbench');},[]);
 if(loading)return <main><p role="status">正在读取管理会话…</p></main>;
 if(account?.role!=='admin')return <main className="access-panel"><p className="eyebrow">MOVIERECLAB WORKSPACE</p><h1>管理工作台</h1><p>请先在用户端登录管理员账户。</p><p>{error}</p><a className="primary" href="/#account">前往登录</a><button onClick={()=>void loginState()}>重新读取会话</button></main>;
 return <div className="workspace"><aside className="sidebar"><a className="brand" href="/">MovieRec<span>Lab</span><small>推荐算法实验与运营平台</small></a><p className="nav-caption">管理工作台</p><nav>{pages.map(([id,label,n],i)=><a href={'#'+id} className={page===id?'active':''} aria-current={page===id?'page':undefined} key={id}><Icon name={navIcons[i]}/><span className="sr-only">{n}</span>{label}</a>)}</nav><div className="sidebar-bottom"><a href="/">↗ 返回电影网站</a><p>{account.username_norm} · 管理员</p></div></aside>
 <div className="workspace-body"><header className="workspace-header"><span><b>管理工作台</b>　 /　 {pages.find(p=>p[0]===page)?.[1]}</span><div className="workbench-user"><a href="/#catalog" aria-label="搜索电影"><Icon name="search"/></a><span className="status-dot" title="本机演示 · 真实数据"><Icon name="bell"/></span><a href="/profile" className="admin-avatar"><span className="avatar"><Icon name="user"/></span><span><b>{account.username_norm}</b><small>管理员</small></span>⌄</a></div></header><main><CinemaArt/>{evidence.error&&<p role="alert">{evidence.error}</p>}
 <div hidden={page!=='overview'}><Overview evidence={evidence.data}/></div><div hidden={page!=='diagnosis'}><Diagnosis/></div><div hidden={page!=='experiments'}><Evidence evidence={evidence.data}/></div>
 <div hidden={page!=='behavior'}><Diagnosis feedback/><AdminTools mode="behavior"/></div>
 {(['policies','models','metadata'] as const).map(id=><div hidden={page!==id} key={id}><div className="page-intro"><p className="eyebrow">SYSTEM MANAGEMENT</p><h1>{pages.find(p=>p[0]===id)?.[1]}</h1><p>{id==='models'?'展示当前已加载的在线模型与服务健康状态，支持追溯与演示验证。':id==='metadata'?'监控电影元数据的同步状态、手动修正本地电影与 TMDB 的映射关系，并复核候选匹配结果。':'发布、回退与人工修正彼此独立，不影响日常诊断与数据分析的正常运行。'}</p></div><AdminTools mode={id}/></div>)}
 <footer>MovieRecLab · 历史离线实验 / 当前请求诊断 / 网站运行统计分别呈现</footer></main></div></div>;
}
