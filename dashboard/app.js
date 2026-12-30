"use strict";
const $=id=>document.getElementById(id);
if(!document.getElementById("offline")){
  const link=document.createElement('a');
  link.className='btn';
  link.href='/v8';
  link.textContent='V8 对比';
  document.querySelector('.controls').prepend(link);
  const latest=link.cloneNode(false);
  latest.href='/v9';
  latest.textContent='V9 对比';
  link.before(latest);
  const ten=link.cloneNode(false);
  ten.href='/v10';
  ten.textContent='V10 对比';
  latest.before(ten);
  const experiment=link.cloneNode(false);
  experiment.href='/v13';
  experiment.textContent='V13 通关实验';
  ten.before(experiment);
  const v14=link.cloneNode(false);
  v14.href='/v14';
  v14.textContent='V14 评估';
  experiment.before(v14);
}
const esc=x=>String(x??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const fmt=x=>Number.isFinite(x)?x.toLocaleString('en-US'):'—', fixed=(x,n=1)=>Number.isFinite(x)?x.toFixed(n):'—';
const ratio=(a,b)=>b?(a/b*100).toFixed(1)+'%':'—';
const avg=arr=>arr.length?arr.reduce((a,b)=>a+b,0)/arr.length:null;
const sum=(a,key)=>a.reduce((n,x)=>n+(+x[key]||0),0);
const floor=x=>x.act===3?x.floor+34:x.act===2?17+x.floor:x.floor;
const now=()=>Date.now()/1000;
const time=x=>new Date(x*1000).toLocaleTimeString('zh-CN',{hour12:false});
const duration=x=>x>=3600?Math.floor(x/3600)+' 时 '+Math.floor(x/60%60)+' 分':x>=60?Math.floor(x/60)+' 分 '+Math.floor(x%60)+' 秒':Math.max(0,Math.floor(x))+' 秒';
const icons={
grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
file:'M6 3h12a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2M8 8h8M8 12h8M8 16h5',
bars:'M4 20V10h3v10zM11 20V4h3v16zM18 20V8h3v12z',
cpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m6 4h-2m2 6h-2M9 19v3m6-3v3M5 9H2m3 6H2',
refresh:'M21 11a9 9 0 0 0-15-6L3 8m0-5v5h5M3 13a9 9 0 0 0 15 6l3-3m0 5v-5h-5',
download:'M12 3v12m-5-5 5 5 5-5M4 15v4q0 2 2 2h12q2 0 2-2v-4',
layer:'m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5',
sword:'M3 3l4 1 13 13-3 3L4 7zM21 3l-4 1-4 4m3 3 4-4zM8 13l-5 5 3 3 5-5m2 4 7-7M4 13l7 7',
trophy:'M6 3h12v6a6 6 0 0 1-12 0zM6 5H2v2q0 5 6 5m10-7h4v2q0 5-6 5M12 15v5M7 21h10',
bolt:'M13 2 4 14h7l-1 8 10-13h-8z',
time:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 6v6l4 2',
loop:'M3 10a9 9 0 0 1 16-4l2 3m0-6v6h-6M21 14a9 9 0 0 1-16 4l-2-3m0 6v-6h6',
close:'M6 6 18 18M6 18 18 6',flag:'M5 21V4q4-3 8 0t7 0v10q-4 3-7 0t-8 0',
heart:'M12 21 3 12C-3 4 7 0 12 6c5-6 15-2 9 6z'};
const icon=(s,w=17)=>'<svg aria-hidden="true" width="'+w+'" height="'+w+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="'+icons[s]+'"/></svg>';
const nav={overview:['训练总览','grid'],episodes:['对局记录','file'],evaluation:['模型评估','bars'],performance:['运行性能','cpu']};
$('nav').innerHTML=Object.entries(nav).map(([k,[title,i]])=>'<a href="#'+k+'">'+icon(i,18)+title+'</a>').join('');
if (!$('offline')) {
 const watch=document.createElement('a');
 watch.href='/videos';
 watch.innerHTML='<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><rect x="2" y="4" width="20" height="16" rx="3"/><path d="M10 9l5 3-5 3z"/></svg>实战录像';
 $('nav').append(watch);
}
$('refresh').innerHTML=icon('refresh',18);$('folder').innerHTML=icon('layer');$('export').innerHTML=icon('download')+'导出数据';$('close').innerHTML=icon('close',22);
const charts={floors:'平均到达层数',pass:'第一幕通过率',pass2:'第二幕通过率',wins:'整局通关率',reward_per_step:'平均每步奖励',loss:'每战掉血',entropy:'策略熵',policy_loss:'Actor 损失',value_loss:'Critic 损失',approx_kl:'近似 KL',steps_per_s:'训练速度',grad_norm:'梯度范数',episodes:'累计对局数'};
const options=(obj)=>Object.entries(obj).map(([k,v])=>'<option value="'+esc(k)+'">'+esc(v)+'</option>').join('');
$('metric').innerHTML=options(charts);
const empty=msg=>'<div class="empty">'+esc(msg)+'</div>';
let tab='overview',data=null,all={},offsets={},requested='',seq=0,busy=false,page=0,range=0,rows=[],records=[],models=[],plot=null,selected=null;
const pageSize=15;
const initialRun=new URLSearchParams(location.search).get('run');
if(initialRun)requested=initialRun;
const stages=['','通过第一幕','通过第二幕','整局通关'];
const modules=[['combat','战斗','mint','出牌、目标、药水与战斗选牌'],['deck','构筑','blue','卡牌奖励、卡组调整与商店'],['route','路线','gold','地图、事件与营火选项']];
function experts(m){
 const panel=$('experts');
 panel.hidden=!m.experts;
 if(panel.hidden)return;
 const tally=modules.map(([id,name,color,desc])=>{
  const a=rows.map(r=>r.experts?.[id]).filter(Boolean);
  return {id,name,color,desc,n:sum(a,'steps'),choices:sum(a,'choices')};
 });
 const total=sum(tally,'n');
 panel.innerHTML='<div class="panelhead"><h2>分层决策</h2><span class="note">累计 '+fmt(total)+' 步 · 含单一合法动作</span></div>'+
  '<div class="splitbar" aria-hidden="true">'+tally.map(x=>'<i style="flex:'+x.n+';background:var(--'+x.color+')"></i>').join('')+'</div>'+
  '<div class="modules">'+tally.map(x=>'<div style="--tint:var(--'+x.color+')"><b>'+x.name+' <em>'+ratio(x.n,total)+'</em></b><strong>'+fmt(x.n)+' 步</strong><span>'+x.desc+'</span><span>有多个选项 '+fmt(x.choices)+' 次</span></div>').join('')+'</div>';
}
const labels={Ironclad:'铁甲战士',Silent:'静默猎手',Defect:'故障机器人',Regent:'储君',Necrobinder:'亡灵契约师'};
const modelTitle=e=>e.training_steps?fmt(e.training_steps)+' 步':data.config.training.endgame?'V6 基线':data.config.training.practice?'V5 基线':data.config.origin?'起始模型':'随机初始化';
const table=(heads,body)=>'<div class="tablewrap"><table><thead><tr>'+heads.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+body.join('')+'</tbody></table></div>';
const tr=(cells,attr='')=>'<tr '+attr+'>'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>';
const kv=(k,v)=>'<div class="kv"><span>'+esc(k)+'</span><b>'+esc(v)+'</b></div>';
function unverified(e){
 if(!e.fights||e.truncated)return false;
 for(let i=1;i<e.act+Number(!!e.win);i++)if(!e.fights.some(f=>f.act===i&&f.room==='Boss'))return true;
 return false
}
function aggregate(){
 const groups=new Map();let score=[],n=0,s=0,pass=0,win=0,hp=0,fights=0;
 const committed=all.metrics.at(-1)?.update??0;
 records=all.episodes.map((e,index)=>({...e,index})).filter(e=>e.update<=committed).reverse();
 for(const e of all.episodes){if(e.truncated||unverified(e))continue;let g=groups.get(e.update)||[];g.push(e);groups.set(e.update,g)}
 rows=all.metrics.map(m=>{
   const eps=groups.get(m.update)||[],fs=eps.flatMap(e=>e.fights||[]);
   for(const e of eps){n++;s+=floor(e);win+=+e.win;pass+=+(e.act>1)}
   hp+=sum(fs,'loss');fights+=fs.length;
   return {...m,floors:avg(eps.map(floor)),pass:eps.length?100*eps.filter(e=>e.act>1).length/eps.length:null,
    pass2:eps.length?100*eps.filter(e=>e.act>2).length/eps.length:null,
    wins:eps.length?100*eps.filter(e=>e.win).length/eps.length:null,loss:avg(fs.map(f=>f.loss)),
    overall:n?s/n:null,passed:pass,won:win,health:hp,fights,valid:n};
 });
 models=[...data.fixed,...all.evaluations].map(e=>{
  let ok=e.runs.filter(r=>r.status==='finished');
  return {...e,mean:avg(ok.map(floor)),pass:ok.filter(x=>x.act>1).length,pass2:ok.filter(x=>x.act>2).length,best:Math.max(0,...ok.map(floor))}
 }).sort((a,b)=>a.training_steps-b.training_steps);
}
function linePoints(a,w,h,lo,hi){return a.map((y,i)=>[(i/(a.length-1||1)*w).toFixed(2),(h-((y-lo)/(hi-lo||1))*h).toFixed(2)]).map(p=>p.join(',')).join(' ')}
function spark(arr,key){
 let ys=arr.filter(Number.isFinite).slice(-28); if(ys.length<2)return '';
 const low=Math.min(...ys),high=Math.max(...ys);
 const pts=linePoints(ys,104,34,low-(high-low)*.06-.001,high+(high-low)*.1+.001);
 return '<svg class="spark" viewBox="0 -2 104 48" preserveAspectRatio="none"><defs><linearGradient id="g'+key+'" x1="0" x2="0" y1="0" y2="1"><stop stop-color="var(--color)" stop-opacity=".26"/><stop offset="1" stop-color="var(--color)" stop-opacity="0"/></linearGradient></defs><polygon points="0,44 '+pts+' 104,44" fill="url(#g'+key+')"/><polyline points="'+pts+'" stroke="var(--color)" fill="none" stroke-linejoin="round" stroke-width="1.8"/></svg>';
}
function card(label,i,c,v,unit,meta,a){return '<div class="card" style="--color:var(--'+c+')"><div class="name">'+icon(i,18)+label+'</div><div class="mainval"><strong>'+v+'</strong><span>'+unit+'</span></div><div class="meta">'+meta+'</div>'+spark(a,i)+'</div>'}
function practice(m){
 const panel=$('practice');
 panel.hidden=!m.practice;
 if(panel.hidden)return;
 const stats=rows.map(x=>x.practice).filter(Boolean), p=m.practice;
 const act2=sum(stats,'act2_steps'),drill=sum(stats,'steps'),passed=sum(stats,'passed');
 const games=records.filter(e=>!unverified(e)&&!e.truncated&&e.act>=2);
 const bosses=games.filter(e=>e.fights.some(f=>f.act===2&&f.room==='Boss')).length;
 const next=games.filter(e=>e.act>=3).length;
 const mix=[['mint','完整对局开始',m.steps-drill],['gold','存档开始',drill]];
 if(data.config.training.endgame){
  const count=sum(stats,'drills3'),boss=sum(stats,'boss3'),win=sum(stats,'wins3'),act3=sum(stats,'act3_steps');
  const selected=models.at(-1)?.selection?.best;
  const selectedName=selected?(selected.steps?fmt(selected.steps)+' 步':'V6 起点'):'等待验证';
  panel.innerHTML='<div class="panelhead"><h2>第三幕专项训练</h2><span class="note">第三幕动作 '+fmt(act3)+' 步 · 占 '+ratio(act3,m.steps)+'</span></div>'+
   '<div class="splitbar">'+[['mint',m.steps-act2-act3],['blue',act2],['gold',act3]].map(([color,n],i)=>'<i title="第 '+(i+1)+' 幕 · '+fmt(n)+' 步" style="flex:'+n+';background:var(--'+color+')"></i>').join('')+'</div>'+
   '<div class="modules"><div style="--tint:var(--mint)"><b>从第一幕开局</b><strong>'+fmt(m.valid)+' 局</strong><span>进入第二幕 '+fmt(games.length)+' 局 · 第三幕 '+fmt(next)+' 局</span><span>完整通关 '+fmt(m.won)+' 局 · 仅整局计入晋级</span></div>'+
   '<div style="--tint:var(--blue)"><b>从第二幕读档</b><strong>'+fmt(p.drills-count)+' 次</strong><span>进入第三幕 '+fmt(passed)+' 次</span><span>第二幕存档 '+fmt(p.maps-p.maps3)+' 份</span></div>'+
   '<div style="--tint:var(--gold)"><b>从第三幕读档</b><strong>'+fmt(count)+' 次</strong><span>挑战首领 '+fmt(boss)+' 次 · 获胜 '+fmt(win)+' 次</span><span>第三幕存档 '+fmt(p.maps3)+' 份</span></div></div>'+
   '<div class="matched"><b>验证集最佳 · '+selectedName+'</b><p>固定 64 个种子，每局按累计楼层计分，进入第三幕另加 20 分，获胜再加 100 分。未完成局得 0 分。'+(selected?'当前均分 '+fixed(selected.score,2)+'。':'')+'最终测试另用 256 个种子。</p></div>';
  return;
 }
 panel.innerHTML='<div class="panelhead"><h2>第二幕专项训练</h2><span class="note">完整对局与读档练习分开统计</span></div>'+
  '<div class="splitbar">'+mix.map(([color,title,n])=>'<i title="'+title+' · '+fmt(n)+' 步" style="flex:'+n+';background:var(--'+color+')"></i>').join('')+'</div>'+
  '<div class="modules"><div style="--tint:var(--mint)"><b>完整对局</b><strong>'+fmt(m.steps-drill)+' 步</strong><span>进入第二幕 '+fmt(games.length)+' 局 · 挑战首领 '+fmt(bosses)+' 局</span><span>进入第三幕 '+fmt(next)+' 局 · 占完整对局 '+ratio(next,m.valid)+'</span></div>'+
  '<div style="--tint:var(--gold)"><b>读档练习</b><strong>'+fmt(drill)+' 步</strong><span>已结算 '+fmt(p.drills)+' 次 · 进入第三幕 '+fmt(passed)+' 次</span><span>可用存档 '+fmt(p.maps)+' 份 · 校验失败 '+fmt(sum(stats,"rejected"))+' 次</span></div>'+
  '<div style="--tint:var(--blue)"><b>第二幕动作</b><strong>'+ratio(act2,m.steps)+'</strong><span>累计 '+fmt(act2)+' 步 · 含两种起点</span><span>仅完整对局计入晋级和通过率</span></div></div>';
}
function hero(){
 const m=rows.at(-1),p=data.progress,c=data.config.training;
 experts(m);
 practice(m);
 $('course').hidden=!m.course;
 $('algorithm').textContent=c.endgame?'V7 · 分层 PPO':c.practice?'V6 · 分层 PPO':c.hierarchical?'V5 · 分层 PPO':m.course?'V4 · PPO':'Transformer · PPO';
 if(m.course){
  const u=m.course,source=data.config.origin;
  const status=u.games<u.window?'已统计 '+u.games+' / '+u.window+' 局':'最近 '+u.window+' 局';
  $('course').innerHTML='<div><b>'+(c.endgame?'V7 第三幕专项':c.practice?'V6 第二幕专项':c.hierarchical?'V5 分层训练':'V4 课程学习')+'</b><span>'+(source?'起点 '+fmt(source.steps)+' 步 · ':'')+'本实验单独计步</span></div>'+
   '<ol>'+stages.slice(1).map((s,i)=>'<li class="'+(i+1===u.stage?'current':i+1<u.stage?'done':'')+'"><i>'+(i+1<u.stage?'✓':i+1)+'</i>'+s+'</li>').join('')+'</ol>'+
   '<div><b>'+status+' · 成功 '+u.successes+' 局</b><span>'+(u.required?'满 '+u.window+' 局后，成功 '+u.required+' 局可晋级':'最终目标 · 提升通关率')+'</span></div>';
 }
 const active=p.at&&data.time-p.at<(p.phase==='testing'?900:p.phase==='evaluating'?300:100);
 const phase=offline?'idle':(!active&&!['complete','paused','test_failed'].includes(p.phase))?'idle':p.phase;
 $('phase').textContent=({training:'训练中',evaluating:'评估中',testing:'独立测试中',test_failed:'测试中断',starting:'启动中',complete:'已完成',paused:'已暂停',idle:offline?'已记录':p.at?'等待更新':'历史记录'})[phase]||'历史记录';
 $('phase').classList.toggle('idle',!['evaluating','training','starting'].includes(phase));
 $('character').textContent=labels[c.character]||c.character;$('difficulty').textContent='进阶 '+c.ascension;
 $('steps').textContent=fmt(m.steps);$('target').textContent=p.target?'/ '+fmt(p.target)+' 步':'累计训练步数';
 const pct=p.target?Math.min(100,m.steps/p.target*100):0;
 $('fill').style.width=Math.min(pct,100)+'%';$('percent').textContent=p.target?pct.toFixed(2)+'%':'';
 $('fill').closest('.meter').hidden=!p.target;
 const recent=rows.filter(x=>x.at>=p.started).slice(-50);
 const rate=recent.length>=2?(m.steps-recent[0].steps)/(m.at-recent[0].at):m.steps_per_s;
 const clock=[['loop','第 '+fmt(m.update)+' 轮'],['time',p.started?'本次 '+duration(Math.max(0,(p.at||data.time)-p.started)):time(data.updated)+' 更新']];
 if(p.target&&rate>0&&m.steps<p.target&&['training','evaluating'].includes(phase))clock.push(['flag','预计剩余 '+duration((p.target-m.steps)/rate)]);
 $('clock').innerHTML=clock.map(([k,v])=>'<span>'+icon(k,15)+v+'</span>').join('');
 const xs=rows.slice(-28);
 const excluded=records.filter(unverified).length;
 $('cards').innerHTML=card('有效对局','sword','mint',fmt(m.valid),'局','通关 '+fmt(m.won)+' 局'+(excluded?' · 待核实 '+excluded+' 局':''),xs.map(x=>x.finished))
 +card('平均到达层数','layer','blue',fixed(m.overall,2),'层','累计层数 · 全部对局',xs.map(x=>x.floors))
 +card('第一幕通过率','trophy','gold',ratio(m.passed,m.valid),'','进入第二幕 '+fmt(m.passed)+' 局',xs.map(x=>x.pass))
 +card('训练速度','bolt','purple',fixed(m.steps_per_s,0),'步/秒',esc(m.device.toUpperCase())+' · '+c.envs+' 路并行',xs.map(x=>x.steps_per_s));
}
function comparison(){
 if(!models.length){$('compare').innerHTML=empty('该实验还没有固定种子评估');return}
 const top=models.reduce((a,b)=>(a.mean??-1)>=(b.mean??-1)?a:b);
 const shown=models.length<=3?models:[models[0],top!==models[0]&&top!==models.at(-1)?top:models.at(-2),models.at(-1)];
 let best=top.mean,last=models.at(-1);
 $('compare').innerHTML='<div class="note">平均到达层数 · 每组 '+last.runs.length+' 个固定种子</div>'+shown.map((e,i)=>{
 const color=e.mean===best?'mint':i===0?'dim':'blue';
 return '<div class="model" style="--color:var(--'+color+')"><div class="labelrow"><span class="modelname">'+modelTitle(e)+(e.mean===best?'<span class="tag">平均层数最高</span>':'')+'</span><strong>'+fixed(e.mean,2)+' 层</strong></div><span class="rank"><i style="width:'+Math.min(100,100*e.mean/Math.max(17,best))+'%"></i></span></div>'}).join('')
 +'<div class="evalfoot">'+[['最远到达',last.best+' 层'],['首幕通过',ratio(last.pass,last.finished)],['通关率',ratio(last.wins,last.finished)]].map(([k,v])=>'<div><span class="note">'+k+'</span><b>'+v+'</b></div>').join('')+'</div>';
}

function draw(){
 const el=$('chart');if(tab!=='overview'||!rows.length||!el.clientWidth)return;
 const k=$('metric').value,points=rows.slice(range?-range:0).filter(m=>Number.isFinite(m[k]));
 if(points.length<2){el.innerHTML=empty('此区间暂时没有足够的数据');plot=null;return}
 const W=el.clientWidth,H=el.clientHeight,left=48,top=15,right=12,bottom=30;
 const w=W-left-right,h=H-top-bottom,N=points.length;
 const arr=points.map(m=>m[k]),first=points[0].update,last=points.at(-1).update;
 const smooth=arr.map((v,i)=>avg(arr.slice(Math.max(0,i-9),i+1)));
 const min=Math.min(0,...arr),max=Math.max(0,...arr),base=Math.max(.0001,(max-min)/4),ex=10**Math.floor(Math.log10(base)),step=[1,1.25,1.5,2,2.5,3,4,5,6,7.5,8,10].find(x=>x>=base/ex)*ex;
 const lo=Math.floor(min/step)*step,hi=Math.max(lo+4*step,Math.ceil(max/step)*step);
 const x=i=>left+w*(points[i].update-first)/(last-first||1),y=v=>top+h*(hi-v)/(hi-lo);
 const xy=a=>a.map((v,i)=>x(i).toFixed(1)+','+y(v).toFixed(1)).join(' ');
 let grid='',num=W<430?4:6;
 for(let i=0;i<=Math.round((hi-lo)/step);i++){
  let v=lo+i*step,t=y(v);
  grid+='<path stroke="#293748" stroke-dasharray="3 4" d="M'+left+' '+t+'h'+w+'"/><text class="charttext" x="'+(left-10)+'" y="'+(t+4)+'" text-anchor="end">'+(+v.toFixed(5))+'</text>';
 }
 for(let i=0;i<=num;i++){
  grid+='<text class="charttext" x="'+(left+i*w/num)+'" y="'+(H-6)+'" text-anchor="'+(!i?'start':i===num?'end':'middle')+'">'+Math.round(first+(last-first)*i/num)+'</text>';
 }
 el.innerHTML='<svg viewBox="0 0 '+W+' '+H+'"><defs><linearGradient id="fade" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#3ae2ba" stop-opacity=".22"/><stop offset="1" stop-color="#3ae2ba" stop-opacity=".01"/></linearGradient></defs>'+grid+
 '<polygon fill="url(#fade)" points="'+left+','+(top+h)+' '+xy(smooth)+' '+(W-right)+','+(top+h)+'"/><polyline points="'+xy(arr)+'" fill="none" stroke="#54778b" stroke-width="1.4" stroke-linejoin="round"/><polyline points="'+xy(smooth)+'" fill="none" stroke="#57e6bd" stroke-width="2.6" stroke-linejoin="round"/><circle cx="'+x(N-1)+'" cy="'+y(smooth[N-1])+'" r="4" fill="#53e6bc" stroke="#19443d" stroke-width="2"/><g id="hover"></g></svg><div class="tip" hidden></div>';
 plot={points,arr,x,y,smooth,N,W,H,w,h,left,first,last,k};
 el.title='横轴为训练轮次，移动平均取最近 10 个有记录的轮次';
 if(selected!=null)showPoint(selected);
}
function showPoint(i){
 if(!plot)return;
 const {N,W,H,x,y,arr,smooth,k,points}=plot;i=selected=Math.max(0,Math.min(N-1,i));
 const a=x(i),b=y(arr[i]),u=['pass','pass2','wins'].includes(k)?'%':'';
 $('hover').innerHTML='<path d="M'+a+' 10V'+(H-30)+'" stroke="#86a2ba" stroke-dasharray="4 4"/><circle cx="'+a+'" cy="'+b+'" r="4" fill="#92b1cf"/><circle cx="'+a+'" cy="'+y(smooth[i])+'" r="4" fill="#56e1b6"/>';
 const node=$('chart').querySelector('.tip'),format=v=>+v.toFixed(5)+u;
 node.hidden=false;node.innerHTML='第 '+points[i].update+' 轮 · '+fmt(points[i].steps)+' 步<br>原始值　'+format(arr[i])+'<br><b>移动平均　'+format(smooth[i])+'</b>';
 node.style.left=Math.max(0,Math.min(W-node.offsetWidth,a+(a>W*.55?-node.offsetWidth-12:12)))+'px';node.style.top=Math.min(H-node.offsetHeight,Math.max(0,b-60))+'px'
}
$('chart').onpointermove=e=>{
 if(!plot)return;
 const pos=e.clientX-$('chart').getBoundingClientRect().left,v=plot.first+(pos-plot.left)/plot.w*(plot.last-plot.first);
 let i=plot.points.findIndex(p=>p.update>=v);
 if(i<0)i=plot.N-1;else if(i&&v-plot.points[i-1].update<plot.points[i].update-v)i--;
 showPoint(i)
};
$('chart').onpointerleave=()=>{selected=null;if($('hover')){$('hover').innerHTML='';$('chart').querySelector('.tip').hidden=true}};
$('chart').onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();showPoint((selected??(plot.N-1))+(e.key==='ArrowLeft'?-1:1))}else if(e.key==='Escape')$('chart').onpointerleave()};
$('metric').onchange=()=>{selected=null;draw()};
function segments(){
 $('range').innerHTML=[20,100,0].map(i=>'<button data-range="'+i+'" class="'+(i===range?'selected':'')+'">'+(i?'近 '+i+' 轮':'全部')+'</button>').join('');
}
$('range').onclick=e=>{if(e.target.dataset.range!==undefined){range=+e.target.dataset.range;segments();selected=null;draw()}};
segments();new ResizeObserver(()=>draw()).observe($('chart'));
function episTable(group){
 if(!group.length)return empty('没有符合条件的对局');
 return table(['训练轮次','对局种子','到达位置','决策数','累计奖励','战斗数','结果',''],group.map(e=>tr([
 '#'+e.update,'<button class="sub">'+esc(e.seed)+'</button>','第 '+e.act+' 幕 · '+e.floor+' 层',fmt(e.steps),fixed(e.score,2),e.fights?.length??'—',unverified(e)?'待核实':e.truncated?'已截断':e.win?'<span class="green">通关</span>':'<span class="red">战败</span>','<button class="sub">详情</button>'],'data-index="'+e.index+'"')))
}
const courseFilter=document.createElement('label');
$('outcome').add(new Option('待核实','unchecked'));
courseFilter.className='selectbox';
courseFilter.innerHTML='<select id="courseStage" aria-label="课程阶段">'+options({0:'全部阶段',1:'阶段一',2:'阶段二',3:'阶段三'})+'</select>';
$('matches').before(courseFilter);
function matches(){
 const q=$('search').value.trim().toLowerCase().replace(/^#/,'');
 const stage=Number($('courseStage').value);
 return records.filter(e=>(!stage||stage===e.stage)&&(e.seed.toLowerCase().includes(q)||String(e.update)===q)&&({all:true,pass:e.act>1&&!e.truncated&&!unverified(e),win:e.win&&!unverified(e),loss:!e.truncated&&!e.win&&!unverified(e),cut:e.truncated,unchecked:unverified(e)})[$('outcome').value])
}
function bosses(filtered){
 const byName=new Map();let first=0,through=0;
 for(const e of filtered){
  if(e.truncated||unverified(e))continue;
  const seen=new Set();
  for(const f of e.fights||[]){
   if(f.room!=='Boss'||seen.has(f.act))continue;
   seen.add(f.act);
   const key=f.act+'|'+f.enemy,ok=e.act>f.act||e.win;
   const z=byName.get(key)||{act:f.act,enemy:f.enemy,n:0,pass:0,hp:0};
   z.n++;if(ok)z.pass++;z.hp+=f.loss;byName.set(key,z);
   if(f.act===1){first++;if(ok)through++}
  }
 }
 $('bossNote').textContent=first?'首幕遭遇 '+first+' 次 · 通过 '+through+' 次':'按当前筛选结果统计';
 const group=[...byName.values()].sort((a,b)=>a.act-b.act||b.n-a.n);
 $('bossStats').innerHTML=group.length?table(['幕','首领组合','遭遇','通过','通过率','平均掉血'],group.map(z=>tr([z.act,esc(z.enemy||'未知'),z.n,z.pass,ratio(z.pass,z.n),fixed(z.hp/z.n)])))+'<p>只统计有战斗明细的正常结算局。每幕按首次首领战分组，进入下一幕或通关才算通过。表中通过率的分母为遭遇数。</p>':empty('当前筛选下没有首领战记录');
}
function historyPage(){
 const a=matches(),pages=Math.max(1,Math.ceil(a.length/pageSize));
 courseFilter.hidden=!data.config.training.curriculum;
 bosses(a);
 page=Math.max(0,Math.min(page,pages-1));
 $('matches').textContent='共 '+fmt(a.length)+' 局';$('history').innerHTML=episTable(a.slice(page*pageSize,(page+1)*pageSize));
 $('page').textContent=(page+1)+' / '+pages;$('prev').disabled=!page;$('next').disabled=page+1>=pages
}
$('search').oninput=$('outcome').onchange=$('courseStage').onchange=()=>{page=0;historyPage()};
$('next').onclick=()=>{page++;historyPage()};$('prev').onclick=()=>{page--;historyPage()};
document.addEventListener('click',e=>{
 const row=e.target.closest('tr[data-index]');if(!row)return;
 const a=all.episodes[+row.dataset.index];$('detailTitle').textContent='对局 '+a.seed;
 $('details').innerHTML='<p>第 '+a.update+' 轮 · 第 '+a.act+' 幕 '+a.floor+' 层 · '+a.steps+' 次决策 · 奖励 '+fixed(a.score,2)+'</p>'+
 (a.fights?.length?table(['层数','敌人','回合','掉血'],a.fights.map(f=>tr([f.act+' / '+f.floor,esc(f.enemy||f.room),f.rounds,f.loss])))+'<p>掉血为战斗中相邻决策之间生命下降量之和，包含主动扣血，同一步的回复会抵消部分损失。</p>':empty(a.fights?'这局没有完整战斗记录':'此局早于逐场记录功能，暂无战斗明细'));
 if(unverified(a))$('details').insertAdjacentHTML('afterbegin','<p class="red">跨幕记录缺少对应的首领战，已从有效对局、过幕率和首领统计中排除。</p>');
 if(a.experts)$('details').insertAdjacentHTML('afterbegin','<div class="moduleCounts">'+modules.map(([id,name,color])=>'<b style="color:var(--'+color+')">'+name+' '+fmt(a.experts[id])+' 步</b>').join('')+'</div>');
 $('dialog').showModal();
});
$('close').onclick=()=>$('dialog').close();
function evaluationPage(){
 $('evaltable').innerHTML=models.length?table(['训练步数','完成局数','平均层数','通过首幕','通过二幕','通关率','最远层数'],models.map(e=>tr([modelTitle(e),e.finished+' / '+e.runs.length,fixed(e.mean,2),ratio(e.pass,e.finished),ratio(e.pass2,e.finished),ratio(e.wins,e.finished),e.best])))+'<p>'+ (data.config.origin?'起始模型来自 '+fmt(data.config.origin.steps)+' 步检查点，表内步数为新增训练量。':'')+'累计层数按每幕 17 层折算。仅统计正常结算局。训练时按概率采样，评估时固定种子并选择得分最高的动作。</p>':empty('暂无此实验的独立评估');
 const seeds=[...new Set(models.flatMap(e=>e.runs.map(r=>r.seed)))].sort();
 if(data.config.training.endgame){
  const h=data.progress.holdout||[];
  const best=models.at(-1)?.selection?.best;
  $('evaltable').innerHTML+='<section class="matched"><b>权重选择 · 64 个验证种子</b>'+table(['模型','验证均分','完整通关','是否保留'],models.map(x=>tr([modelTitle(x),fixed(x.selection?.score,2),x.wins,x.training_steps===best?.steps?'当前最佳':x.selection?.promoted?'历史最佳':x.selection?.eligible?'已存档':'样本不足'])))+'<p>每局按累计楼层计分，进入第三幕加 20 分，通关再加 100 分。未完成局计零分，至少完成 61 局才可入选。</p></section>';
  $('evaltable').innerHTML+='<section class="matched"><b>独立测试 · '+h.length+' / 4 组</b>'+
    (h.length?table(['模型','训练步数','完成局数','平均层数','进入第三幕','完整通关'],h.map(x=>tr([esc(x.label),fmt(x.steps),x.finished+' / 256',fixed(x.floors,2),x.passed,x.wins]))):'<p>训练结束后自动启动。测试结果不参与选择模型。</p>')+'</section>';
 }
 if(models.length>=2){
  const base=models[0],current=models.at(-1);
  const before=new Map(base.runs.filter(r=>r.status==='finished').map(r=>[r.seed,r]));
  const paired=current.runs.filter(r=>r.status==='finished'&&before.has(r.seed));
  if(paired.length){
   const previous=paired.map(r=>before.get(r.seed));
   const compare=(a,b)=>fixed(a,2)+' → '+fixed(b,2);
   const change=paired.map((r,i)=>floor(r)-floor(previous[i]));
   const n=change.filter(x=>x>0).length,same=change.filter(x=>x===0).length;
   $('evaltable').innerHTML+='<section class="matched"><b>同种子比较 · '+modelTitle(base)+' → '+modelTitle(current)+'</b><p>两次都完成的 '+paired.length+' 局中，'+n+' 局走得更远，'+same+' 局持平，'+(paired.length-n-same)+' 局退步。</p>'+
    '<div class="evalfoot">'+[['平均层数',compare(avg(previous.map(floor)),avg(paired.map(floor)))],['通过首幕',previous.filter(x=>x.act>1).length+' → '+paired.filter(x=>x.act>1).length+' 局'],['通过二幕',previous.filter(x=>x.act>2).length+' → '+paired.filter(x=>x.act>2).length+' 局']].map(([k,v])=>'<div><span class="note">'+k+'</span><b>'+v+'</b></div>').join('')+'</div></section>';
  }
 }
 $('paired').innerHTML=seeds.length?table(['种子',...models.map(modelTitle)],seeds.map(s=>tr([esc(s),...models.map(e=>{let v=e.runs.find(r=>r.seed===s);return v?.status==='finished'?floor(v)+(v.victory?' · 通关':''):v?.status==='error'?'<span class="red" title="'+esc((v.message||'').split('\n')[0])+'">异常</span>':v?.status==='truncated'?'截断':'—'})]))):empty('等待评估记录')
}
function performance(){
 const [one,two]=data.benchmark,b=two.length?two:one,c=data.config.training,m=rows.at(-1);
 $('bench').innerHTML=b.length?table(['并行环境','每秒决策','相对单路','每分钟对局','重置耗时','P95 延迟','初测步/秒'],b.map(a=>tr([a.workers+' 路',fmt(a.steps_per_s),fixed(a.steps_per_s/b[0].steps_per_s,2)+'×',a.games_per_min,a.avg_reset_s+' 秒',a.step_p95_ms+' ms',one.find(z=>z.workers===a.workers)?.steps_per_s??'—'])))+'<p>V2 固定规则策略的本机基准包含进程启动和回收。当前训练还需要推理和梯度更新，速度请以总览为准。</p>':empty('没有基准报告');
 $('runtime').innerHTML='<section class="panel"><h2>本轮运行</h2>'+kv('采样耗时',fixed(m.sample_s,2)+' 秒')+kv('更新耗时',fixed(m.train_s,2)+' 秒')+kv('累计优化器更新',fmt(sum(rows,'optimizer_steps')))+kv('累计剔除动作',sum(rows,'invalid'))+kv('累计截断局',sum(rows,'truncated'))+kv('整局通关率',ratio(m.won,m.valid))+kv('每战掉血 · 可见生命下降量',m.fights?fixed(m.health/m.fights,2)+' / '+fmt(m.fights)+' 战':'无记录')+'</section><section class="panel"><h2>实验配置</h2>'+kv('运行设备',m.device.toUpperCase())+kv('参数量',fmt(data.config.params))+kv('层数 / 注意力头 / 隐藏维度',[c.layers,c.heads,c.width].join(' / '))+kv('并行数 × 采样长度',c.envs+' × '+c.horizon)+kv('学习率',c.lr)+kv('游戏版本',data.config.game.version)+kv('PyTorch',data.config.torch)+'</section>';
 if(all.errors.length)$('runtime').innerHTML+='<section class="panel"><h2>近期异常</h2>'+all.errors.slice(-5).reverse().map(x=>'<div class="issue">第 '+x.update+' 轮 · '+esc(x.message)+'</div>').join('')+'</section>'
}

function render(){
 if(!data||!rows.length)return;
 $('version').textContent='SpirePilot Lab · '+(data.config.training.endgame?'V7':data.config.training.practice?'V6':data.config.training.hierarchical?'V5':data.config.training.curriculum?'V4':'V3');
 $('loading').hidden=true;Object.keys(nav).forEach(k=>$(k).hidden=k!==tab);
 $('stamp').textContent=offline?'离线快照 · '+new Date(data.time*1000).toLocaleString('zh-CN'):'每 5 秒刷新 · '+time(data.time)+' 同步';
 if(tab==='overview'){hero();comparison();$('recent').innerHTML=episTable(records.slice(0,5));draw()}
 if(tab==='episodes')historyPage();
 if(tab==='evaluation')evaluationPage();
 if(tab==='performance')performance();
}
function route(){
 tab=Object.keys(nav).find(k=>location.hash==='#'+k)||'overview';$('title').textContent=nav[tab][0];document.title=nav[tab][0]+' · SpirePilot Lab';
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+tab));render();window.scrollTo(0,0)
}
window.onhashchange=route;route();
$('run').onchange=()=>{requested=$('run').value;page=0;offsets={};selected=null;seq++;busy=false;$('search').value='';$('outcome').value='all';$('courseStage').value='0';refresh()};
$('export').onclick=()=>{
 if(!data)return;
 const dump=tab==='episodes'?matches():tab==='evaluation'?models:tab==='performance'?data.benchmark:{experiment:data.name,config:data.config,metrics:all.metrics,episodes:all.episodes,evaluations:models,errors:all.errors};
 const a=document.createElement('a');a.download=data.name+'-'+tab+'.json';
 a.href=URL.createObjectURL(new Blob([JSON.stringify(dump,null,2)],{type:'application/json'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
};
async function refresh(){
 if(busy)return;
 busy=true;let id=seq;$('refresh').classList.add('spin');
 try{
  let d;
  if(offline)d=JSON.parse(offline.textContent);
  else{
   const q=new URLSearchParams({...offsets,run:requested}),res=await fetch('/api/data?'+q,{cache:'no-store',signal:AbortSignal.timeout(8000)});
   if(!res.ok){if(res.status===400)requested='';throw Error('请求失败 '+res.status)}
   d=await res.json();if(id!==seq)return;
  }
  if(!d.names?.length)throw Error('没有找到训练记录');
  for(const [k,v] of Object.entries(d.streams)){
   if(v.from===0)all[k]=v.rows;else all[k].push(...v.rows);offsets[k]=v.next
  }
  if(!data||d.names.join()!==data.names.join())$('run').innerHTML=options(Object.fromEntries(d.names.map(n=>[n,n])));
  data=d;requested=d.name;$('run').value=requested;$('warning').textContent='';$('dot').className='on';$('network').textContent='实时连接';
  if(!offline&&location.search!=='?run='+encodeURIComponent(d.name))history.replaceState(null,'','?run='+encodeURIComponent(d.name)+location.hash);
  aggregate();render();
   if(offline)$('network').textContent='离线快照';
   else if(d.published)$('network').textContent='同步于 '+new Date(d.published*1000).toLocaleString('zh-CN',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'});
 }catch(e){
  if(id!==seq)return;
  $('warning').textContent='暂时无法更新 · '+e.message+'，5 秒后自动重试。';
  $('dot').className='off';$('network').textContent='连接中断';
  if(data)$('run').value=data.name
 }finally{if(id===seq){busy=false;setTimeout(()=>$('refresh').classList.remove('spin'),340)}}
}
const offline=$('offline');
if(offline){$('run').disabled=true;$('refresh').hidden=true}
else{$('refresh').onclick=refresh;setInterval(refresh,5000)}
refresh();
