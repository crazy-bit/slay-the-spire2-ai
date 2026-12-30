"use strict";
const $=id=>document.getElementById(id);
let records=[],page=0;
const label={pilot:'试跑',smoke:'搜索自检',tune:'搜索调参',validation:'验证',test:'正式测试'};
const name=s=>label[s]||s.replace(/^train(\d+)$/,(_,n)=>'训练第 '+(+n+1)+' 轮');
const pct=(w,n)=>n?(100*w/n).toFixed(2)+'%':'—';
function table(id,labels,rows){
  const t=document.createElement('table');
  const header=t.createTHead().insertRow();
  for(const k of labels){
    const h=document.createElement('th'); h.textContent=k; header.append(h);
  }
  const body=t.createTBody();
  for(const values of rows){
    const row=body.insertRow();
    for(const v of values){
      const c=row.insertCell();c.textContent=v??'—';
      if(v==='通关') c.className='up';
    }
  }
  $(id).replaceChildren(t);
}
function games(){
  const term=$('filter').value.toUpperCase().trim(),scope=$('scope').value;
  const list=records.filter(g=>g.seed.includes(term)&&({all:true,win:g.search,plain:g.plain,lost:!g.search})[scope]);
  const max=Math.max(0,Math.ceil(list.length/15)-1);
  page=Math.max(0,Math.min(page,max));
  table('games',['种子','直打','搜索','幕','层','路线','战斗分支'],list.slice(15*page,15*page+15).map(g=>
    [g.seed,g.plain?'通关':'—',g.search?'通关':g.status==='finished'?'未通关':'中断',g.act,g.floor,g.routes,g.trials]));
  $('page').textContent='共 '+list.length+' 局　·　第 '+(page+1)+' / '+(max+1)+' 页';
  $('prev').disabled=!page;$('next').disabled=page>=max;
}
function render(data){
  records=data.games.sort((a,b)=>a.seed.localeCompare(b.seed));
  const test=data.arms.find(r=>r.stage==='test'),n=records.length;
  const w=test?.search.wins||0,g=test?.plain.wins||0;
  $('hero').innerHTML=[['测试进度',n+'<small> / 1,000</small>','独立种子'],['直打通关',g,pct(g,n)+' · 一次决策轨迹'],
    ['最终首领',test?.search.boss||0,'搜索后到达'],['离线搜索通关',w,pct(w,n)+' · 按已记录种子计算']].map(([title,v,detail])=>
      '<article><h3>'+title+'</h3><div class="num">'+v+'</div><p>'+detail+'</p></article>').join('');
  $('state').textContent=test?.success?'复核通过':n<1000?'测试记录更新于 '+new Date().toLocaleTimeString():'已跑完 1,000 局';
  $('goal').textContent='完整测试至少通关 30 局';
  $('bars').innerHTML='<div class="bar"><i style="width:'+Math.min(100,n/10)+'%;background:var(--blue)"></i></div>'+
    '<div class="line"><p>已记录 '+n+' / 1,000 个种子</p><p>搜索通关 '+w+' / 30 局</p></div>'+
    '<div class="bar"><i style="width:'+Math.min(100,w*100/30)+'%;background:var(--mint)"></i></div>';
  $('proof').textContent=test?.verified?'独立回放通过 '+test.verified+' 局，关闭搜索后重新决策通关 '+test.repeats+' 局。':
    '每场胜局先按动作回放。全组结束后再次复核，并在直打胜局上重跑策略。';
  const cols=['对局数','正常结束','第三幕','最终首领','通关','通关率'];
  const metrics=r=>[r.count,r.completed,r.act3,r.boss,r.wins,pct(r.wins,r.count)];
  table('arms',['样本','打法',...cols],data.arms.flatMap(r=>[['plain','直打'],['search','离线搜索']].map(([k,v])=>[name(r.stage),v,...metrics(r[k])])));
  $('cost').textContent='正式测试累计探索 '+(test?.routes||0)+' 条路线，额外尝试 '+(test?.trials||0)+' 个战斗分支。';
  table('logs',['策略','阶段',...cols],data.logs.map(r=>['V'+r.version,name(r.stage),...metrics(r)]));
  games();
}
async function refresh(){
  try{
    const r=await fetch('/api/v13',{cache:'no-store'});
    if(!r.ok) throw Error();
    render(await r.json());
  }catch{$('state').textContent='暂时无法更新，请检查看板服务';}
}
$('refresh').onclick=refresh;
$('filter').oninput=$('scope').onchange=()=>{page=0;games();};
$('prev').onclick=()=>{page--;games();};$('next').onclick=()=>{page++;games();};
refresh();setInterval(refresh,30000);

