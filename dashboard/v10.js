"use strict";
const $=id=>document.getElementById(id),names=['V9 无搜索','V9 搜索','V10 无搜索','V10 搜索'];
const colors=['#bca7fb','#efbd77','#7eb9ff','#63e2bf'];
const n=x=>x.toLocaleString('en-US'),pct=(u,v)=>v?(100*u/v).toFixed(2)+'%':'—';
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const table=(head,rows)=>`<table><thead><tr>${head.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
let D,page=0,timer,trace;
function fit(){
 function chart(data,color){
  if(data.length<2)return '';
  const lo=Math.min(...data),hi=Math.max(...data);
  const pos=(v,i)=>`${18+450*i/(data.length-1)},${90-74*(v-lo)/(hi-lo||1)}`;
  return `<div class="chart"><svg viewBox="0 0 500 118" role="img" aria-label="训练曲线"><path d="M18 16H468M18 53H468M18 90H468" stroke="#304052"/><polyline points="${data.map(pos).join(' ')}" stroke="${color}" stroke-width="2.3" fill="none"/>${data.map((v,i)=>`<circle cx="${pos(v,i).split(',')[0]}" cy="${pos(v,i).split(',')[1]}" r="${data.length>20?2:4}" fill="${color}"><title>${v.toFixed(4)}</title></circle>`).join('')}<g fill="#a5b4c8" font-size="12"><text x="12" y="112">起点 ${data[0].toFixed(4)}</text><text x="475" y="112" text-anchor="end">末轮 ${data.at(-1).toFixed(4)}</text></g></svg></div>`;
 }
 const f=D.fit,label=['Aeonglass','Queen','Test Subject'];
 $('samples').innerHTML=`<div class="line gap"><span>已采集 ${n(D.maps)} 个地图存档</span><span>${n(D.attempts)} 次对局尝试</span></div>
 <div class="table">${table(['最终首领','首领前存档','正常结束','获胜尝试','至少赢一次的存档'],D.pool.map((p,i)=>[label[i],p.maps,n(p.attempts),n(p.wins),p.solved]))}</div>
 <p>每个首领前存档尝试 24 种打法。开幕和中段存档各跑一次，用于估计构筑价值。练习胜局不计入独立测试。</p>`;
 if(f.experts){
  $('bc').innerHTML=`<h2>三套首领策略</h2><h3 class="gap">验证集动作交叉熵 · 越低越好</h3>
   <div class="table">${table(['对象','原模型','微调后','决策权重'],f.experts.map((e,i)=>[label[i],e.start.loss.toFixed(4),e.best.loss.toFixed(4),pct(e.mix,1)]))}</div>
   <p>每个存档最多保留四条高分轨迹，完整获胜的训练权重更高。验证交叉熵未改善时保留原策略。</p>
   <div class="note muted">训练 ${n(f.experts.reduce((t,x)=>t+x.start.train,0))} 条　·　验证 ${n(f.experts.reduce((t,x)=>t+x.start.valid,0))} 条</div>`;
 }else $('bc').textContent='等待首领模型训练完成';
 if(D.build.length){
  const a=D.build,b=f.build||a.at(-1);
  $('build').innerHTML=`<h2>卡组与遗物组合</h2><h3 class="gap">局面价值均方误差 · 越低越好</h3>
    <div class="big up">${b.loss.toFixed(4)}　<small>按楼层平均预测 ${b.baseline.toFixed(4)}</small></div>
    ${chart(a.map(z=>z.loss),colors[3])}
    <p>选中第 ${b.epoch} 轮。评分优先考虑最终通关，再考虑战斗进展。</p>
    ${f.seeds?`<p class="note">训练 ${n(f.maps[0])} 个存档，验证 ${n(f.maps[1])} 个存档，分别来自 ${f.seeds[0]} 和 ${f.seeds[1]} 个来源种子。</p>`:''}`;
 }else $('build').textContent='等待构筑价值训练完成';
 $('audit').innerHTML=(D.complete?`<div class="table">${table(['最终首领战','实际到达','全部分支未获胜','主局通关'],D.bosses.map((b,i)=>[names[i*2+1],b.total,b.stuck,b.wins]))}</div>`:'')+
 (D.verified.verified?`<p class="note">逐步核验通过 ${D.verified.verified.length} 场完整通关。可在回放中按策略和种子查看。</p>`:'');
}
function stats(){
 $('hero').innerHTML=D.groups.map((g,i)=>`<article><h3 style="color:${colors[i]}">${names[i]}</h3><div class="num">${pct(g.wins.length,g.total)}<small>${g.wins.length} / ${g.total} 通关</small></div><p>完成 ${g.finished} 局　·　中断 ${g.errors.length} 局</p></article>`).join('');
 const r=D.paired,t=D.trials;
 $('scope').textContent=r.length?`${r.length} 个共同完成的种子`:'评估进行中';
 if(r.length){
  const rows=names.map((s,i)=>{
   const a=r.map(d=>d[i+1]),count=fn=>a.filter(fn).length;
   return [`<span style="color:${colors[i]}">${s}</span>`,(a.reduce((sum,z)=>sum+z[0],0)/a.length).toFixed(2),count(z=>z[1]>=2),count(z=>z[1]>=3),count(z=>z[3]),count(z=>z[4]),pct(count(z=>z[4]),a.length)];
  });
  const delta=r.map(x=>x[4][0]-x[3][0]),ns=[delta.filter(d=>d>0).length,delta.filter(d=>!d).length,delta.filter(d=>d<0).length];
  $('results').innerHTML=`<div class="table">${table(['策略','平均累计楼层','进入第二幕','进入第三幕','最终首领','通关','通关率'],rows)}</div>
  <h3>V10 开启搜索前后的楼层差</h3><div class="bar">${ns.map((x,i)=>`<i style="width:${100*x/r.length}%;background:${['#63e2bf','#55657b','#fa8d83'][i]}"></i>`).join('')}</div>
  <div class="line"><span class="up">走得更远 ${ns[0]}</span><span class="muted">同层 ${ns[1]}</span><span class="down">走得更近 ${ns[2]}</span></div>`;
 }
 $('trial').innerHTML=`<p class="note">在 ${n(t.roots)} 场 V10 战斗尝试了 ${n(t.tested)} 条分支，其中 ${t.failed} 条异常或超限。${t.planned} 场找到获胜方案，共执行 ${n(t.executed)} 步，状态不一致时放弃计划 ${t.diverged} 次。</p>`;
 $('errors').innerHTML=D.groups.map((g,i)=>g.errors.map(e=>`<p class="warn">${names[i]}　${esc(e.seed)} · ${esc(e.message)}</p>`).join('')).join('')||'<p>没有中断记录</p>';
}
function detail(){
 const filter=$('filter').value.trim().toUpperCase(),k=$('kind').selectedIndex;
 const rows=D.paired.filter(x=>x[0].includes(filter)&&[true,x.slice(1).some(z=>z[4]),x[4][0]>x[3][0],x[4][0]<x[3][0],x[4][3]][k]);
 page=Math.min(page,Math.max(0,Math.ceil(rows.length/12)-1));
 const show=z=>z[4]?'<span class="up">通关</span>':`${z[1]} 幕 ${z[2]} 层${z[3]?' · 首领':''}`;
 $('detail').innerHTML=table(['种子',...names,'搜索楼层差'],rows.slice(page*12,page*12+12).map(([s,prior,a,b,c])=>{
  const d=c[0]-b[0];
  return [`<span class="mono">${esc(s)}</span>`,show(prior),show(a),show(b),show(c),`<span class="${d>0?'up':d<0?'down':'muted'}">${d>0?'+':''}${d}</span>`];
 }));
 $('page').textContent=rows.length?`${page*12+1} – ${Math.min(page*12+12,rows.length)} / ${rows.length} 个种子`:'没有符合条件的种子';
 $('back').disabled=page===0;$('forward').disabled=page*12+12>=rows.length;
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
function move(i){
 const a=trace.rows;
 const [id,act,floor,room,round,hp,after,text,orig,foes]=a[Math.max(0,Math.min(i-1,a.length-1))];
 $('scrub').value=id;
 $('pos').textContent=`第 ${id} / ${a.length} 步`;
 $('prev').disabled=id===1;$('next').disabled=id===a.length;
 if(id===a.length)stop();
 const where=({Monster:'普通战',Boss:'首领',Elite:'精英',Shop:'商店',RestSite:'休息',Event:'事件',Treasure:'宝箱'})[room]||room||'地图';
 $('step').innerHTML=`<div class="line"><small>第 ${act} 幕　${floor} 层　·　${esc(where)} ${round?' / 第 '+round+' 回合':''}</small><span class="${after<hp?'down':'up'}">生命 ${hp} → ${after}</span></div><div class="big">${esc(text)}</div>
 ${orig?`<div style="color:#c6a3ff">原选择　${esc(orig)}</div>`:''}<small>${foes.map(([name,h])=>`${esc(name)}　${h} HP`).join('　 · 　')}</small>`;
 $('cursor').setAttribute('x1',1000*id/a.length);$('cursor').setAttribute('x2',1000*id/a.length);
}
function pairedReplay(){
 const side=trace.group%2;
 const indices=[side,side+2].map(g=>D.traces.findIndex(t=>t.group===g&&t.seed===trace.seed));
 $('duel').hidden=indices.some(i=>i<0);
 if($('duel').hidden)return;
 const pair=indices.map(i=>D.traces[i]);
 const diff=pair[0].rows.findIndex((r,i)=>r[7]!==pair[1].rows[i]?.[7]);
 const changed=diff>=0&&diff<pair[1].rows.length;
 $('matchTitle').textContent=trace.seed+' · 同种子对照';
 $('pairTable').innerHTML=table(['策略',changed?'第 '+(diff+1)+' 步首次不同操作':'开局操作','首领战起始生命','总步数','结算生命','结果'],pair.map(t=>{
   const b=t.rows.find(x=>x[1]===3&&x[3]==='Boss'&&x[9].length);
   return ['<span style="color:'+colors[t.group]+'">'+names[t.group]+'</span>',esc(t.rows[changed?diff:0][7]),b?b[5]:'—',t.rows.length,t.rows.at(-1)[6],t.win?'通关':'战败'];
 }));
 ['compareOld','compareNew'].forEach((id,j)=>{
   $(id).textContent='查看 '+(j?'V10':'V9')+(changed?' 第 '+(diff+1)+' 步':' 首领战');
   $(id).onclick=()=>{$('game').selectedIndex=indices[j];replay();if(changed)move(diff+1)};
 });
}
function replay(){
 stop();trace=D.traces[$('game').selectedIndex];
 pairedReplay();
 const a=trace.rows,top=Math.max(...a.map(x=>Math.max(x[5],x[6])),1);
 const pts=a.map(x=>`${(1000*x[0]/a.length).toFixed(1)},${(99-94*x[6]/top).toFixed(1)}`).join(' ');
 const marks=a.filter(x=>x[8]).map(x=>`<circle cx="${1000*x[0]/a.length}" cy="103" r="2.5" fill="#c6a3ff"/>`).join('');
 $('track').innerHTML=`<svg viewBox="0 0 1000 108" preserveAspectRatio="none" aria-label="生命值轨迹"><polygon points="0,99 ${pts} 1000,99" fill="#183738"/><polyline points="${pts}" fill="none" stroke="#63e2bf" stroke-width="2" vector-effect="non-scaling-stroke"/>${marks}<line id="cursor" y1="0" y2="108" stroke="#f7ca7c" stroke-width="2"/></svg>`;
 $('scrub').max=a.length;
 const boss=a.find(x=>x[1]===3&&x[3]==='Boss')?.[0]||1;
 $('boss').onclick=()=>{stop();move(boss)};move(boss);
}
async function load(){
 try{
  const offline=$('data');
  if(offline)D=JSON.parse(offline.textContent);
  else{
   const response=await fetch('/api/v10',{cache:'no-store'});
   if(!response.ok)throw Error('HTTP '+response.status);
   D=await response.json();
  }
  $('error').textContent='';
  $('state').textContent=D.complete?`${D.groups[0].total} 个种子 · 评估完成`:'数据更新中';
  stats();fit();
  $('games').hidden=!D.paired.length;detail();
  $('replay').hidden=!D.traces.length;
  if(D.traces.length){
   $('game').innerHTML=D.traces.map((t,i)=>`<option value="${i}">${names[t.group]} · ${esc(t.seed)} · ${t.win?'通关':'最终首领战败'}</option>`).join('');
   const highlighted=D.traces.findIndex(t=>t.group===2&&t.win&&D.traces.some(b=>b.group===0&&t.seed===b.seed));
   if(highlighted>=0)$('game').selectedIndex=highlighted;
   replay();
  }
 }catch(e){$('error').textContent='读取失败，请检查训练文件。 '+e.message;$('state').textContent='未加载'}
}
$('game').onchange=replay;
$('track').onclick=e=>{stop();move(Math.ceil((e.clientX-$('track').getBoundingClientRect().left)*trace.rows.length/$('track').clientWidth))};
$('play').onclick=()=>{
 if(timer)return stop();
 if(+$('scrub').value===trace.rows.length)move(1);
 timer=setInterval(()=>move(+$('scrub').value+1),650);$('play').textContent='暂停';
};
$('scrub').oninput=()=>{stop();move(+$('scrub').value)};
for(const [key,value] of [['prev',-1],['next',1],['start',0],['end',Infinity]]){
 $(key).onclick=()=>{stop();move(value===0?1:+$('scrub').value+value)};
}
$('filter').oninput=$('kind').onchange=()=>{page=0;detail()};
$('back').onclick=()=>{page--;detail()};$('forward').onclick=()=>{page++;detail()};
if(!$('data')){$('refresh').hidden=$('home').hidden=$('prior').hidden=false;$('refresh').onclick=load}
load();
