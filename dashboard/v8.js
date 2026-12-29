"use strict";
const $=id=>document.getElementById(id),names=['V7 基线','V8 融合','V8 融合＋搜索'];
const colors=['#efbd77','#7eb9ff','#63e2bf'];
const n=x=>x.toLocaleString('en-US'),pct=(u,v)=>v?(100*u/v).toFixed(2)+'%':'—';
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const table=(head,rows)=>`<table><thead><tr>${head.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
let D,page=0,timer,trace;
function fit(){
 const f=D.fit;
 $('samples').innerHTML=f.episodes?`<div class="table">${table(['来源','有效对局','成功','用途'],[['第一幕起步',n(f.full),f.wins,'完整路线'],['后期存档',n(f.episodes-f.full),f.practice_wins,'后期决策']])}</div>
 <p>训练用 ${f.training_seeds} 个种子，验证用 ${f.validation_seeds} 个种子。每个种子的不同起点都在同一组。后期存档可能重复使用，练习通关单独统计。</p>
 <div class="bar">${f.role_counts.map((v,i)=>`<i style="width:${v*100/f.actions[0]}%;background:${colors[i]}"></i>`).join('')}</div>
 <div class="line">${f.role_counts.map((x,i)=>`<span style="color:${colors[i]}">${['战斗','构筑','路线'][i]}　${n(x)}</span>`).join('')}<small>训练决策共 ${n(f.actions[0])} 次</small></div>`:'<p>训练统计生成中</p>';
 for(const key of ['bc','deck']){
  const a=D[key],bc=key==='bc';
  if(!a.length)continue;
  const losses=a.map(x=>x.loss),min=Math.min(...losses),max=Math.max(...losses);
  const b=a.slice(bc&&a.length>1?1:0).reduce((u,v)=>u.loss<v.loss?u:v);
  const x=i=>18+450*i/Math.max(a.length-1,1),y=v=>90-74*(v-min)/(max-min||1);
  const points=a.map((z,i)=>`${x(i)},${y(z.loss)}`).join(' '),tone=bc?colors[2]:colors[1];
  $(key).innerHTML=`<h2>${bc?'成功片段模仿':'卡组与局面价值'}</h2><h3 class="gap">验证集交叉熵 · 越低越好</h3>
  <div class="big" style="color:${tone}">${b.loss.toFixed(4)}　<small>选中第 ${b.epoch} 轮</small></div>
  <div class="chart"><svg viewBox="0 0 490 126" role="img" aria-label="验证损失">
  <path d="M18 16H468M18 53H468M18 90H468" stroke="#304052" fill="none"/>
  <polyline fill="none" stroke-width="2.5" stroke="${tone}" points="${points}"/>
  ${a.map((z,i)=>`<circle cx="${x(i)}" cy="${y(z.loss)}" r="${z===b?5:3}" fill="${z===b?'white':tone}"><title>第 ${z.epoch} 轮　${z.loss.toFixed(4)}</title></circle>`).join('')}
  <g fill="#9eaec3" font-size="13"><text x="12" y="117">第 ${a[0].epoch} 轮</text><text x="474" y="117" text-anchor="end">第 ${a.at(-1).epoch} 轮</text></g></svg></div>
  <p>${bc?`动作准确率从 ${pct(a[0].accuracy,1)} 变为 ${pct(b.accuracy,1)}。第 0 轮是 V7 起点。`:`预测接下来五层内存活或通关。Brier 分数 ${b.brier.toFixed(4)}，固定概率基线为 ${b.constant_brier.toFixed(4)}，越低越好。`}</p>
  <p class="note">${f.episodes?`训练 ${n((bc?f.actions:f.maps)[0])} 条　·　验证 ${n((bc?f.actions:f.maps)[1])} 条`:''}</p>`;
 }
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
  const delta=r.map(x=>x[3][0]-x[2][0]),ns=[delta.filter(d=>d>0).length,delta.filter(d=>!d).length,delta.filter(d=>d<0).length];
  $('results').innerHTML=`<div class="table">${table(['策略','平均累计楼层','进入第二幕','进入第三幕','最终首领','通关','通关率'],rows)}</div>
  <h3>开启搜索后，和单用融合策略相比</h3><div class="bar">${ns.map((x,i)=>`<i style="width:${100*x/r.length}%;background:${['#63e2bf','#55657b','#fa8d83'][i]}"></i>`).join('')}</div>
  <div class="line"><span class="up">走得更远 ${ns[0]}</span><span class="muted">同层 ${ns[1]}</span><span class="down">走得更近 ${ns[2]}</span></div>`;
 }
 $('trial').innerHTML=`<p class="note">在 ${n(t.roots)} 场首领或精英战尝试了 ${n(t.tested)} 条分支，其中 ${t.failed} 条异常或超限。${t.planned} 场找到获胜方案，共执行 ${n(t.executed)} 步，状态不一致时放弃计划 ${t.diverged} 次。</p>`;
 $('errors').innerHTML=D.groups.map((g,i)=>g.errors.map(e=>`<p class="warn">${names[i]}　${esc(e.seed)} · ${esc(e.message)}</p>`).join('')).join('')||'<p>没有中断记录</p>';
}
function detail(){
 const filter=$('filter').value.trim().toUpperCase(),k=$('kind').selectedIndex;
 const rows=D.paired.filter(x=>x[0].includes(filter)&&[true,x.slice(1).some(z=>z[4]),x[3][0]>x[2][0],x[3][0]<x[2][0],x[3][3]][k]);
 page=Math.min(page,Math.max(0,Math.ceil(rows.length/12)-1));
 const show=z=>z[4]?'<span class="up">通关</span>':`${z[1]} 幕 ${z[2]} 层${z[3]?' · 首领':''}`;
 $('detail').innerHTML=table(['种子',...names,'搜索楼层差'],rows.slice(page*12,page*12+12).map(([s,a,b,c])=>{
  const d=c[0]-b[0];
  return [`<span class="mono">${esc(s)}</span>`,show(a),show(b),show(c),`<span class="${d>0?'up':d<0?'down':'muted'}">${d>0?'+':''}${d}</span>`];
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
function replay(){
 stop();trace=D.traces[$('game').selectedIndex];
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
   const response=await fetch('/api/v8',{cache:'no-store'});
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
if(!$('data')){$('refresh').hidden=$('home').hidden=false;$('refresh').onclick=load}
load();
