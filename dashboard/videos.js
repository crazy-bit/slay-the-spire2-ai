"use strict";
const $=id=>document.getElementById(id), player=$('video');
const rooms={Monster:'普通战',Elite:'精英战',Boss:'首领战',Shop:'商店',Treasure:'宝箱',Event:'事件',RestSite:'休息处',Map:'地图'};
const results={stopped:'已停止',closed:'游戏关闭',shop:'商店测试',loss:'战败',ended:'已结束'};
const date=new Intl.DateTimeFormat('zh-CN',{year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false});
const pad=n=>String(n).padStart(2,'0');
const clock=s=>(s>=3600?Math.floor(s/3600)+':':'')+pad(Math.floor(s/60)%60)+':'+pad(Math.floor(s)%60);
const asset=(item,file)=>'/media/'+item.id+'/'+file;
const node=(type,cls,text)=>{
  const el=document.createElement(type);
  if(cls)el.className=cls;
  if(text!=null)el.textContent=text;
  return el;
};
const when=item=>date.format(item.started*1000);
let current=null,items=[],active=-1,rate=1;
function highlight() {
  if(!current)return;
  const i=current.chapters.findLastIndex(c=>c.at<=player.currentTime+.01);
  if(i===active)return;
  active=i;
  const list=$('chapters');
  Array.from(list.children).forEach((b,j)=>{
    b.classList.toggle('current',j===i);
    b.setAttribute('aria-current',String(j===i));
    if(j===i && !list.matches(':hover') && !list.contains(document.activeElement)){
      const rect=b.getBoundingClientRect(), box=list.getBoundingClientRect();
      if(rect.bottom>box.bottom||rect.top<box.top)list.scrollTop+=rect.top-box.top-10;
    }
  });
}
function select(item){
  if(!item || item.id===current?.id)return;
  current=item; active=-1;
  $('notice').textContent='';
  player.poster=asset(item,'cover.jpg');
  player.src=asset(item,'game.mp4');
  player.playbackRate=rate;
  $('name').textContent=item.model+' · '+item.character+' A'+item.ascension+' · '+item.seed;
  $('facts').textContent=when(item)+'　·　'+item.actions+' 次操作　·　'+item.height+'p / '+item.fps+' fps　·　'+(item.size/1048576).toFixed(1)+' MB';
  $('result').textContent=results[item.status]||'已保存';
  $('download').href=player.src;
  $('download').download=item.model+'-'+item.seed+'-'+item.id.slice(0,8)+'.mp4';
  $('count').textContent='共 '+item.chapters.length+' 层';
  $('chapters').replaceChildren(...item.chapters.map(c=>{
    const button=node('button','chapter');
    button.append(node('strong','','第 '+c.floor+' 层　'+(rooms[c.room]||c.room||'探索')),
                  node('time','',clock(c.at)),node('small','','第 '+c.act+' 幕　·　入场生命 '+c.hp));
    button.onclick=()=>{
      player.currentTime=c.at;
      player.play().catch(()=>{$('notice').textContent='请点击播放器继续播放。';});
    };
    return button;
  }));
  $('chapters').scrollTop=0;
  highlight();
  renderList();
}
function renderList(){
  const q=$('search').value.trim().toLowerCase();
  const list=items.filter(v=>[v.seed,v.model,v.character,when(v),results[v.status]].join(' ').toLowerCase().includes(q));
  $('total').textContent=list.length+' 条';
  $('library').replaceChildren(...list.map(v=>{
    const selected=current?.id===v.id;
    const clip=node('button','clip');
    clip.setAttribute('aria-current',String(selected));
    const preview=node('span','preview'),image=node('img');
    image.loading='lazy';image.alt='';image.src=asset(v,'cover.jpg');
    preview.append(image,node('span','duration',clock(v.duration)));
    if(selected)preview.append(node('span','now','当前录像'));
    const text=node('span','clipText'),row=node('span','titleRow');
    row.append(node('strong','',v.model+' · '+v.seed),node('small','','第 '+v.floor+' 层'));
    text.append(row,node('small','',when(v)+' · '+(results[v.status]||'已保存')+' · '+v.character));
    clip.append(preview,text);
    clip.onclick=()=>{
      if(!selected){location.hash=v.id;select(v);}
      document.querySelector('.cinema').scrollIntoView({block:'nearest'});
    };
    return clip;
  }));
  if(!list.length)$('library').append(node('p','','没有匹配的录像。'));
}
async function load(){
  try{
    const res=await fetch('/api/videos',{cache:'no-store'});
    if(!res.ok)throw Error();
    const data=await res.json();
    if(JSON.stringify(data)===JSON.stringify(items)&&data.length&&current){
      $('notice').textContent='';
      return;
    }
    items=data;
    $('viewer').hidden=!items.length;
    $('notice').textContent=items.length?'':'暂无录像。实测完成后，视频会自动出现在这里。';
    if(items.length){
      select(items.find(v=>v.id===location.hash.slice(1))||items.find(v=>v.id===current?.id)||items[0]);
      renderList();
    }else{player.pause();player.removeAttribute('src');current=null;}
  }catch{$('notice').textContent='无法读取实战录像，请确认看板服务正在运行。';}
}
for(const speed of [.5,1,1.5,2]){
  const b=node('button','',speed+'×');
  b.setAttribute('aria-pressed',String(speed===1));
  b.onclick=()=>{player.playbackRate=speed;};
  $('rates').append(b);
}
player.addEventListener('ratechange',()=>{
  rate=player.playbackRate;
  for(const b of $('rates').children)b.setAttribute('aria-pressed',String(parseFloat(b.textContent)===rate));
});
player.addEventListener('timeupdate',highlight);
player.addEventListener('error',()=>{$('notice').textContent='播放失败，请刷新列表或下载 MP4 查看。';});
window.addEventListener('hashchange',()=>select(items.find(v=>v.id===location.hash.slice(1))||items[0]));
$('refresh').onclick=load;
$('search').oninput=renderList;
load();
setInterval(()=>{if(!document.hidden&&!player.error)load();},15000);
