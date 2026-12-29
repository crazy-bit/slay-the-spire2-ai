// An original, seeded pixel landscape. Fixed logical resolution keeps pixels sharp.
(()=>{
const canvas=document.querySelector('#scene'),g=canvas.getContext('2d'),W=800,H=134;
let seed=36128;
const r=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296);
function box(x,y,w,h,c){g.fillStyle=c;g.fillRect(Math.floor(x),Math.floor(y),Math.ceil(w),Math.ceil(h))}
function poly(a,c){for(let y=0;y<H;y++){
 const xx=[];for(let i=0;i<a.length;i+=2){let k=(i+2)%a.length,ay=a[i+1],by=a[k+1];
 if((ay<=y&&by>y)||(by<=y&&ay>y))xx.push(Math.round(a[i]+(y-ay)*(a[k]-a[i])/(by-ay)))}
 xx.sort((a,b)=>a-b);for(let k=0;k<xx.length;k+=2)box(xx[k],y,xx[k+1]-xx[k],1,c)
}}
function grad(x,y,d,stops){let v=g.createRadialGradient(x,y,0,x,y,d);stops.forEach((c,i)=>v.addColorStop(i/(stops.length-1),c));g.fillStyle=v;g.fillRect(0,0,W,H)}
let sky=g.createLinearGradient(0,0,0,H);['#101c35','#204465','#45858e','#9bc0a9','#397689'].forEach((c,i)=>sky.addColorStop(i/4,c));g.fillStyle=sky;g.fillRect(0,0,W,H)
grad(638,66,128,['#ffe3a992','#f8ce8344','#5abbb900'])
for(let i=0;i<205;i++){const x=270+r()*535,y=r()*66;box(x,y,1,1,r()<.76?'#aae0dd93':'#fff2ba');if(r()>.963){box(x-1,y,3,1,'#b8fffb');box(x,y-2,1,5,'#c8f4ff')}}
for(let y=-29;y<=29;y++){let w=Math.round(Math.sqrt(850-y*y));box(638-w,y+48,w*2,1,y<6?'#ffedb0':y<14?'#fbe4ab':'#f6d89c')}
function cloud(x,y,w,h,c){
 for(let i=0;i<15;i++){let dx=r()*w,dy=Math.sin(dx/w*Math.PI)*h*r();box(x+dx,y-dy,w*.28,dy+1,c)}
 for(let i=0;i<10;i++)box(x+r()*w-w*.25,y+r()*6,w*r()*.6,1,c)
}
for(let i=0;i<30;i++){let x=300+r()*500,y=15+r()*66;cloud(x,y,18+r()*54,2+r()*6,y<32?'#42719252':'#9ed7c648')}
cloud(581,57,32,2,'#f4dcae88');cloud(661,39,48,3,'#98c4bc77');
for(let l=0;l<3;l++){
 let Y=[92,105,125][l], col=['#416d7c','#28506a','#142f47'][l];
 for(let i=0;i<20;i++){
 const x=280+i*30+r()*14,h=(12+r()*18)*(1+Math.abs(x-624)/180),w=16+r()*30,y=Y-h;
 poly([x-w*1.7,Y+10,x-w*.6,y+h*.42,x-w*.35,y+h*.3,x,y,x+w*.42,y+h*.47,x+w*.5,y+h*.48,x+w,Y+10],col)
 poly([x,y,x+w*.4,y+h*.47,x+w*.13,y+h*.4,x+w*.18,y+h*.55,x-2,y+h*.31,x-5,y+h*.38],['#659499','#386781','#23516a'][l])
 }
 if(l<2){box(250,Y,560,40,col);for(let i=0;i<54;i++)box(330+r()*500,Y+r()*9,r()*30,1,'#8bc8be27')}
}
function pine(x,y,h,c){
 box(x-1,y-h,2,h,c)
 for(let i=1;i<h*.91;i+=2){let w=Math.round(i*(.11+.13*r()));box(x-w,y-h+i,w*2+1,2,c);if(w>1)box(x-w+1,y-h+i+2,w*2-1,1,c)}
}
for(let i=0;i<170;i++){
 let x=390+r()*420,y=117+Math.sin(x/17)*8+(r()*8);
 pine(x,y,4+r()*12,'#14394a')
}
const ink='#0c1b30',lit='#27465a',roof='#11263c',gold='#ffc466';
function tower(x,b,w,h,spire){
 const y=b-h;
 box(x-w,y,w*2,h,ink);box(x-w+1,y,Math.ceil(w*.67),h,lit);box(x-w,y,1,h,'#64817c');
 for(let i=0;i<h/4;i++)box(x-w+r()*w,y+r()*h,1+r()*2,1,'#0b20387a')
 for(let k=4;k<h;k+=8)for(let j=2;j<w*2-1;j+=4)if(r()<.65)box(x-w+j,y+k,1,2,r()<.45?gold:'#081629')
 box(x-w-1,y-1,2*w+2,3,ink);box(x-w-1,y-1,w,1,'#66857d')
 if(spire){
 poly([x-w-2,y,x-2,y-spire*.48,x,y-spire,x+2,y-spire*.48,x+w+2,y],roof)
 poly([x-w-2,y,x,y-spire,x-2,y-4],lit)
 box(x,y-spire-3,1,5,ink)
 }else for(let i=-w;i<w;i+=3)box(x+i,y-3,2,4,ink)
}
poly([555,137,572,118,601,108,616,87,632,80,662,77,686,102,735,121,760,140],ink)
tower(616,101,5,19,12);tower(663,94,6,27,18);tower(651,92,9,46,25);tower(637,86,5,36,17)
tower(626,99,6,29,0);tower(679,106,4,22,12);tower(645,98,13,28,0);
tower(653,70,4,19,12);tower(645,79,6,24,20);tower(632,95,4,15,9);
box(651,10,1,14,ink);poly([651,10,644,12,634,10,637,13,633,15,642,16,651,14],'#b04c39');
box(641,81,5,10,'#ffa856');box(642,80,3,10,'#ffda7d');box(639,91,10,1,gold)
for(let i=0;i<42;i++){
 let y=92+i,x=644+Math.sin(i*.24)*(.7*i+3)-i*.5;
 box(x,y,5+i*.2,1,i%3?'#da8551':'#754941');box(x+1,y,2+i*.1,1,i%2?'#ffd67e':'#f9ab5d')
}
for(const [x,y] of [[589,40],[597,36],[599,44],[685,24],[573,45]]){
 box(x-2,y,2,1,ink);box(x,y+1,1,1,ink);box(x+1,y-1,2,1,ink)
}
for(let i=0;i<54;i++){let x=685+r()*120;pine(x,141-(x-685)*.34+r()*10,8+r()*27,ink)}
for(let i=0;i<18;i++)pine(736+r()*72,136,32+r()*64,'#091725')
poly([300,136,349,99,396,84,423,87,451,100,498,105,529,102,539,105,562,106,570,110,560,117,563,122,576,134], '#091625')
for(let i=0;i<48;i++)pine(286+r()*188,114,15+r()*59,'#0c1b2d')
for(let i=0;i<58;i++){let x=436+r()*134;box(x,106+Math.sin(x*.08)*2+r()*4,1+r()*7,1+r()*2,r()>.5?'#356059':'#1d4346')}
for(let i=0;i<60;i++)box(480+r()*78,112+r()*22,2+r()*6,1+r()*3,'#183343')
for(let i=0;i<25;i++)box(470+r()*63,103-r()*4,1,3+r()*4,'#142938')
/* A lone traveller, facing the lit keep. */
poly([529,83,536,85,533,96,536,104,531,104,528,96,525,105,520,105,524,94,523,87], '#081424')
box(527,74,7,8,'#0b1b2c');box(529,73,4,1,'#152337');box(532,75,2,4,'#e3a36b');box(533,80,2,4,'#284359')
poly([529,80,535,81,538,88,535,95,527,90],'#142635')
box(535,83,2,6,'#db9248');box(536,86,2,4,'#f8cd88');box(535,91,2,2,'#c6ac80')
poly([535,81,525,79,514,83,503,83,493,80,502,87,491,90,506,91,515,88,510,96,525,92,530,86],'#8e3431')
poly([533,81,526,79,514,82,505,83,496,81,504,86,515,86,525,83,532,84],'#ff6b42')
poly([530,83,524,84,515,88,511,94,519,90,525,89],'#d7482d')
poly([537,92,539,91,548,102,545,101],'#c8c8b5');box(535,93,6,1,'#bf8c52')
for(let i=0;i<38;i++){const x=458+r()*69,y=74+r()*42;box(x,y,1,1,r()<.45?'#ffa743':'#d16542')}
})();
