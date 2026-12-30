from pathlib import Path
from types import SimpleNamespace
import os,sys,time,json,traceback,argparse
parser=argparse.ArgumentParser()
parser.add_argument("directory",type=Path)
parser.add_argument("--stop-after-shop",action="store_true")
parser.add_argument("--no-video",action="store_true",help="Disable game window recording")
args=parser.parse_args()
here=args.directory.resolve()
lab=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(lab))
os.chdir(lab)
import numpy as np,torch
torch.set_num_threads(1)
from spirelab.v14_eval import RUN,ROOT,read,Strategist
from spirelab.v14_policy import macro
from spirelab.live_policy import tactics
from spirelab.v13_policy import entry
from spirelab.v11_policy import Planner
net=Strategist(ROOT,lambda *x:None)
w=np.array(read(RUN/'test/plan.json')['weights'][0])
print("loaded",RUN,len(w))
labels={}
for group in ('cards','monsters','relics','potions'):
    fp=lab/'engine/localization_eng'/f'{group}.json'
    if fp.exists():labels.update(read(fp))
def augment(x):
    if isinstance(x,list):
        for y in x:augment(y)
    if isinstance(x,dict):
        if x.get('id'):
            name=x['id'].split('.')[-1]
            x['name']=labels.get(name+'.title',labels.get(name+'.name',name.replace('_',' ').title()))
            if name+'.description' in labels:x['description']=labels[name+'.description']
        for y in x.values():augment(y)
leaving=-1
skipped=-1
def decide(x):
    global leaving,skipped
    s=x['s'];a=x['actions'];d=s['decision'];p=s['player'];f=s['context']['total']
    if not a:return
    if d=='nav':
        ranks=[]
        for v in a:
            op=v['action'];args=v['args'];b=args.get('button','')
            rank=-1
            if op=='reward':
                kind=args['kind'];rank=60 if 'Gold' in kind else 50 if 'Relic' in kind else (40 if len(p['potions'])<p['max_potions'] else -1) if 'Potion' in kind else 20
                if 'CardReward' in kind and skipped==f:rank=-1
            if op=='confirm':rank=90
            if op=='open_map':rank=50
            if op=='open_shop' and leaving!=f:rank=45
            if any(y in b for y in ('RelicHolder','RelicBasicHolder','ChestButton','NTreasureButton/Chest','DialogueHitbox','ContinueButton','FtueConfirm')):rank=42
            if 'ProceedButton' in b:rank=4
            if 'SkipButton' in b:rank=1
            ranks.append(rank)
        return int(np.argmax(ranks)) if max(ranks)>0 else None
    k=entry(s)
    if len(a)==1:k=0
    if k is None:
        if d=='combat_play':scores=tactics(s,a,w)
        else:
            e=SimpleNamespace(state=s,actions=a,seed=x['seed'],map=lambda:dict(rows=s['rows']))
            raw=Planner.__call__(net,[e])[0]
            scores=macro(e,raw,w)
        k=int(np.argmax(scores))
    if d=='shop' and a[k]['action']=='leave_room':leaving=f
    if a[k]['action']=='skip_card_reward':skipped=f
    return k
from recording import Recording

prev=None
repeat=0
seen=None
ts=0
def play():
    status="stopped"
    deadline=time.monotonic()+180
    while not any((here/name).exists() for name in ('STOP','done.txt','pause')):
        if video and video.closed.is_set():
            return "closed"
        if video and video.error:
            (here/'STOP').touch()
            raise RuntimeError(video.error)
        if seen is None and time.monotonic()>deadline:
            raise TimeoutError("No game snapshot received")
        tick()
        if args.stop_after_shop and (here/'STOP').exists():
            return "shop"
    if (here/'done.txt').exists():
        reason=(here/'done.txt').read_text(encoding="utf8")
        if reason.startswith("ended "):
            status="loss" if "hp=0/" in reason else "ended"
            time.sleep(1)
    return status

def tick():
    global video,prev,repeat,seen,ts
    time.sleep(.07)
    try:
        path=here/'state.json'
        if not path.exists() or path.stat().st_mtime_ns==ts:return
        stamp=path.stat().st_mtime_ns
        x=read(path)
        ts=stamp
        if seen==(x['session'],x['id']):return
        if not args.no_video and video is None:
            try:
                video=Recording(x)
            except Exception:
                (here/'STOP').touch()
                raise
        if video:
            if video.session!=x['session']:
                (here/'STOP').touch()
                raise RuntimeError("Recording session changed")
            video.observe(x)
        seen=x['session'],x['id']
        s=x['s'];augment(s)
        for j,c in enumerate(s.get('cards',[])):c['index']=j
        for j,c in enumerate(s.get('hand',[])):c['index']=j
        for j,c in enumerate(s.get('enemies',[])):
            c['index']=j
            if not c.get('intents'):c['intents']=[]
        k=decide(x)
        if k is None:print('wait',seen,x['screen'],s.get('ui'));return
        a=x['actions'][k]
        if args.stop_after_shop and s['decision']=='shop' and a['action']=='leave_room':
            print('shop test finished',s['player']['gold'])
            (here/'STOP').touch()
            return
        ident=(x['screen'],s,a)
        repeat=repeat+1 if ident==prev else 0
        prev=ident
        if repeat>=3:print('stalled',seen,x['screen'],a);return
        row=dict(session=x['session'],id=x['id'],index=k)
        print(x['id'],x['screen'],s['context']['total'],s['player']['hp'],a)
        with (here/'trace.jsonl').open('a',encoding='utf8') as file:
            file.write(json.dumps(dict(**row,screen=x['screen'],action=a,actions=x['actions'],s=s),ensure_ascii=False)+'\n')
        tmp=here/'choice.tmp';tmp.write_text(json.dumps(row),encoding='utf8')
        for attempt in range(10):
            try:
                tmp.replace(here/'choice.json')
                if video:video.meta["actions"]+=1
                break
            except PermissionError:
                if attempt==9:raise
                time.sleep(.025)
    except Exception:
        traceback.print_exc()
        if (here/'STOP').exists():raise

video=None
result="stopped"
try:
    result=play()
except KeyboardInterrupt:
    (here/'STOP').touch()
    raise
finally:
    if video:video.finish(result)
