"""Offline search over alternative boss and elite fights in isolated game hosts."""
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from .env import Env, HostError
from .rl.practice import digest
from .rl.features import incoming


def fork(seed,history,state,payload=None):
    env=Env(max_steps=1800)
    try:
        env.reset(seed,payload)
        for cmd in history:
            if cmd not in env.actions:
                raise HostError("replay command unavailable")
            env.step(env.actions.index(cmd))
        if digest(env.state)!=digest(state):
            raise HostError("branch root differs")
        return env
    except BaseException:
        env.close()
        raise


class Search:
    """Each root is considered at most once. Never feed branch samples back to training."""
    def __init__(self,seed):
        self.seed=seed
        self.history=[]
        self.payload=None
        self.offset=0
        self.seen=set()
        self.line=deque()
        self.log=[]
        self.diverged=0
        self.executed=0

    def remember(self,e):
        s=e.state
        if (s["decision"]=="map_select" and s["context"]["act"] in (2,3)
            and any(c.get("type") in ("Boss","Elite") for c in s["choices"])):
            self.payload=e.export_map()
            self.offset=len(self.history)

    def clone(self,state):
        if self.payload:
            try:
                return fork(self.seed,self.history[self.offset:],state,self.payload)
            except HostError:
                pass
        return fork(self.seed,self.history,state)

    @staticmethod
    def key(s):
        c=s['context']
        return c['act'],c['floor'],c.get('room_type')

    def ready(self,s):
        act,_,room=self.key(s)
        return (s['decision']=='combat_play' and self.key(s) not in self.seen
                and (room=='Boss' or (act>=2 and room=='Elite')))

    def budget(self,s):
        act,_,room=self.key(s)
        return (4,7,12)[act-1] if room=="Boss" else (4 if act==2 else 6)

    def execute(self,e,default):
        if self.line:
            key,cmd=self.line.popleft()
            if key==digest(e.state) and cmd in e.actions:
                self.executed+=1
                return e.actions.index(cmd)
            self.line.clear()
            self.diverged+=1
        return default


def prefer(s,actions,scores,mode,rng):
    """Diverse candidate policies. Only the game determines damage, draws and costs."""
    if mode==0:
        return max(range(len(scores)),key=scores.__getitem__)
    x=scores.copy()
    if s['decision']=="combat_play" and mode in (1,2,4):
        threat=sum(incoming(e) for e in s["enemies"])-s["player"].get("block",0)
        for i,a in enumerate(actions):
            if a["action"]=="use_potion":
                x[i]+=4 if mode==1 else 2
            if a["action"]!="play_card":
                continue
            card=s["hand"][a["args"]["card_index"]]
            stats=card.get("stats") or {}
            damage=stats.get("damage",0)
            block=min(max(0,threat),stats.get("block",0))
            if mode==1:
                x[i]+=.25*block
            if mode==2:
                x[i]+=.15*damage+1.5*(card["type"]=="Power")
            if mode==4:
                x[i]+=2.5*(card["type"]=="Power")+.1*block
            t=a["args"].get("target_index")
            if t is not None:
                foe=s["enemies"][t]
                dmg=next((r.get("total_damage") or r.get("damage") or 0 for r in
                          card.get("damage_by_target") or [] if r["target_index"]==t),damage)
                if dmg>=foe["hp"]+foe.get("block",0):
                    x[i]+=4
                elif len(s["enemies"])>1:
                    x[i]+=.6*(1-foe["hp"]/max(1,foe["max_hp"]))
    if mode>=3:
        x=x+[rng.gammavariate(1, .65 if mode==3 else 1.) for _ in actions]
    return int(x.argmax())


def roll(e,index):
    s,_,done,cut,_=e.step(index)
    if cut:
        raise HostError("branch step limit")
    if done:
        return "win" if s.get("victory") else "death"
    if s["decision"] not in ("combat_play","card_select","bundle_select"):
        if s["decision"] in ("card_reward","map_select","event_choice","rest_site","shop"):
            return "clear"
        raise HostError("unknown battle boundary")
    return None


def search(roots,policy,pool,limit=150):
    """Batch identical-depth game steps. Return plans only when a branch really wins."""
    candidates=[]
    for main,book in roots:
        act,floor,room=book.key(main.state)
        book.seen.add(book.key(main.state))
        book.log.append(dict(act=act,floor=floor,room=room,step=main.steps+1,trials=[],chosen=None))
        count=book.budget(main.state)
        for mode in range(count):
            candidates.append((book,main.state,mode))
    for start in range(0,len(candidates),12):
        group=candidates[start:start+12]
        jobs=[pool.submit(book.clone,s) for book,s,_ in group]
        envs=[]
        try:
            live=[]
            for (book,s,mode),job in zip(group,jobs):
                info=dict(mode=mode,status="limit",steps=0,hp=0)
                book.log[-1]["trials"].append(info)
                try:
                    e=job.result()
                except HostError as ex:
                    info.update(status="error",message=str(ex).splitlines()[0])
                    continue
                envs.append(e)
                live.append((book,e,mode,info,[],random.Random(f"{book.seed}/{mode}/{book.key(s)}")))
            for _ in range(limit):
                if not live:
                    break
                logits=policy([e for _,e,*_ in live])
                jobs=[]
                for (_,e,mode,info,line,rng),vals in zip(live,logits):
                    pick=prefer(e.state,e.actions,vals,mode,rng)
                    line.append((digest(e.state),e.actions[pick]))
                    jobs.append(pool.submit(roll,e,pick))
                pending=[]
                for row,job in zip(live,jobs):
                    book,e,mode,info,line,_rng=row
                    info["steps"]=len(line)
                    try:
                        status=job.result()
                    except HostError as ex:
                        info.update(status="error",message=str(ex).splitlines()[0])
                        continue
                    if not status:
                        pending.append(row)
                        continue
                    p=e.state["player"]
                    info.update(status=status,hp=p["hp"])
                    if status in ("win","clear"):
                        value=(status=="win",p["hp"]+3*len(p.get("potions",[])),-len(line))
                        report=book.log[-1]
                        if report["chosen"] is None or value>report["value"]:
                            report.update(chosen=mode,value=value)
                            book.line=deque(line)
                live=pending
        finally:
            for e in envs:
                e.close()
