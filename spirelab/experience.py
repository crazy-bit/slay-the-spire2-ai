"""V8 demonstration collection. No validation or test seeds are accepted."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import random
import numpy as np
import torch
from .env import Env, HostError
from .rl.features import bucket
from .rl.ppo import Policy, observe, collate
from .rl.practice import digest
from .train import load,game_info,append


def height(s):
    return (s["context"]["act"]-1)*17+s["context"]["floor"]


def deck_features(s, extra=None):
    p=s["player"]
    cards=list(p["deck"])
    if extra is not None:
        cards.append(extra)
    x=np.zeros(544,np.float32)
    a=s["context"]
    x[:8]=[a["act"]/3,a["floor"]/17,p["hp"]/100,p["max_hp"]/100,
           p["gold"]/300,len(cards)/30,len(p.get("relics",[]))/20,len(p.get("potions",[]))/3]
    for c in cards:
        k=c.get("id") or c.get("name","")
        x[32+bucket(k)%384]+=.5
        x[8+{"Attack":0,"Skill":1,"Power":2}.get(c.get("type"),3)]+=.1
        x[12+min(4,max(0,int(c.get("cost") or 0)))]+=.1
        x[17]+=.1*bool(c.get("upgraded"))
        for j,key in enumerate(("damage","block","cards","strengthpower","vulnerablepower","weakpower")):
            x[18+j]+=(c.get("stats") or {}).get(key,0)/(120 if j<2 else 10)
    for relic in p.get("relics",[]):
        x[416+bucket(relic.get("id") or relic.get("name",""))%128]=.5
    return x


def policy(checkpoint):
    ck=load(checkpoint)
    if ck["game"]!=game_info() or not ck["spec"].get("hierarchical") or (
            ck["config"]["character"]!="Ironclad" or ck["config"]["ascension"]!=0):
        raise ValueError("Requires matching Ironclad A0 hierarchical weights")
    model=Policy(**ck["spec"])
    model.load_state_dict(ck["model"])
    return model.eval()


def starts(base, fresh, late):
    out=[(f"V8T84X{i}",None) for i in range(fresh)]
    if not late:
        return out
    with (base/"practice.jsonl").open(encoding="utf8") as f:
        good={(x["seed"],x["start_act"],x["start_floor"]) for x in map(json.loads,f) if x["win"]}
    maps=[x for x in load(base/"latest.pt")["maps"] if
          (x["seed"],x["act"],x["floor"]) in good and x["seed"].startswith(("V6T","V7T"))]
    if not maps:
        raise ValueError("No training maps with prior wins")
    rng=random.Random(84)
    rng.shuffle(maps)
    for i in range(late):
        x=maps[i%len(maps)]
        out.append((x["seed"],x))
    return out


def reset(e,base,start):
    seed,item=start
    if not seed.startswith(("V8T84X","V6T73X","V7T74X")):
        raise ValueError("Non-training seed")
    if not item:
        return e.reset(seed)
    data=(base/"maps"/(item["key"]+".json")).read_bytes()
    if hashlib.sha256(data).hexdigest()!=item["key"]:
        raise ValueError("Map changed")
    s=e.reset(seed,data.decode())
    if digest(s)!=item["state"]:
        raise HostError("Restored observation differs")
    return s


def examples(steps,last,win):
    """Select intact battles and longer-lived builds, never a failed final fight."""
    chosen=[]
    for i,(obs,pick,pos,room,hp,cmd) in enumerate(steps):
        if obs[1]<2:
            continue
        if obs[2]==0:
            if room in ("Boss","Elite","Monster"):
                j=i+1
                while j<len(steps) and steps[j][2:4]==(pos,room) and steps[j][0][2]==0:
                    j+=1
                if (j==len(steps) and not win) or (last<=pos and not win):
                    continue
                if room=="Monster" and j<len(steps) and hp-steps[j][4]>6:
                    continue
            else:
                continue
        elif not win and last-pos<5:
            continue
        chosen.append((obs,pick))
    return chosen


def store_episode(out,number,seed,item,steps,maps,s):
    win=bool(s.get("victory"))
    last=height(s)
    bc=examples(steps,last,win)
    xs=[x for x,_ in maps]
    ys=[float(win or last-pos>=5) for _,pos in maps]
    f=out/f"episode-{number:05}.npz"
    np.savez_compressed(f,tokens=np.concatenate([o[0] for o,_ in bc]) if bc else np.empty((0,27),np.float32),
        lens=[len(o[0]) for o,_ in bc],counts=[o[1] for o,_ in bc],roles=[o[2] for o,_ in bc],
        picks=[pick for _,pick in bc],deck=np.asarray(xs,np.float32).reshape(-1,544),target=np.asarray(ys,np.float32),
        commands=json.dumps([row[-1] for row in steps],separators=(",",":")))
    return dict(index=number,seed=seed,act=s["context"]["act"],floor=s["context"]["floor"],
        win=win,steps=len(steps),start=item["act"] if item else 1,source=item["key"] if item else None,
        decisions=len(bc),maps=len(maps),file=f.name)


@torch.inference_mode()
def collect(base,out,fresh=384,late=128,workers=12):
    todo=starts(base,fresh,late)
    models=[policy(base/"latest.pt"),policy(base/"best.pt")]
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(84)
    with ThreadPoolExecutor(workers) as pool:
        for k in range(0,len(todo),workers):
            group=todo[k:k+workers]
            envs=[Env(max_steps=1500) for _ in group]
            traces=[[] for _ in envs]
            maps=[[] for _ in envs]
            try:
                jobs=[pool.submit(reset,e,base,t) for e,t in zip(envs,group)]
                live=[]
                for i,job in enumerate(jobs):
                    try:
                        job.result()
                        live.append(i)
                    except HostError as exc:
                        append(out/"errors.jsonl",dict(index=k+i,error=str(exc).splitlines()[0]))
                model=models[(k//workers)%2]
                while live:
                    obs=[observe(envs[i].state,envs[i].actions,True) for i in live]
                    logits,_=model(*collate(obs,"cpu"))
                    picks=torch.distributions.Categorical(logits=logits/.87).sample().tolist()
                    jobs=[]
                    for i,o,pick in zip(live,obs,picks):
                        e=envs[i]
                        s=e.state
                        pos=height(s)
                        if s["decision"]=="map_select":
                            maps[i].append((deck_features(s),pos))
                        traces[i].append((o,pick,pos,s["context"].get("room_type"),s["player"]["hp"],e.actions[pick]))
                        jobs.append(pool.submit(e.step,pick))
                    pending=[]
                    for i,job in zip(live,jobs):
                        try:
                            s,_,done,cut,_=job.result()
                            if cut:
                                raise HostError("truncated")
                            if done:
                                row=store_episode(out,k+i,*group[i],traces[i],maps[i],s)
                                append(out/"index.jsonl",row)
                            else:
                                pending.append(i)
                        except HostError as exc:
                            append(out/"errors.jsonl",dict(index=k+i,error=str(exc).splitlines()[0]))
                    live=pending
            finally:
                for e in envs:
                    e.close()
            print("collected",k+len(group),"/",len(todo),flush=True)
    (out/"complete").write_text(str(len(todo)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--fresh",type=int,default=384)
    p.add_argument("--late",type=int,default=128)
    args=p.parse_args()
    torch.set_num_threads(4)
    collect(args.base,args.out,args.fresh,args.late)
