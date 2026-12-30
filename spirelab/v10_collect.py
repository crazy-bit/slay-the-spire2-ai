"""Collect training-only Act 3 outcomes and matched boss action trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
from pathlib import Path
import numpy as np
import torch
from .train import load,append
from .experience import reset
from .v9_agent import Student
from .v9_boss import boss
from .branches import prefer
from .env import Env,HostError
from .rl.ppo import observe
from .v10_features import build_features,boss_id,terminal_score


def maps(base):
    items=[m for m in load(base/"latest.pt")["maps"] if m["act"]==3 and m["floor"] in (0,8,13)]
    if len({m["key"] for m in items})!=len(items):
        raise ValueError("Duplicate start")
    if any(not m["seed"].startswith(("V6T73X","V7T74X")) for m in items):
        raise ValueError("Non-training start")
    return sorted(items,key=lambda x:(-x["floor"],x["key"]))


def choose(s,actions,x,mode,rng):
    if not boss(s) or mode==0:
        return int(x.argmax())
    if mode<=4:
        return prefer(s,actions,x,mode,rng)
    # Draw different complete sequences with a fixed temperature per trial.
    t=(.48,.75,.95,1.20)[mode%4]
    noise=[-np.log(-np.log(max(1e-12,rng.random()))) for _ in actions]
    return int((x+t*np.asarray(noise)).argmax())


def simulate(base,items,policy,pool):
    envs=[Env(max_steps=900) for _ in items]
    rngs=[random.Random(f"ten/{m['key']}/{mode}") for m,mode in items]
    traces=[[] for _ in items]
    start=[None]*len(items)
    health=[None]*len(items)
    results=[None]*len(items)
    try:
        def failure(i,msg):
            results[i]=(dict(status="error",message=str(msg).splitlines()[0]),[])
            envs[i].close()
        jobs=[pool.submit(reset,e,base,(m["seed"],m)) for e,(m,_) in zip(envs,items)]
        live=[]
        for i,j in enumerate(jobs):
            try:
                s=j.result()
                if boss_id(s)<0:
                    raise HostError("Missing Act 3 boss")
                start[i]=(build_features(s),boss_id(s))
                live.append(i)
            except HostError as exc:
                failure(i,exc)
        while live:
            scores=policy([envs[i] for i in live])
            jobs=[]
            for i,x in zip(live,scores):
                e=envs[i]
                s=e.state
                k=choose(s,e.actions,x,items[i][1],rngs[i])
                if boss(s):
                    if s["decision"]=="combat_play":
                        hp=sum(max(0,c["hp"]) for c in s["enemies"])
                        health[i]=(hp if health[i] is None else health[i][0],hp,s.get("round") or 0)
                    if len(e.actions)>1:
                        traces[i].append((observe(s,e.actions,True),k))
                jobs.append(pool.submit(e.step,k))
            pending=[]
            for i,j in zip(live,jobs):
                try:
                    s,_,done,cut,_=j.result()
                    if cut:
                        raise HostError("truncated")
                    if done:
                        score=terminal_score(s,health[i])
                        results[i]=(dict(status="finished",win=bool(s.get("victory")),
                            reached=bool(health[i]),score=score,steps=envs[i].steps,
                            hp=s["player"]["hp"],floor=s["context"]["floor"],
                            decisions=len(traces[i])),traces[i])
                        envs[i].close()
                    else:
                        pending.append(i)
                except HostError as exc:
                    failure(i,exc)
            live=pending
        return list(zip(start,results))
    finally:
        for e in envs:
            e.close()


def store(folder,m,attempts):
    trials=[dict(mode=i,**r) for i,(_,(r,_)) in enumerate(attempts)]
    starts=[x for x,_ in attempts if x is not None]
    row=dict(source=m["key"],seed=m["seed"],floor=m["floor"],trials=trials)
    valid=[r for r in trials if r["status"]=="finished"]
    if valid:
        feat,who=starts[0]
        if not all(who==k and np.array_equal(feat,f) for f,k in starts):
            raise ValueError("Map feature mismatch")
        row.update(boss=who,score=float(np.mean([r["score"] for r in valid])),
                   rate=float(np.mean([r["win"] for r in valid])))
        best=sorted((r for r in valid if r["reached"] and r["decisions"]),
                    key=lambda r:-r["score"])[:4] if m["floor"]==13 else []
        labels=[]
        for r in best:
            weight=3. if r["win"] else max(.2,min(1.4,r["score"]-1.))
            labels.extend((o,k,weight) for o,k in attempts[r["mode"]][1][1])
        row.update(actions=len(labels),selected=[r["mode"] for r in best])
        np.savez_compressed(folder/(m["key"]+".npz"),features=feat,
            tokens=np.concatenate([o[0] for o,_,_ in labels]) if labels else np.empty((0,27),np.float32),
            lengths=[len(o[0]) for o,_,_ in labels],counts=[o[1] for o,_,_ in labels],
            picks=[k for _,k,_ in labels],weights=[w for _,_,w in labels])
    append(folder/"index.jsonl",row)


def collect(base,teacher,prev,run,width=16,repeats=24):
    folder=run/"corpus"
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/"index.jsonl"
    rows=list(map(json.loads,dest.read_text(encoding="utf8").splitlines())) if dest.exists() else []
    seen={r["source"] for r in rows}
    items=maps(base)
    if (min(width,repeats)<1 or len(seen)!=len(rows) or not seen.issubset(m["key"] for m in items)
        or any(len(r["trials"])!=(repeats if r["floor"]==13 else 1) for r in rows)):
        raise ValueError("Invalid restart or configuration")
    net=Student(None,teacher,prev)
    jobs=[(m,k) for m in items if m["key"] not in seen for k in range(repeats if m["floor"]==13 else 1)]
    buf=[]
    with ThreadPoolExecutor(width) as pool:
        for i in range(0,len(jobs),width):
            group=jobs[i:i+width]
            outcomes=simulate(base,group,net,pool)
            for (m,k),outcome in zip(group,outcomes):
                buf.append(outcome)
                if k+1==(repeats if m["floor"]==13 else 1):
                    store(folder,m,buf)
                    seen.add(m["key"])
                    buf=[]
            if i%(width*5)==0 or i+width>=len(jobs):
                print("collected",len(seen),"/",len(items),"maps",i+len(group),"/",len(jobs),"attempts",flush=True)
    if buf or len(seen)!=len(items):
        raise ValueError("Incomplete data")
    (folder/"complete").write_text(str(len(items)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("base","teacher","previous","run"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    collect(a.base,a.teacher,a.previous,a.run)
