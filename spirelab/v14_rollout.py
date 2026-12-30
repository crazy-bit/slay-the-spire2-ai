"""Asynchronous real-rules evaluation. Search returns one plan per root seed."""
from concurrent.futures import Future, ThreadPoolExecutor
from collections import deque
from queue import Queue,Empty
from pathlib import Path
import random
import numpy as np
from .v11_policy import Planner,key
from .v13_policy import entry
from .v14_policy import tactics,macro
from .env import Env,HostError
from .rl.practice import digest
from .trace import label
from .rl.hierarchy import ROLES,role_id
from .v11_train import score
from .verify_v8 import replay

# Upper bounds on additional trials. Always stop branching on first combat clear.
LIMITS={(2,"Boss"):5,(3,"Boss"):24,(3,"Monster"):3,(3,"Elite"):4}


def decide(e,w,queue,rng,route,retry):
    s=e.state
    if len(e.actions)==1: return 0
    ix=entry(s)
    if ix is not None: return ix
    if s["decision"]=="combat_play":
        w2=w
        if retry:
            w2=w.copy()
            w2[7]=(1.8,.1,.5,1.1,1.4,.7)[retry%6]
            w2[10]=(.3,1.7,1.1,.5,.8,1.)[retry%6]
            w2[13]=rng.uniform(1.,9.)
            w2[12]=rng.uniform(-1.,7.)
            w2[8]=rng.uniform(.2,2.)
        x=tactics(s,e.actions,w2)
        if retry>=3:
            temp=(1.7,2.9,4.,.95)[retry%4]
            x=x+[rng.gammavariate(1.,temp) for _ in x]
        return int(x.argmax())
    future=Future()
    queue.put((e,future))
    raw=future.result()
    out=macro(e,raw,w)
    if route and s["decision"] in ("card_reward","shop","map_select","event_choice"):
        temp=(.35,.55,.42,.62,.32,.7)[(route-1)%6]
        if s["decision"]=="event_choice":temp*=2.3
        if s["decision"]=="map_select":temp*=1.55
        out=out+[rng.gammavariate(1.,temp) for _ in out]
    return int(out.argmax())


def info(e,status="finished",message=None):
    s=e.state or {}
    c=s.get("context") or {}
    return dict(seed=e.seed,status=status,steps=e.steps,act=c.get("act"),floor=c.get("floor"),
                victory=status=="finished" and bool(s.get("victory")),message=message,
                boss_acts=sorted(e.boss_acts))


def step(e,k):
    s=e.state
    c=s["context"]
    a=e.actions[k]
    line=dict(i=e.steps+1,act=c["act"],floor=c["floor"],room=c.get("room_type"),
              round=s.get("round"),hp=s["player"]["hp"],text=label(s,a),cmd=a,
              role=ROLES[role_id(s)],original=None,foes=[[v["name"],v["hp"]] for v in s.get("enemies") or []])
    new,_,done,cut,_=e.step(k)
    line["after"]=new["player"]["hp"]
    return line,done,cut


def route_run(seed,w,queue,guard,branch,route):
    trace=[]
    trials=[]
    initial=None
    rng=random.Random(f"v14/{seed}/{route}")
    payload=None
    root=None
    retry=0
    with Env(max_steps=1800) as e:
        try:
            e.reset(seed)
            while True:
                guard()
                s=e.state
                c=s["context"]
                d=s["decision"]
                if d=="map_select":
                    retry=0
                    root=None
                    payload=None
                    if branch and (c["act"]==3 or c["act"]==2 and any(v["type"]=="Boss" for v in s["choices"])):
                        payload=e.export_map()
                        offset=len(trace)
                        bosses=e.boss_acts.copy()
                if d=="combat_play" and payload and root is None:
                    count=LIMITS.get((c["act"],c.get("room_type")),0)
                    if count:
                        root=(digest(s),len(trace),count,c["act"],c["floor"],c["room_type"])
                pick=decide(e,w,queue,rng,route,retry)
                row,done,cut=step(e,pick)
                trace.append(row)
                if not (done or cut): continue
                result=info(e,"truncated" if cut else "finished")
                if initial is None:
                    initial=(result,trace.copy() if result["victory"] or 3 in e.boss_acts else [])
                if not done or result["victory"] or not root or retry>=root[2]:
                    break
                before,length,_,act,floor,room=root
                retry+=1
                trials.append(dict(act=act,floor=floor,room=room,retry=retry,steps=e.steps-length))
                guard(True)
                e.reset(seed,payload)
                e.boss_acts=bosses.copy()
                e.steps=offset
                for line in trace[offset:length]:
                    if line["cmd"] not in e.actions: raise HostError("branch command unavailable")
                    e.step(e.actions.index(line["cmd"]))
                if digest(e.state)!=before: raise HostError("branch state mismatch")
                del trace[length:]
        except HostError as exc:
            error=str(exc).splitlines()[0]
            if initial is None:
                result=info(e,"error",error)
                initial=(result,[])
            else:
                trials[-1]["error"]=error
                result=initial[0]
                trace=initial[1]
        return initial,(result,trace),trials


def run(seed,weights,queue,guard,branch):
    logs=[]
    final=None
    for route,theta in enumerate(weights):
        guard(True)
        original,candidate,trials=route_run(seed,np.asarray(theta),queue,guard,branch,route)
        if route==0: first=original
        result,trace=candidate
        attempt=dict(route=route,original=original[0],result=result,trials=trials)
        logs.append(attempt)
        if result["victory"]:
            try:
                guard(True)
                attempt["proof"]=replay(dict(result=result,rows=trace))
            except (ValueError,HostError) as ex:
                attempt["rejected"]=str(ex).splitlines()[0]
                result=dict(result,status="unverified",victory=False)
                if route==0 and first[0]["victory"]: first=(result,[])
        if final is None or score(result)>score(final[0]):
            final=(result,trace)
        if result["victory"] or not branch:
            break
    return first,final,logs


def stream(net,seeds,weights,workers,branch):
    """Only the main thread runs PyTorch. Slow rooms never stall other games."""
    queue=Queue()
    with ThreadPoolExecutor(workers) as pool:
        pending=deque(seeds)
        jobs={}
        try:
            while pending or jobs:
                net.guard()
                while pending and len(jobs)<workers:
                    seed=pending.popleft()
                    jobs[pool.submit(run,seed,weights,queue,net.guard,branch)]=seed
                for j in list(jobs):
                    if j.done():
                        seed=jobs.pop(j)
                        yield seed,j.result()
                if not jobs: continue
                batch=[]
                try:
                    batch.append(queue.get(timeout=.02))
                    while len(batch)<workers:
                        batch.append(queue.get_nowait())
                except Empty:
                    pass
                if batch:
                    try:
                        raw=Planner.__call__(net,[e for e,_ in batch])
                        for (_,f),r in zip(batch,raw): f.set_result(r)
                    except BaseException as exc:
                        for _,f in batch:
                            if not f.done(): f.set_exception(exc)
                        raise
        finally:
            for job in jobs: job.cancel()
            while any(not j.done() for j in jobs):
                try:
                    _,f=queue.get(timeout=.05)
                    f.set_exception(RuntimeError("interrupted"))
                except Empty:
                    pass
