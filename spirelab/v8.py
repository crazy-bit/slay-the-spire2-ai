"""V8 ensemble and isolated real-game branch evaluation."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .env import Env,HostError
from .experience import policy,deck_features
from .distill import DeckValue
from .branches import Search,search
from .rl.ppo import observe,collate
from .train import append
from .trace import label
from .rl.hierarchy import ROLES,role_id


class Ensemble:
    def __init__(self,base,run):
        self.policies=[policy(base/"latest.pt"),policy(base/"best.pt"),policy(run/"imitator.pt")]
        self.deck=DeckValue()
        self.deck.load_state_dict(torch.load(run/"deck.pt",map_location="cpu",weights_only=True)["model"])
        self.deck.eval()

    @torch.inference_mode()
    def __call__(self,envs):
        result=[np.zeros(1,np.float32) for _ in envs]
        ids=[i for i,e in enumerate(envs) if len(e.actions)>1]
        if not ids:
            return result
        obs=[observe(envs[i].state,envs[i].actions,True) for i in ids]
        data=collate(obs,"cpu")
        a,b,c=(model(*data)[0] for model in self.policies)
        values=(.45*a+.20*b+.35*c).numpy()
        for j,i in enumerate(ids):
            e=envs[i]
            row=values[j,:len(e.actions)].copy()
            if e.state["decision"]=="card_reward":
                offers=[]
                for cmd in e.actions:
                    idx=cmd["args"].get("card_index")
                    offers.append(deck_features(e.state,e.state["cards"][idx] if idx is not None else None))
                strength=self.deck(torch.from_numpy(np.stack(offers))).numpy()
                row+=np.clip((strength-strength.mean())*1.5,-.65,.65)
            result[i]=row
        return result


def summary(e,book,status,reason=None):
    s=e.state or {}
    c=s.get("context",{})
    return dict(seed=e.seed,status=status,message=reason,steps=e.steps,
        act=c.get("act"),floor=c.get("floor"),victory=bool(s.get("victory")) and status=="finished",
        boss_acts=sorted(e.boss_acts),branches=book.log,replayed=book.executed,diverged=book.diverged)


def play_group(policy,seeds,pool,planning,trace_dir,*,record=None):
    search_type=getattr(policy,"search_type",Search)
    group=[(Env(max_steps=1800),search_type(seed),[]) for seed in seeds]
    rows=[]
    def finish(row,status,error=None):
        e,b,lines=row
        result=summary(e,b,status,error)
        rows.append(result)
        if record is not None:
            record.finish(e,b,result)
        elif status=="finished" and (result["victory"] or 3 in e.boss_acts):
            (trace_dir/(b.seed+".json")).write_text(json.dumps(dict(result=result,rows=lines),
                ensure_ascii=False,separators=(",",":")),encoding="utf8")
        e.close()
    try:
        live=[]
        jobs=[pool.submit(e.reset,b.seed) if record is None else pool.submit(record.reset,e,b)
              for e,b,_ in group]
        for row,job in zip(group,jobs):
            try:
                job.result()
                live.append(row)
            except HostError as ex:
                finish(row,"error",str(ex).splitlines()[0])
        while live:
            parked=[]
            while live:
                todo=[]
                for row in live:
                    e,b,_=row
                    if planning and b.ready(e.state):
                        parked.append(row)
                        continue
                    try:
                        if planning:
                            b.remember(e)
                        todo.append(row)
                    except HostError as ex:
                        finish(row,"error",str(ex).splitlines()[0])
                if not todo:
                    break
                scores=policy([e for e,_,_ in todo])
                jobs=[]
                for (e,b,lines),x in zip(todo,scores):
                    s=e.state
                    default=int(x.argmax())
                    previous=b.executed
                    pick=b.execute(e,default) if planning else default
                    if record is not None:
                        record.action(e,b,pick,default,b.executed>previous)
                    action=e.actions[pick]
                    b.history.append(action)
                    c=s["context"]
                    lines.append(dict(i=e.steps+1,act=c["act"],floor=c["floor"],room=c.get("room_type"),
                        role=ROLES[role_id(s)],round=s.get("round"),hp=s["player"]["hp"],text=label(s,action),
                        original=label(s,e.actions[default]) if pick!=default else None,
                        foes=[[x["name"],x["hp"]] for x in s.get("enemies") or []],cmd=action))
                    jobs.append(pool.submit(e.step,pick))
                live=[]
                for row,job in zip(todo,jobs):
                    try:
                        s,_,done,cut,_=job.result()
                        row[2][-1]["after"]=s["player"]["hp"]
                        if done or cut:
                            finish(row,"finished" if done else "truncated")
                        else:
                            live.append(row)
                    except HostError as ex:
                        finish(row,"error",str(ex).splitlines()[0])
            if parked:
                search([(e,b) for e,b,_ in parked],policy,pool)
            live=parked
        return rows
    finally:
        for e,_,_ in group:
            e.close()


def run_eval(base,run,suite,count,workers,planning):
    tag=suite.lower()+("-search" if planning else "-blend")
    folder=run/tag
    folder.mkdir(exist_ok=True)
    path=folder/"games.jsonl"
    rows=list(map(json.loads,path.read_text(encoding="utf8").splitlines())) if path.exists() else []
    prev={x["seed"] for x in rows}
    seeds=[f"{suite}{i:05}" for i in range(count)]
    if len(prev)!=len(rows) or not prev.issubset(seeds):
        raise ValueError("Existing evaluation does not match requested seeds")
    pending=[s for s in seeds if s not in prev]
    net=Ensemble(base,run)
    with ThreadPoolExecutor(max(12,workers)) as pool:
        for start in range(0,len(pending),workers):
            new=play_group(net,pending[start:start+workers],pool,planning,folder)
            for r in new:
                append(path,r)
            rows.extend(new)
            print(tag,len(rows),"/",count,"finished",sum(x["status"]=="finished" for x in rows),
                  "wins",sum(x["victory"] for x in rows),flush=True)
    done=[r for r in rows if r["status"]=="finished"]
    report=dict(checkpoint=tag,character="Ironclad",ascension=0,planning=planning,
        finished=len(done),incomplete=len(rows)-len(done),wins=sum(r["victory"] for r in done),
        runs=sorted(rows,key=lambda x:x["seed"]))
    (run/(tag+".json")).write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
    return report


def control(base,run,count,workers):
    from .evaluate import evaluate
    dest=run/"control.json"
    if dest.exists():
        raise FileExistsError("Use a fresh run directory for the control")
    run.mkdir(parents=True,exist_ok=True)
    result=evaluate(base/"latest.pt",[f"V8TEST{i:05}" for i in range(count)],workers,"cpu",1800)
    dest.write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
    print("V7 control",result["finished"],"finished",result["wins"],"wins")


def trace_control(base,run):
    """Only add a replay when a second greedy run matches the audited control result."""
    directory=run/"control"
    directory.mkdir(exist_ok=True)
    net=policy(base/"latest.pt")
    @torch.inference_mode()
    def scores(envs):
        obs=[observe(e.state,e.actions,True) for e in envs]
        return net(*collate(obs,"cpu"))[0].numpy()
    from tempfile import TemporaryDirectory
    rows=json.loads((run/"control.json").read_text(encoding="utf8"))["runs"]
    with ThreadPoolExecutor(1) as pool,TemporaryDirectory(dir=directory) as tmp:
        for row in rows:
            if not row.get("victory"):
                continue
            seed=row["seed"]
            if not seed.startswith("V8TEST") or not seed[6:].isdigit():
                raise ValueError("Unexpected control seed")
            actual,=play_group(scores,[seed],pool,False,Path(tmp))
            if not all(actual[k]==row[k] for k in ("victory","boss_acts","act","floor","status","steps")):
                raise ValueError("Control did not reproduce")
            (Path(tmp)/(seed+".json")).replace(directory/(seed+".json"))
            print("Verified",seed,actual["steps"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--suite",choices=["V8DEV","V8TEST"],default="V8DEV")
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--workers",type=int,default=12)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--search",action="store_true")
    mode.add_argument("--control",action="store_true")
    mode.add_argument("--trace-control",action="store_true")
    a=p.parse_args()
    if min(a.count,a.workers)<1:
        p.error("Positive count and workers required")
    torch.set_num_threads(4)
    if a.trace_control:
        trace_control(a.base,a.run)
    elif a.control:
        if a.suite!="V8TEST":
            p.error("Control requires --suite V8TEST")
        control(a.base,a.run,a.count,a.workers)
    else:
        run_eval(a.base,a.run,a.suite,a.count,a.workers,a.search)
