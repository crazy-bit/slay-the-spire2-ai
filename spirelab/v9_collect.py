"""Generate new training examples with verified main-process search actions."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import numpy as np
from .train import load,append
from .experience import reset,height
from .rl.ppo import observe
from .v8 import Ensemble,play_group
from .v9_resources import prioritize

PREFIX="V9T91X"


def late_maps(base):
    return [m for m in load(base/"latest.pt")["maps"] if m["act"]==3 and m["floor"]==13
            and m["seed"].startswith(("V6T73X","V7T74X"))]


class Teacher(Ensemble):
    def __call__(self,envs):
        return [prioritize(e.state,e.actions,x) for e,x in zip(envs,super().__call__(envs))]


class Recorder:
    def __init__(self,base,folder):
        self.base,self.folder=base,folder

    def reset(self,e,b):
        seed,item=b.seed
        b.start=b.seed
        b.seed=seed
        if item:
            reset(e,self.base,(seed,item))
            b.payload=(self.base/"maps"/(item["key"]+".json")).read_text(encoding="utf8")
        else:
            if not seed.startswith(PREFIX) or not seed[len(PREFIX):].isdigit():
                raise ValueError("Not a training seed")
            e.reset(seed)
        b.samples=[]

    def action(self,e,b,pick,default,planned):
        if len(e.actions)<2:
            return
        s=e.state
        if not planned and s["decision"] not in ("shop","card_reward","card_select","bundle_select"):
            return
        obs=observe(s,e.actions,True)
        if not planned and obs[2]!=1:
            return
        b.samples.append((obs,pick,default,planned,height(s),e.actions[pick]["action"]))

    def finish(self,e,b,result):
        seed,item=b.start
        source=item["key"] if item else None
        key=source or seed
        row=dict(seed=seed,source=source,status=result["status"],win=result["victory"],
                 steps=e.steps,branches=b.log,diverged=b.diverged)
        if row["status"]!="finished":
            append(self.folder/"index.jsonl",dict(row,message=result.get("message")))
            return
        end=height(e.state)
        # A changed replay discards the entire episode's search labels.
        keep=[x for x in b.samples if (x[3] and not b.diverged) or
              (not x[3] and (row["win"] or end-x[4]>=5))]
        obs=[x[0] for x in keep]
        file=key+".npz"
        np.savez_compressed(self.folder/file,
            tokens=np.concatenate([o[0] for o in obs]) if obs else np.empty((0,27),np.float32),
            lens=[len(o[0]) for o in obs],counts=[o[1] for o in obs],roles=[o[2] for o in obs],
            picks=[x[1] for x in keep],defaults=[x[2] for x in keep],plans=[x[3] for x in keep],
            ops=[x[5] for x in keep])
        row.update(file=file,decisions=len(keep),planned=sum(x[3] for x in keep),
                   overrides=sum(x[1]!=x[2] for x in keep))
        append(self.folder/"index.jsonl",row)


def collect(base,teacher,run,fresh,workers):
    folder=run/"teacher"
    folder.mkdir(parents=True,exist_ok=True)
    index=folder/"index.jsonl"
    rows=list(map(json.loads,index.read_text(encoding="utf8").splitlines())) if index.exists() else []
    seen={r["source"] or r["seed"] for r in rows}
    starts=[(PREFIX+str(i),None) for i in range(fresh)]
    starts.extend((m["seed"],m) for m in late_maps(base))
    keys=[m["key"] if m else s for s,m in starts]
    if len(set(keys))!=len(keys) or len(rows)!=len(seen) or not seen.issubset(keys):
        raise ValueError("Inconsistent start set")
    todo=[x for x,k in zip(starts,keys) if k not in seen]
    net=Teacher(base,teacher)
    record=Recorder(base,folder)
    with ThreadPoolExecutor(max(12,workers)) as pool:
        for i in range(0,len(todo),workers):
            batch=todo[i:i+workers]
            play_group(net,batch,pool,True,None,record=record)
            print("teacher",len(seen)+i+len(batch),"/",len(keys),flush=True)
    (folder/"complete").write_text(str(len(keys)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("teacher",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--fresh",type=int,default=256)
    p.add_argument("--workers",type=int,default=16)
    a=p.parse_args()
    torch.set_num_threads(3)
    collect(a.base,a.teacher,a.run,a.fresh,a.workers)
