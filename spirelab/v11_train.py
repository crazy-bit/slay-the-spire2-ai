"""Matched-seed cross-entropy optimization. Resume from completed episodes."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from .v11_policy import Guard,Navigator,INIT,STD,LOW,HIGH
from .v8 import play_group
from .train import append
from .compare import floor

ROOT=Path("runs")
RUN=ROOT/"iron-a0-v11"


def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")
    tmp.replace(path)


def score(r):
    if r["status"]!="finished":
        return 0
    return (floor(r)+6*(r["act"]>=2)+15*(r["act"]>=3)
            +25*(3 in r["boss_acts"])+140*r["victory"])


def batch(net,pool,path,seeds,theta,workers=16,search=False):
    net.guard(True)
    path.mkdir(exist_ok=True,parents=True)
    log=path/"games.jsonl"
    cfg=dict(theta=theta,seeds=seeds,search=search)
    if (path/"config.json").exists():
        if json.loads((path/"config.json").read_text(encoding="utf8"))!=cfg:
            raise ValueError(f"Configuration mismatch: {path}")
    else:
        save(path/"config.json",cfg)
    rows=[json.loads(line) for line in log.read_text(encoding="utf8").splitlines()] if log.exists() else []
    known={r["seed"] for r in rows}
    if len(known)!=len(rows) or not known.issubset(seeds) or len(set(seeds))!=len(seeds):
        raise ValueError("Duplicate or out of split")
    rest=[s for s in seeds if s not in known]
    net.theta=None if theta is None else np.asarray(theta)
    for i in range(0,len(rest),workers):
        net.guard(True)
        group=play_group(net,rest[i:i+workers],pool,search,path)
        for r in group:
            append(log,r)
        rows.extend(group)
        print(path,len(rows),"finished",sum(r["status"]=="finished" for r in rows),
              "act3",sum(r["act"]==3 for r in rows),"boss3",sum(3 in r["boss_acts"] for r in rows),
              "wins",sum(r["victory"] for r in rows),"fitness",round(np.mean(list(map(score,rows))),2),flush=True)
    return rows


def train(net,pool):
    center=INIT.copy()
    scale=STD.copy()
    champions=[]
    for epoch in range(5):
        net.guard(True)
        folder=RUN/f"train{epoch}"
        seeds=[f"L11TR{epoch}{j:05}" for j in range(16)]
        rng=np.random.default_rng(11470+epoch)
        population=[center.tolist()]+np.clip(rng.normal(center,scale,(7,len(INIT))),LOW,HIGH).tolist()
        results=[]
        for i,w in enumerate(population):
            rows=batch(net,pool,folder/f"p{i}",seeds,w)
            results.append(float(np.mean(list(map(score,rows)))))
        best=np.argsort(-np.array(results),kind="stable")[:3]
        elite=np.array(population)[best]
        center=.25*center+.75*elite.mean(axis=0)
        scale=np.maximum(.32*STD,.55*scale+.45*elite.std(axis=0))
        champions.append(elite[0].tolist())
        save(folder/"checkpoint.json",dict(fitness=results,champion=champions[-1],
                                          center=center.tolist(),std=scale.tolist()))
    candidates=champions+[center.tolist(),INIT.tolist(),None]
    seeds=[f"L11VAL{j:05}" for j in range(64)]
    values=[]
    for i,w in enumerate(candidates):
        rows=batch(net,pool,RUN/"validation"/f"p{i}",seeds,w)
        values.append(float(np.mean(list(map(score,rows)))))
    ranking=np.argsort(-np.array(values),kind="stable").tolist()
    save(RUN/"frozen.json",dict(fitness=values,candidates=candidates,ranking=ranking,
                                 theta=candidates[ranking[0]]))
    print("frozen",ranking,values,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    guard=Guard()
    guard(True)
    with ThreadPoolExecutor(20) as pool:
        train(Navigator(ROOT,guard),pool)

