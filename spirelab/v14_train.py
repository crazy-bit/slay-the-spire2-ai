"""Train a portfolio on shared training seeds. Never open the held-out test set."""
import json
from pathlib import Path
import numpy as np
import torch
from .v11_train import ROOT,score,save
from .v11_policy import Guard
from .v13_policy import Strategist
from .v14_rollout import stream
from .v14_policy import BASE,DEV,LO,HI
from .train import append

RUN=ROOT/"iron-a0-v14"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def evaluate(net,folder,seeds,w,workers=16):
    net.guard(True)
    folder.mkdir(parents=True,exist_ok=True)
    cfg=folder/"plan.json"
    plan=dict(weights=w,seeds=seeds)
    if cfg.exists() and read(cfg)!=plan: raise ValueError("Config changed")
    if not cfg.exists():save(cfg,plan)
    log=folder/"games.jsonl"
    rows=list(map(json.loads,log.read_text(encoding="utf8").splitlines())) if log.exists() else []
    known={x["seed"] for x in rows}
    if len(known)!=len(rows) or not known.issubset(seeds):raise ValueError("Invalid split")
    todo=[s for s in seeds if s not in known]
    for seed,(first,_,_) in stream(net,todo,[w],workers,False):
        row,trace=first
        if row["victory"]:save(folder/(seed+".json"),dict(result=row,rows=trace))
        append(log,row)
        rows.append(row)
    results=[score(x) for x in rows]
    print(folder,len(rows),"act3",sum(x["act"]==3 for x in rows),"boss3",sum(3 in x["boss_acts"] for x in rows),
          "wins",sum(x["victory"] for x in rows),"fitness",round(np.mean(results),2),flush=True)
    return float(np.mean(results))


def train(net):
    center=BASE.copy()
    spread=DEV.copy()
    candidates=[BASE.tolist()]
    for generation in range(2):
        folder=RUN/f"train{generation}"
        rng=np.random.default_rng(141405+generation)
        population=[center.tolist()]+np.clip(rng.normal(center,spread,(5,len(center))),LO,HI).tolist()
        seeds=[f"L14TR{generation}{j:05}" for j in range(24)]
        fit=[evaluate(net,folder/f"p{i}",seeds,w) for i,w in enumerate(population)]
        elite=np.asarray(population)[np.argsort(-np.array(fit),kind="stable")[:2]]
        center=center*.2+elite.mean(axis=0)*.8
        spread=np.maximum(.45*DEV,.5*(spread+elite.std(axis=0)))
        candidates.extend(elite.tolist())
        save(folder/"checkpoint.json",dict(fitness=fit,center=center.tolist(),std=spread.tolist(),elite=elite.tolist()))
    candidates.append(center.tolist())
    candidates=[list(x) for x in dict.fromkeys(map(tuple,candidates))]
    seeds=[f"L14VAL{j:05}" for j in range(64)]
    values=[evaluate(net,RUN/"validation"/f"p{i}",seeds,w) for i,w in enumerate(candidates)]
    order=np.argsort(-np.array(values),kind="stable").tolist()
    save(RUN/"trained.json",dict(candidates=candidates,fitness=values,ranking=order))
    print("ranked",order,values,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    guard=Guard()
    guard(True)
    train(Strategist(ROOT,guard))

