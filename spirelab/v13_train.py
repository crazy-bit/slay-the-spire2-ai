"""Paired evolution of a policy with mandatory act-entry handling."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import torch
from .v11_policy import STD, LOW, HIGH, Guard
from .v11_train import ROOT, save, batch, score
from .v13_policy import Strategist

RUN=ROOT/"iron-a0-v13"
INITIAL=np.array([2.2,1.4,-2.,1.,.83,.3,1.6,1.,1.,.3,.7,.19,5.,4.,4.,.8,1.6,1.])
SIGMA=np.r_[STD,[2.,2.,3.,.8,1.2,1.4]]
MIN=np.r_[LOW,[0.,0.,-2.,-.7,-1.,-1.]]
MAX=np.r_[HIGH,[10.,10.,12.,3.,4.,4.]]


def train(net,pool):
    center=INITIAL.copy()
    scale=SIGMA.copy()
    champions=[]
    for epoch in range(3):
        folder=RUN/f"train{epoch}"
        seeds=[f"L13TR{epoch}{j:05}" for j in range(20)]
        rng=np.random.default_rng(13001+epoch)
        population=[center.tolist()]+np.clip(rng.normal(center,scale,(5,len(center))),MIN,MAX).tolist()
        if epoch==0:
            for j,source in enumerate((11,12),1):
                base=ROOT/f"iron-a0-v{source}"/"train1"/"checkpoint.json"
                population[j][:12]=json.loads(base.read_text(encoding="utf8"))["champion"]
        fitness=[]
        for i,w in enumerate(population):
            rows=batch(net,pool,folder/f"p{i}",seeds,w,workers=20)
            fitness.append(float(np.mean(list(map(score,rows)))))
        best=np.argsort(-np.array(fitness),kind="stable")[:2]
        elite=np.array(population)[best]
        center=.25*center+.75*elite.mean(axis=0)
        scale=np.maximum(.32*SIGMA,.55*scale+.45*elite.std(axis=0))
        champions.append(elite[0].tolist())
        save(folder/"checkpoint.json",dict(fitness=fitness,champion=champions[-1],
                                          center=center.tolist(),std=scale.tolist()))
    candidates=champions+[center.tolist(),INITIAL.tolist()]
    freeze(net,pool,candidates)


def freeze(net,pool,candidates):
    seeds=[f"L13VAL{j:05}" for j in range(80)]
    values=[]
    candidates=[list(w) for w in dict.fromkeys(map(tuple,candidates))]
    for i,w in enumerate(candidates):
        rows=batch(net,pool,RUN/"validation"/f"p{i}",seeds,w,workers=20)
        values.append(float(np.mean(list(map(score,rows)))))
    ranking=np.argsort(-np.array(values),kind="stable").tolist()
    save(RUN/"frozen.json",dict(fitness=values,candidates=candidates,ranking=ranking,
                                 theta=candidates[ranking[0]]))
    print("frozen",ranking,values,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    guard=Guard()
    guard(True)
    with ThreadPoolExecutor(20) as pool:
        train(Strategist(ROOT,guard),pool)

