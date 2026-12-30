"""Learn boss-conditioned build utility and three combat experts on V10 data."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .v10_features import BOSSES
from .distill import validation,actor_batch,validate
from .experience import policy
from .train import load,save,append


class BuildNet(nn.Module):
    """Factorized item pairs plus current boss and interpretable interaction features."""
    def __init__(self):
        super().__init__()
        self.factors=nn.Parameter(torch.empty(512,16))
        nn.init.normal_(self.factors,std=.035)
        self.item=nn.Linear(512,16,bias=False)
        self.boss=nn.Embedding(3,16)
        self.predict=nn.Sequential(nn.Linear(160,64),nn.SiLU(),nn.Dropout(.20),
            nn.Linear(64,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,x,who):
        bag=x[:,32:544]
        pairs=.5*((bag@self.factors).square()-bag.square()@self.factors.square())
        items=self.item(bag)
        target=self.boss(who)
        features=torch.cat([x[:,:32],x[:,544:],items,pairs,target,items*target],dim=1)
        return self.predict(features).flatten()


def corpus(folder):
    rows=list(map(json.loads,(folder/"index.jsonl").read_text(encoding="utf8").splitlines()))
    if len(rows)!=int((folder/"complete").read_text()) or len(rows)!=len({r["source"] for r in rows}):
        raise ValueError("Incomplete or duplicate map")
    builds=[[],[]]
    actors=[[[],[]] for _ in BOSSES]
    for row in rows:
        if not re.fullmatch(r"(V6T73X|V7T74X)\d+",row["seed"]) or not re.fullmatch("[a-f0-9]{64}",row["source"]):
            raise ValueError("Unexpected training data")
        if "score" not in row:
            continue
        part=int(validation(row["seed"]))
        who=row["boss"]
        if who not in range(len(BOSSES)):
            raise ValueError("Invalid boss")
        with np.load(folder/(row["source"]+".npz"),allow_pickle=False) as d:
            obs=d["features"]
            if obs.shape!=(608,) or not np.isfinite(obs).all():
                raise ValueError("Invalid build")
            builds[part].append((obs,who,row["score"],row["floor"]))
            tokens=d["tokens"]
            arrays=[d[k] for k in ("lengths","counts","picks","weights")]
            if any(len(x)!=row["actions"] for x in arrays):
                raise ValueError("Sample count")
            offset=0
            for length,n,k,w in zip(*arrays):
                if not (0<=k<n<length and n>=2 and 0<w<=3):
                    raise ValueError("Invalid demonstration")
                actors[who][part].append(((tokens[offset:offset+length],int(n),0),int(k),float(w)))
                offset+=length
            if offset!=len(tokens):
                raise ValueError("Corrupt trajectory")
    if not all(builds) or any(not all(group) for group in actors):
        raise ValueError("Insufficient seed groups")
    return rows,builds,actors


def fit_build(run,builds):
    def tensors(samples):
        x,who,y,floors=zip(*samples)
        return torch.from_numpy(np.stack(x)),torch.tensor(who),torch.tensor(y,dtype=torch.float32),torch.tensor(floors)
    x,who,y,floor=tensors(builds[0])
    vx,vwho,vy,vfloor=tensors(builds[1])
    const=torch.stack([y[floor==f].mean() if (floor==f).any() else y.mean() for f in vfloor])
    baseline=float(F.mse_loss(const,vy))
    net=BuildNet()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    best=None
    for epoch in range(1,51):
        net.train()
        for ix in torch.randperm(len(y)).split(48):
            pred=net(x[ix],who[ix])
            loss=F.mse_loss(pred,y[ix])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            values=net(vx,vwho)
            mse=float(F.mse_loss(values,vy))
        stats=dict(epoch=epoch,loss=mse,baseline=baseline)
        append(run/"build.jsonl",stats)
        if best is None or mse<best["loss"]:
            best=stats
            save(run/"build.pt",dict(model=deepcopy(net.state_dict()),**stats))
    return best


def fit_expert(previous,run,j,groups):
    train,held=groups
    actor=policy(previous/"student.pt")
    actor.requires_grad_(False)
    opts=[]
    for module,lr in [(actor.actors["combat"],.00011),(actor.blocks[-1],.000032)]:
        module.requires_grad_(True)
        opts.append(dict(params=module.parameters(),lr=lr))
    opt=torch.optim.AdamW(opts,weight_decay=.015)
    best=None
    for epoch in range(6):
        if epoch:
            actor.train()
            for ix in torch.randperm(len(train)).split(80):
                data,picks,w=actor_batch([train[k] for k in ix.tolist()])
                logits=actor(*data)[0]
                loss=(w*F.cross_entropy(logits,picks,reduction="none")).sum()/w.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        nll,acc=validate(actor,held)
        row=dict(boss=BOSSES[j],epoch=epoch,loss=nll,accuracy=acc,train=len(train),valid=len(held))
        append(run/"experts.jsonl",row)
        if not epoch:
            start=row
        elif best is None or nll<best["loss"]:
            best=row
            weights=deepcopy(actor.state_dict())
    # Do not let an expert with a higher held-out loss change production choices.
    mix=.65 if best["loss"]<start["loss"] else 0.
    return weights,dict(start=start,best=best,mix=mix)


def fit(previous,run):
    if (run/"build.jsonl").exists() or (run/"experts.jsonl").exists():
        raise ValueError("Fresh fit directory required")
    torch.manual_seed(101)
    rows,builds,actors=corpus(run/"corpus")
    result=fit_build(run,builds)
    print("build",result,flush=True)
    models=[]
    metrics=[]
    for j in range(3):
        model,record=fit_expert(previous,run,j,actors[j])
        print("expert",record,flush=True)
        models.append(model)
        metrics.append(record)
    ck=load(previous/"student.pt")
    save(run/"experts.pt",dict(models=models,spec=ck["spec"],game=ck["game"],schema=ck["schema"],
        mix=[m["mix"] for m in metrics],names=list(BOSSES)))
    info=dict(maps=list(map(len,builds)),attempts=sum(len(r["trials"]) for r in rows),
        finished=sum(t["status"]=="finished" for r in rows for t in r["trials"]),
        wins=sum(bool(t.get("win")) for r in rows for t in r["trials"]),
        seeds=[len({r["seed"] for r in rows if "score" in r and validation(r["seed"])==p}) for p in (0,1)],
        experts=metrics,build=result)
    (run/"fit.json").write_text(json.dumps(info,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    torch.set_num_threads(4)
    fit(a.previous,a.run)
