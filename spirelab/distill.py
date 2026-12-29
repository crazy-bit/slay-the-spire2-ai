"""Fit a survival estimator and imitate decisions selected from V8 training episodes."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .experience import policy
from .rl.ppo import collate
from .train import load,save,append


def validation(seed):
    return int(hashlib.sha256(seed.encode()).hexdigest(),16)%5==0


class DeckValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(544,96),nn.SiLU(),nn.Dropout(.15),
                                  nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,x):
        return self.layers(x).squeeze(-1)


def dataset(folder):
    if not (folder/"complete").is_file():
        raise ValueError("Collection has not completed")
    rows=list(map(json.loads,(folder/"index.jsonl").read_text(encoding="utf8").splitlines()))
    if len(set(r["index"] for r in rows))!=len(rows):
        raise ValueError("Duplicate trajectory")
    actors=[[],[]]
    maps=[[],[]]
    for row in rows:
        if not row["seed"].startswith(("V8T84X","V6T73X","V7T74X")):
            raise ValueError("Unexpected seed prefix")
        i=int(validation(row["seed"]))
        with np.load(folder/row["file"],allow_pickle=False) as d:
            maps[i].append((d["deck"],d["target"]))
            tokens=d["tokens"]
            offset=0
            for length,n,role,pick in zip(d["lens"],d["counts"],d["roles"],d["picks"]):
                if not (0<=pick<n and n<length):
                    raise ValueError("Corrupt action mask")
                obs=(tokens[offset:offset+length],int(n),int(role))
                actors[i].append((obs,int(pick),1.75 if row["win"] else 1.))
                offset+=length
            if offset!=len(tokens):
                raise ValueError("Trajectory length mismatch")
    decks=[tuple(torch.from_numpy(np.concatenate(items)) for items in zip(*group)) for group in maps]
    if min(map(len,actors))==0 or any(len(group)!=2 or not len(group[0]) for group in decks):
        raise ValueError("Insufficient train or validation examples")
    return actors,decks,rows


def fit_value(run,decks):
    model=DeckValue()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    (x,y),(vx,vy)=decks
    best=float("inf")
    for epoch in range(1,25):
        model.train()
        for idx in torch.randperm(len(x)).split(128):
            loss=F.binary_cross_entropy_with_logits(model(x[idx]),y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            model.eval()
            values=model(vx)
            valid=F.binary_cross_entropy_with_logits(values,vy).item()
            stats=dict(epoch=epoch,loss=valid,brier=float((values.sigmoid()-vy).square().mean()),
                       constant_brier=float((y.mean()-vy).square().mean()))
            append(run/"deck.jsonl",stats)
            if valid<best:
                best=valid
                save(run/"deck.pt",dict(model=deepcopy(model.state_dict()),**stats))
    return best


def actor_batch(samples):
    obs,picks,weights=zip(*samples)
    return collate(obs,"cpu"),torch.tensor(picks),torch.tensor(weights)


@torch.inference_mode()
def validate(model,samples):
    model.eval()
    losses=hits=0
    for i in range(0,len(samples),96):
        data,labels,_=actor_batch(samples[i:i+96])
        logits=model(*data)[0]
        losses+=F.cross_entropy(logits,labels,reduction="sum").item()
        hits+=int((logits.argmax(-1)==labels).sum())
    return losses/len(samples),hits/len(samples)


def fit_actor(base,run,actors):
    train,valid=actors
    current=policy(base)
    state=load(base)
    # Keep old logits available for the ensemble, change only the last block and actors.
    current.requires_grad_(False)
    current.actors.requires_grad_(True)
    current.blocks[-1].requires_grad_(True)
    opt=torch.optim.AdamW([dict(params=current.actors.parameters(),lr=.00008),
                           dict(params=current.blocks[-1].parameters(),lr=.000015)],weight_decay=.01)
    best=float("inf")
    role_counts=np.bincount([x[0][2] for x in train],minlength=3)
    weights=torch.tensor(np.minimum(3.,np.sqrt(len(train)/role_counts.clip(1))),dtype=torch.float32)
    seen=0
    for epoch in range(4):
        if epoch:
            current.train()
            for idx in torch.randperm(len(train)).split(96):
                data,y,w=actor_batch([train[i] for i in idx.tolist()])
                logits=current(*data)[0]
                w=w*weights[data[-1]]
                loss=(F.cross_entropy(logits,y,reduction="none")*w).sum()/w.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(current.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                seen+=len(y)
        nll,accuracy=validate(current,valid)
        stats=dict(epoch=epoch,steps=seen,loss=nll,accuracy=accuracy)
        print("imitation",stats,flush=True)
        append(run/"imitation.jsonl",stats)
        if epoch and nll<best:
            best=nll
            save(run/"imitator.pt",dict(model=current.state_dict(),schema=state["schema"],
                game=state["game"],spec=state["spec"],config=state["config"],
                steps=seen,source_steps=state["steps"],epoch=epoch,loss=nll,accuracy=accuracy))
    return role_counts.tolist()


def fit(base,run):
    if any((run/name).exists() for name in ("deck.jsonl","imitation.jsonl")):
        raise ValueError("Use fresh output files")
    torch.manual_seed(84)
    actors,decks,rows=dataset(run/"data")
    value=fit_value(run,decks)
    role_counts=fit_actor(base,run,actors)
    report=dict(episodes=len(rows),training_seeds=len({r["seed"] for r in rows if not validation(r["seed"])}),
        validation_seeds=len({r["seed"] for r in rows if validation(r["seed"])}),
        actions=list(map(len,actors)),maps=[len(g[0]) for g in decks],value_loss=value,
        role_counts=role_counts,full=sum(r["start"]==1 for r in rows),
        wins=sum(r["start"]==1 and r["win"] for r in rows),
        practice_wins=sum(r["start"]>1 and r["win"] for r in rows))
    print("dataset",report)
    (run/"fit.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("run",type=Path)
    args=p.parse_args()
    torch.set_num_threads(5)
    fit(args.base,args.run)
