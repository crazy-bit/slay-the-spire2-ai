"""Distill verified V9 training-only search choices into one masked policy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .train import append,load,save
from .experience import policy
from .distill import validation
from .rl.ppo import collate
from .v9_collect import PREFIX


def read_data(folder):
    rows=list(map(json.loads,(folder/"index.jsonl").read_text(encoding="utf8").splitlines()))
    ids={r["source"] or r["seed"] for r in rows}
    if len(ids)!=len(rows) or len(ids)!=int((folder/"complete").read_text()):
        raise ValueError("Incomplete or duplicate teacher data")
    sets=[[],[]]
    counter=Counter()
    for r in rows:
        seed=r["seed"]
        prefixes=("V6T73X","V7T74X") if r["source"] else (PREFIX,)
        if not any(seed.startswith(p) and seed[len(p):].isdigit() for p in prefixes):
            raise ValueError("Not training data")
        if r["status"]!="finished":
            continue
        if r["file"]!=(r["source"] or seed)+".npz" or Path(r["file"]).name!=r["file"]:
            raise ValueError("Invalid filename")
        part=int(validation(seed))
        with np.load(folder/r["file"],allow_pickle=False) as d:
            tokens=d["tokens"]
            offset=0
            arrays=[d[k] for k in ("lens","counts","roles","picks","defaults","plans","ops")]
            if any(len(a)!=r["decisions"] for a in arrays):
                raise ValueError("Incorrect decision count")
            for length,n,role,pick,ref,planned,op in zip(*arrays):
                if not (0<=pick<n<length and 0<=ref<n and n>=2):
                    raise ValueError("Invalid action mask")
                if (planned and r["diverged"]) or (not planned and (role!=1 or pick!=ref)):
                    raise ValueError("Unverified demonstration")
                obs=(tokens[offset:offset+length],int(n),int(role))
                changed=bool(pick!=ref)
                w=(3. if changed else 1.)*(1.4 if r["win"] else 1.)
                if op in ("use_potion","buy_potion","buy_relic"):
                    w*=1.5
                sets[part].append((obs,int(pick),w,changed,bool(planned)))
                if not part:
                    counter[str(op)]+=1
                offset+=length
            if offset!=len(tokens):
                raise ValueError("Truncated observations")
    if any(not any(x[3] for x in group) for group in sets):
        raise ValueError("Need changed search actions in both splits")
    valid=[r for r in rows if r["status"]=="finished"]
    summary=dict(attempts=len(rows),episodes=len(valid),fresh=sum(not r["source"] for r in valid),
        fresh_wins=sum(r["win"] and not r["source"] for r in valid),
        practice_wins=sum(r["win"] and bool(r["source"]) for r in valid),
        actions=list(map(len,sets)),plans=[sum(x[4] for x in g) for g in sets],
        changed=[sum(x[3] for x in g) for g in sets],ops=dict(counter),
        seeds=[len({r["seed"] for r in valid if int(validation(r["seed"]))==p}) for p in (0,1)])
    return sets,summary


def batch(samples):
    obs,picks,weights,changed,_=zip(*samples)
    return collate(obs,"cpu"),torch.tensor(picks),torch.tensor(weights),torch.tensor(changed)


@torch.no_grad()
def validate(net,valid):
    net.eval()
    total=changed_loss=hits=dhits=denom=0
    for start in range(0,len(valid),96):
        data,y,w,delta=batch(valid[start:start+96])
        scores=net(*data)[0]
        losses=F.cross_entropy(scores,y,reduction="none")
        correct=scores.argmax(1)==y
        total+=float(losses.sum())
        hits+=int(correct.sum())
        denom+=int(delta.sum())
        dhits+=int(correct[delta].sum())
        changed_loss+=float(losses[delta].sum())
    return dict(loss=total/len(valid),accuracy=hits/len(valid),override_loss=changed_loss/denom,
                override_accuracy=dhits/denom)


def fit(teacher,run,epochs=6):
    torch.manual_seed(92)
    if (run/"imitation.jsonl").exists() or epochs<1:
        raise ValueError("Use a fresh positive-length fit")
    (train,valid),report=read_data(run/"teacher")
    print(report,flush=True)
    net=policy(teacher/"imitator.pt")
    ck=load(teacher/"imitator.pt")
    net.requires_grad_(False)
    groups=[]
    for module,lr in [(net.actors,.00012),(net.blocks[-1],.000035),(net.blocks[-2],.000010)]:
        module.requires_grad_(True)
        groups.append(dict(params=module.parameters(),lr=lr))
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    best=float("inf")
    for epoch in range(epochs+1):
        if epoch:
            net.train()
            for idx in torch.randperm(len(train)).split(80):
                data,y,w,changed=batch([train[i] for i in idx.tolist()])
                logits=net(*data)[0]
                loss=(F.cross_entropy(logits,y,reduction="none")*w).sum()/w.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        metrics=validate(net,valid)
        score=.80*metrics["loss"]+.20*metrics["override_loss"]
        row=dict(epoch=epoch,steps=epoch*len(train),score=score,**metrics)
        print(row,flush=True)
        append(run/"imitation.jsonl",row)
        if epoch and score<best:
            best=score
            report["selected"]=row
            save(run/"student.pt",dict(model=net.state_dict(),schema=ck["schema"],spec=ck["spec"],
                  game=ck["game"],config=ck["config"],**row))
    (run/"fit.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("teacher",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    torch.set_num_threads(4)
    fit(a.teacher,a.run)
