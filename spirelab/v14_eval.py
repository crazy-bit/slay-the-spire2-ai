"""Fixed-order offline planning and paired greedy observation on disjoint seeds."""
import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic
import numpy as np
import torch

from .v14_train import RUN,ROOT,read,save,Guard,Strategist
from .v14_policy import BASE,LO,HI,DEV
from .v14_rollout import stream,LIMITS
from .train import game_info,append

CALIBRATION=64
MAX_ROUTES=22
CAP_CALIBRATION=12
HOLDOUT=1000

def portfolio(trained):
    ordered=[trained["candidates"][i] for i in trained["ranking"]]
    # Keep the strongest validation candidate as the deterministic control.
    best=np.array(ordered[0])
    rng=np.random.default_rng(145021)
    result=[ordered[0],BASE.tolist() if ordered[0]!=BASE.tolist() else ordered[1]]
    # Explore the two previously successful V13 strategies unchanged in their core decisions.
    old=read(ROOT/"iron-a0-v13"/"test-config.json")["weights"]
    result.extend([old[0],ordered[2%len(ordered)],old[1]])
    while len(result)<MAX_ROUTES:
        i=len(result)
        source=.5*best+.5*np.array(ordered[(i-5)%len(ordered)])
        candidate=rng.normal(source,DEV*(.65 if i%2 else 1.1))
        if i%4==1: # focus on early upgrades and a smaller deck
            candidate[[4,5,23]]=[.68,1.3,1.8]
        if i%4==2: # alternate map and shop emphasis
            candidate[[1,3,16]]=[2.7,2.5,1.2]
        if i%4==3: # seek stronger rewards early
            candidate[[2,17,5]]=[-1.4,2.4,-.35]
        if i%4==0:
            candidate[[7,10,13,18]]=[.8,1.4,6.,2.2]
        result.append(np.clip(candidate,LO,HI).tolist())
    return result


def cap(rows):
    # Route count is decided once on tuning seeds, before the first test episode.
    if len(rows)!=CALIBRATION:raise ValueError("Incomplete calibration")
    for limit,want in ((8,29),(10,28),(12,26),(16,22)):
        if sum(r["search"]["victory"] and len(r["attempts"])<=limit for r in rows)>=want:
            return limit
    return MAX_ROUTES


def lines(path):
    if not path.exists():return []
    return list(map(json.loads,path.read_text(encoding="utf8").splitlines()))


def fingerprints():
    files=[Path(__file__).with_name(s+".py") for s in ("v14_eval","v14_rollout","v14_train","v14_policy",
        "v13_policy","v12_policy","v11_policy","v10_agent","v9_agent","env","actions","verify_v8")]
    files.extend(ROOT/("iron-a0-v"+s) for s in ("8/deck.pt","9/student.pt","9/specialist.pt","10/build.pt","10/experts.pt","13/test-config.json","14/trained.json"))
    return {str(p.name if p.suffix==".py" else p.as_posix()):sha256(p.read_bytes()).hexdigest() for p in files}


def plan_for(test):
    all_weights=portfolio(read(RUN/"trained.json"))
    limit=cap(lines(RUN/"tune"/"games.jsonl")) if test else CAP_CALIBRATION
    seeds=[f"L14TEST{i:05}" for i in range(HOLDOUT)] if test else [f"L14TUNE{i:05}" for i in range(CALIBRATION)]
    return dict(seeds=seeds,weights=all_weights[:limit],limits={str(k):v for k,v in LIMITS.items()},
        game=game_info(),character="Ironclad",ascension=0,hashes=fingerprints(),search=True,
        required_wins=300 if test else None,required_repeats=2 if test else None)


def isolation(test,plan):
    folder=RUN/("test" if test else "tune")
    needle=b"L14TEST" if test else b"L14TUNE"
    for path in ROOT.rglob("*.jsonl"):
        if folder not in path.parents and needle in path.read_bytes():
            raise ValueError(f"Seed namespace collision in {path}")
    expected=set(plan["seeds"])
    if len(expected)!=len(plan["seeds"]):raise ValueError("Duplicate roots")


def summary(rows):
    doc=dict(count=len(rows))
    for arm in ("plain","search"):
        group=[x[arm] for x in rows]
        doc[arm]=dict(finished=sum(r["status"]=="finished" for r in group),
                      act3=sum(r["act"]==3 for r in group),boss3=sum(3 in r["boss_acts"] for r in group),
                      wins=sum(r["victory"] for r in group))
    attempts=[a for r in rows for a in r["attempts"]]
    trials=[t for a in attempts for t in a["trials"]]
    doc.update(routes=len(attempts),branches=len(trials),route_errors=sum(a["original"]["status"]!="finished" for a in attempts),
        branch_errors=sum("error" in t for t in trials),rejected=sum("rejected" in a for a in attempts),
        by_route=dict(Counter(str(len(r["attempts"])) for r in rows if r["search"]["victory"])))
    return doc


def evaluate(net,test,workers):
    net.guard(True)
    folder=RUN/("test" if test else "tune")
    plan=plan_for(test)
    isolation(test,plan)
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/"plan.json"
    log=folder/"games.jsonl"
    if manifest.exists():
        if plan!=read(manifest):raise ValueError("Frozen evaluation changed")
    elif log.exists(): raise ValueError("Unregistered evaluation")
    else:save(manifest,plan)
    rows=lines(log)
    seen={r["seed"] for r in rows}
    if len(seen)!=len(rows) or not seen.issubset(plan["seeds"]):raise ValueError("Bad continuation")
    todo=[s for s in plan["seeds"] if s not in seen]
    started=monotonic()
    print(folder,len(plan["weights"]),"routes per seed at most,",len(todo),"pending",flush=True)
    for seed,(first,final,attempts) in stream(net,todo,plan["weights"],workers,True):
        net.guard()
        for arm,(r,trace) in zip(("plain","search"),(first,final)):
            if r["victory"]:
                dest=folder/arm
                dest.mkdir(exist_ok=True)
                save(dest/(seed+".json"),dict(result=r,rows=trace))
        row=dict(seed=seed,plain=first[0],search=final[0],attempts=attempts)
        append(log,row)
        rows.append(row)
        if len(rows)%(10 if test else 4)==0:
            print(folder.name,len(rows),"plain",sum(r["plain"]["victory"] for r in rows),
                  "search",sum(r["search"]["victory"] for r in rows),
                  "routes",sum(len(r["attempts"]) for r in rows),"elapsed",round(monotonic()-started),flush=True)
    doc=summary(rows)
    save(folder/"summary.json",doc)
    print(doc,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("tune","test","both"))
    p.add_argument("--workers",type=int,default=16)
    args=p.parse_args()
    torch.set_num_threads(1)
    guard=Guard()
    guard(True)
    net=Strategist(ROOT,guard)
    if args.stage!="test":evaluate(net,False,args.workers)
    if args.stage!="tune":evaluate(net,True,args.workers)

