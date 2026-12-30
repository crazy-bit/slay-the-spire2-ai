"""Verify a 1,000-root paired holdout and independently replay every win."""
from concurrent.futures import ThreadPoolExecutor
import torch
from .v14_eval import RUN,ROOT,HOLDOUT,read,save,lines,summary,Guard,Strategist,plan_for,isolation
from .v14_rollout import LIMITS,stream
from .verify_v8 import replay


def validate(folder):
    plan=read(folder/"plan.json")
    if plan!=plan_for(True):raise ValueError("Configuration or weights changed")
    isolation(True,plan)
    data=lines(folder/"games.jsonl")
    if sorted(r["seed"] for r in data)!=plan["seeds"] or len(data)!=HOLDOUT:
        raise ValueError("Expected 1000 unique seeds")
    for r in data:
        a=r["attempts"]
        if not 1<=len(a)<=len(plan["weights"]):raise ValueError("Route count")
        if not r["search"]["victory"] and len(a)!=len(plan["weights"]):raise ValueError("Incomplete search")
        plain=a[0]["original"]
        if plain["victory"] and "rejected" in a[0]:plain=dict(plain,status="unverified",victory=False)
        if r["plain"]!=plain:raise ValueError("Greedy trace differs")
        for i,attempt in enumerate(a):
            if attempt["route"]!=i or any(attempt[k]["seed"]!=r["seed"] for k in ("original","result")):
                raise ValueError("Wrong route or seed")
            attempts={}
            for t in attempt["trials"]:
                key=(t["act"],t["floor"],t["room"])
                count=attempts.get(key,0)+1
                if t["retry"]!=count or count>LIMITS.get((t["act"],t["room"]),0):
                    raise ValueError("Combat budget exceeded")
                attempts[key]=count
            if attempt["result"]["victory"] and "rejected" not in attempt:
                if i!=len(a)-1 or r["search"]!=attempt["result"] or attempt["proof"]["seed"]!=r["seed"]:
                    raise ValueError("Missing winning trace")
        if r["search"]["victory"] and ("proof" not in a[-1] or a[-1]["result"]!=r["search"]):
            raise ValueError("No accepted search win")
        if r["plain"]["victory"] and not r["search"]["victory"]:raise ValueError("Lost a plain win")
        for arm in ("plain","search"):
            row=r[arm]
            if row["seed"]!=r["seed"]:raise ValueError("Seed mismatch")
            if row["victory"] and (row["status"]!="finished" or row["boss_acts"]!=[1,2,3] or row["act"]!=3):
                raise ValueError("Invalid victory")
    if summary(data)!=read(folder/"summary.json"):raise ValueError("Totals mismatch")
    return plan,data


def audit():
    torch.set_num_threads(1)
    guard=Guard()
    guard(True)
    folder=RUN/"test"
    plan,data=validate(folder)
    verified={}
    def confirm(arm,r):
        guard(True)
        record=read(folder/arm/(r["seed"]+".json"))
        if record["result"]!=r[arm]:raise ValueError("Result differs from saved trace")
        evidence=replay(record)
        if arm=="search" and evidence!=r["attempts"][-1]["proof"]:raise ValueError("Replay differs")
        return evidence
    with ThreadPoolExecutor(10) as pool:
        for arm in ("plain","search"):
            jobs=[pool.submit(confirm,arm,r) for r in data if r[arm]["victory"]]
            verified[arm]=[]
            for job in jobs:
                guard()
                verified[arm].append(job.result())
                if len(verified[arm])%25==0:print("verified",arm,len(verified[arm]),flush=True)
    repeats=[]
    seeds=[p["seed"] for p in verified["plain"]]
    if seeds:
        net=Strategist(ROOT,guard)
        for seed,(first,_,attempts) in stream(net,seeds,plan["weights"][:1],10,False):
            if len(attempts)!=1 or attempts[0]["trials"]:raise ValueError("Unexpected repeat search")
            r,trace=first
            repeats.append(dict(seed=seed,win=r["victory"],same=trace==read(folder/"plain"/(seed+".json"))["rows"]))
    success=len(verified["search"])>=300 and sum(r["win"] and r["same"] for r in repeats)>=2
    result=dict(count=len(data),game=plan["game"],verified=verified,repeats=repeats,success=success)
    save(folder/"verified.json",result)
    print("verified search",len(verified["search"]),"plain",len(seeds),"reproduced",sum(x["win"] and x["same"] for x in repeats),"goal",success,flush=True)


if __name__=="__main__":audit()

