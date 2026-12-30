"""One offline decision per independent seed. Greedy is its logged first rollout."""
import json
import argparse
from time import monotonic
import torch
from .v13_rollout import stream,LIMITS
from .v13_train import RUN, ROOT, Guard, Strategist, INITIAL, save
from .train import append,game_info


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def suite(net,folder,seeds,weights,workers,branch=True):
    folder.mkdir(parents=True,exist_ok=True)
    log=folder/"games.jsonl"
    plan=dict(seeds=seeds,weights=weights,search=branch,limits={str(k):v for k,v in LIMITS.items()},
              game=game_info(),character="Ironclad",ascension=0)
    if (folder/"plan.json").exists():
        if read(folder/"plan.json")!=plan:
            raise ValueError("Plan changed. Use a fresh seed suite.")
    else:
        save(folder/"plan.json",plan)
    rows=list(map(json.loads,log.read_text(encoding="utf8").splitlines())) if log.exists() else []
    seen={r["seed"] for r in rows}
    if len(seeds)!=len(set(seeds)) or len(rows)!=len(seen) or not seen.issubset(seeds):
        raise ValueError("Seed contamination or duplicates")
    todo=[s for s in seeds if s not in seen]
    start=monotonic()
    for seed,(first,final,attempts) in stream(net,todo,weights,workers,branch):
        for name,(r,lines) in zip(("plain","search"),(first,final)):
            if r["victory"] or 3 in r["boss_acts"] and lines:
                path=folder/name
                path.mkdir(exist_ok=True)
                save(path/(seed+".json"),dict(result=r,rows=lines))
        item=dict(seed=seed,plain=first[0],search=final[0],attempts=attempts)
        append(log,item)
        rows.append(item)
        if len(rows)%10==0 or final[0]["victory"]:
            print(folder.name,len(rows),"plain",sum(x["plain"]["victory"] for x in rows),
                  "search",sum(x["search"]["victory"] for x in rows),
                  "boss3",sum(3 in x["search"]["boss_acts"] for x in rows),
                  "sec",round(monotonic()-start),flush=True)
    summary=dict(count=len(rows))
    for arm in ("plain","search"):
        group=[x[arm] for x in rows]
        summary[arm]=dict(finished=sum(r["status"]=="finished" for r in group),
                          act3=sum(r["act"]==3 for r in group),boss3=sum(3 in r["boss_acts"] for r in group),
                          wins=sum(r["victory"] for r in group))
    summary["routes"]=sum(len(r["attempts"]) for r in rows)
    summary["branches"]=sum(len(a["trials"]) for r in rows for a in r["attempts"])
    save(folder/"summary.json",summary)
    print(summary,flush=True)


def main():
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=["smoke","tune","test"])
    a.add_argument("--workers",type=int,default=12)
    args=a.parse_args()
    torch.set_num_threads(1)
    guard=Guard()
    guard(True)
    net=Strategist(ROOT,guard)
    if args.stage=="smoke":
        suite(net,RUN/"smoke",[f"L13TR0{i:05}" for i in range(20)],[INITIAL.tolist()],args.workers)
    elif args.stage=="tune":
        suite(net,RUN/"tune",[f"L13TUNE{i:05}" for i in range(100)],[INITIAL.tolist()],args.workers)
    else:
        plan=read(RUN/"test-config.json")
        suite(net,RUN/"test",[f"L13TEST{i:05}" for i in range(1000)],plan["weights"],args.workers)


if __name__=="__main__": main()

