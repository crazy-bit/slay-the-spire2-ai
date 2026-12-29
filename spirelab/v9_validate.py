"""Compare stochastic boss rollouts on held-out training maps, independent of the main tournament."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
from .v9_collect import late_maps
from .distill import validation
from .v9_boss import play
from .experience import policy
from .train import load,append,save


def compare(base,teacher,run,repeats=6):
    held=[m for m in late_maps(base) if validation(m["seed"])]
    if not held or repeats<1 or (run/"stochastic.jsonl").exists():
        raise ValueError("Require a fresh validation run and nonempty maps")
    frozen=policy(teacher/"imitator.pt")
    scores=[]
    seen=set()
    with ThreadPoolExecutor(12) as pool:
        for checkpoint in [teacher/"imitator.pt",run/"boss.pt",run/"boss-last.pt"]:
            ck=load(checkpoint)
            k=ck.get("update",0)
            if k in seen:
                continue
            seen.add(k)
            net=policy(checkpoint)
            wins=hp=errors=0
            for j in range(repeats):
                rows=[]
                for start in range(0,len(held),12):
                    torch.manual_seed(9173+100*j+start)
                    rows.extend(play(base,held[start:start+12],frozen,net,pool,False)[0])
                append(run/"stochastic.jsonl",dict(update=k,repeat=j,rows=rows))
                wins+=sum(r["win"] for r in rows)
                hp+=sum(r["hp"] for r in rows if r["win"])
                errors+=sum(r["status"]!="finished" for r in rows)
            result=dict(update=k,checkpoint=checkpoint.name,attempts=repeats*len(held),
                        wins=wins,hp=hp,interrupted=errors)
            scores.append(result)
            print(result,flush=True)
    best=max(scores[1:],key=lambda x:(x["wins"],x["hp"],-x["interrupted"]))
    selected=load(run/best["checkpoint"])
    selected["mix"]=.40 if best["wins"]>scores[0]["wins"] else .20
    save(run/"specialist.pt",selected)
    (run/"specialist.json").write_text(json.dumps(dict(scores=scores,selected=best["update"],
                         mix=selected["mix"]),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("teacher",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    compare(a.base,a.teacher,a.run)
