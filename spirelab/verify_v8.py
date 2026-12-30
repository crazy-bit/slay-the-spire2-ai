"""Replay recorded victories from step one, without models, saves or search."""
import argparse
import json
from pathlib import Path
from .env import Env
from .compare import match,read_reports
from .trace import label
from .train import game_info


def replay(record):
    result=record["result"]
    seed=result["seed"]
    rows=record["rows"]
    if not result["victory"] or result["steps"]!=len(rows) or not rows:
        raise ValueError("Not a complete victory")
    with Env(max_steps=1800) as e:
        e.reset(seed)
        for i,x in enumerate(rows,1):
            s=e.state
            c=s["context"]
            before=[i,c["act"],c["floor"],c.get("room_type"),s.get("round"),s["player"]["hp"],
                    [[v["name"],v["hp"]] for v in s.get("enemies") or []]]
            if before!=[x[k] for k in ("i","act","floor","room","round","hp","foes")]:
                raise ValueError(f"{seed} step {i} observation changed")
            a=x["cmd"]
            if a not in e.actions or label(s,a)!=x["text"]:
                raise ValueError(f"{seed} step {i} different action")
            s,_,done,cut,_=e.step(e.actions.index(a))
            if s["player"]["hp"]!=x["after"] or cut or done!=(i==len(rows)):
                raise ValueError(f"{seed} step {i} transition changed")
        if not s.get("victory") or e.boss_acts!={1,2,3}:
            raise ValueError("Unverified victory")
        return dict(seed=seed,steps=e.steps,hp=s["player"]["hp"],bosses=sorted(e.boss_acts))


def audit(run,count,version=8):
    if version not in (8,9,10):
        raise ValueError("Unsupported version")
    tags=["control",f"v{version}test-blend",f"v{version}test-search"]
    if version>=9:
        tags.insert(0,"control-plain")
    reports=read_reports([run/(tag+".json") for tag in tags])
    groups,paired=match(reports)
    expected={f"V{version}TEST{i:05}" for i in range(count)}
    if set(groups[0])!=expected:
        raise ValueError("Seed set mismatch")
    out=dict(game=game_info(),attempts=count,paired=len(paired),verified=[])
    for tag,group,report in zip(tags,groups,reports):
        wins=0
        for seed,r in group.items():
            if r["status"]!="finished":
                continue
            if not set(range(1,r["act"]+int(bool(r["victory"]))))<=set(r["boss_acts"]):
                raise ValueError(f"{seed} skipped boss")
            if not r["victory"]:
                continue
            record=json.loads((run/tag/(seed+".json")).read_text(encoding="utf8"))
            if any(record["result"][k]!=r[k] for k in ("seed","steps","act","floor","victory","boss_acts")):
                raise ValueError("Replay and report disagree")
            proof=dict(tag=tag,**replay(record))
            print(proof,flush=True)
            out["verified"].append(proof)
            wins+=1
        if wins!=report["wins"] or report["finished"]!=sum(r["status"]=="finished" for r in group.values()):
            raise ValueError("Summary mismatch")
    (run/"verified.json").write_text(json.dumps(out,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--count",type=int,default=256)
    args=p.parse_args()
    audit(args.run,args.count)
