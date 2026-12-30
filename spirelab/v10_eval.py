"""Fixed-seed V10 tournament. Run controls independently of model fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import torch
from .train import append, game_info
from .v8 import play_group

TAGS=("control-plain","control","v10test-blend","v10test-search")


def benchmark(teacher,previous,run,tag,count=1000,workers=16):
    if tag not in (*TAGS,"dev") or min(count,workers)<1:
        raise ValueError("Bad tournament configuration")
    planning=tag not in ("control-plain","v10test-blend")
    prefix="V10DEV" if tag=="dev" else "V10TEST"
    files=[teacher/"deck.pt",previous/"student.pt",previous/"specialist.pt"]
    if tag in ("control","control-plain"):
        from .v9_agent import Student
        net=Student(None,teacher,previous)
    else:
        from .v10_agent import Planner
        net=Planner(teacher,previous,run)
        files.extend([run/"build.pt",run/"experts.pt"])
    manifest=dict(game=game_info(),tag=tag,count=count,prefix=prefix,workers=workers,
        weights=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files])
    folder=run/tag
    folder.mkdir(parents=True,exist_ok=True)
    meta=folder/"manifest.json"
    path=folder/"games.jsonl"
    if meta.exists():
        if json.loads(meta.read_text())!=manifest:
            raise ValueError("Settings or weights changed. Choose another run.")
    elif path.exists():
        raise ValueError("Missing manifest")
    else:
        meta.write_text(json.dumps(manifest,indent=2))
    rows=list(map(json.loads,path.read_text(encoding="utf8").splitlines())) if path.exists() else []
    prev={r["seed"] for r in rows}
    seeds=[f"{prefix}{i:05}" for i in range(count)]
    if len(prev)!=len(rows) or not prev.issubset(seeds):
        raise ValueError("Existing results incompatible")
    pending=[s for s in seeds if s not in prev]
    with ThreadPoolExecutor(max_workers=max(12,workers)) as pool:
        for start in range(0,len(pending),workers):
            batch=play_group(net,pending[start:start+workers],pool,planning,folder)
            for r in batch:
                append(path,r)
            rows.extend(batch)
            print(tag,len(rows),"/",count,"interrupted",sum(r["status"]!="finished" for r in rows),flush=True)
    done=[r for r in rows if r["status"]=="finished"]
    report=dict(checkpoint=tag,character="Ironclad",ascension=0,planning=planning,
        finished=len(done),incomplete=len(rows)-len(done),wins=sum(bool(r["victory"]) for r in done),
        runs=sorted(rows,key=lambda r:r["seed"]))
    path=run/(tag+".json")
    path.with_suffix(".tmp").write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("teacher",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("tag",choices=[*TAGS,"dev"])
    p.add_argument("--count",type=int,default=1000)
    p.add_argument("--workers",type=int,default=16)
    a=p.parse_args()
    torch.set_num_threads(3)
    benchmark(a.teacher,a.previous,a.run,a.tag,a.count,a.workers)
