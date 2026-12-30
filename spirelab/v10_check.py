"""Paired final-room diagnostics. Held-out maps do not count as independent full games."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import torch
from .distill import validation
from .v10_agent import Planner
from .v10_collect import maps,simulate
from .train import append


def paired(base,teacher,prev,run):
    stored={r["source"]:r for r in map(json.loads,(run/"corpus"/"index.jsonl").read_text(encoding="utf8").splitlines())}
    dest=run/"held.jsonl"
    if dest.exists():
        raise FileExistsError(dest)
    net=Planner(teacher,prev,run)
    with ThreadPoolExecutor(12) as pool:
        for m in maps(base):
            if m["floor"]!=13 or not validation(m["seed"]):
                continue
            row=stored[m["key"]]
            for first in range(0,len(row["trials"]),12):
                group=row["trials"][first:first+12]
                outcomes=simulate(base,[(m,t["mode"]) for t in group],net,pool)
                for t,(_,(result,_)) in zip(group,outcomes):
                    append(dest,dict(seed=m["seed"],source=m["key"],boss=row["boss"],mode=t["mode"],
                                     before=t,after=result))
            print("Held map",m["seed"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("base","teacher","previous","run"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    paired(a.base,a.teacher,a.previous,a.run)
