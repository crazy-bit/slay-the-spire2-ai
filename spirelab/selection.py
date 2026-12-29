"""Fixed validation set and immutable milestone promotion for V7."""
import json
import os
import shutil
from pathlib import Path

DEV = tuple(f"V7DEV{i:05}" for i in range(64))
TEST = tuple(f"V7TEST{i:05}" for i in range(256))


def score(report):
    rows=report["runs"]
    if sorted(x["seed"] for x in rows)!=list(DEV):
        raise ValueError("Selection requires the exact V7 development set")
    done=[x for x in rows if x["status"]=="finished"]
    # An incomplete game gets zero credit. Prefer finishing a game to floor farming.
    return sum(17*(x["act"]-1)+x["floor"]+20*(x["act"]>=3)+100*bool(x["victory"])
               for x in done)/len(rows)


def promote(run,report):
    run=Path(run)
    value=score(report)
    path=run/"best.json"
    best=json.loads(path.read_text(encoding="utf8")) if path.exists() else None
    eligible=report["finished"]>=61
    improved=eligible and (best is None or value>best["score"])
    if improved:
        name=report["checkpoint"]
        if name!="initial.pt" and name!=f'milestone-{report["training_steps"]:07}.pt':
            raise ValueError("Expected immutable checkpoint")
        best=dict(checkpoint=name,steps=report["training_steps"],score=value,
                  wins=report["wins"],finished=report["finished"])
        shutil.copyfile(run/name,run/"best.tmp")
        os.replace(run/"best.tmp",run/"best.pt")
        tmp=run/"best.json.tmp"
        tmp.write_text(json.dumps(best,indent=2),encoding="utf8")
        os.replace(tmp,path)
    report["selection"]=dict(score=value,eligible=eligible,promoted=improved,best=best)
    return best
