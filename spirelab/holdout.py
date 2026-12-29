"""One frozen comparison. Never feeds holdout results into selection or training."""
import argparse
import json
import os
from pathlib import Path
import time
import torch
from .compare import render, floor
from .evaluate import evaluate
from .selection import TEST


def write(path, value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding="utf8")
    os.replace(tmp,path)


def test_frozen(run):
    progress=json.loads((run/"progress.json").read_text(encoding="utf8"))
    if progress["phase"] not in ("complete","testing","test_failed"):
        raise ValueError("Training is not complete")
    best=json.loads((run/"best.json").read_text(encoding="utf8"))
    path=run/"holdout.json"
    models=[("V6 起点","initial.pt",False),("验证集最佳",best["checkpoint"],False),
            ("最佳加前瞻",best["checkpoint"],True),("最后一轮","latest.pt",False)]
    reports=json.loads(path.read_text(encoding="utf8")) if path.exists() else []
    def status(phase):
        progress.update(phase=phase,at=time.time(),holdout=[
            dict(label=m[0],steps=r["training_steps"],finished=r["finished"],wins=r["wins"],
                 passed=sum(x.get("act",0)==3 and x["status"]=="finished" for x in r["runs"]),
                 floors=sum(floor(x) for x in r["runs"] if x["status"]=="finished")/max(1,r["finished"]))
            for m,r in zip(models,reports)])
        write(run/"progress.json",progress)
    try:
        for i,(label,checkpoint,search) in enumerate(models):
            if i<len(reports):
                previous=reports[i]
                if (previous["checkpoint"]!=checkpoint or previous["search"]!=search
                        or [x["seed"] for x in previous["runs"]]!=list(TEST)
                        or previous.get("round")!=progress["steps"]):
                    raise ValueError("Existing holdout belongs to another comparison")
                continue
            status("testing")
            result=evaluate(run/checkpoint,TEST,12,"cpu",1800,search=search)
            result["round"]=progress["steps"]
            reports.append(result)
            write(path,reports)
            print(checkpoint,search,result["finished"],result["wins"],flush=True)
        (run/"holdout.html").write_text(render(reports,[m[0] for m in models]),encoding="utf8")
        status("complete")
    except Exception:
        status("test_failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    torch.set_num_threads(4)
    test_frozen(p.parse_args().run)
