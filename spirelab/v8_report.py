"""Read V8 metrics and held-out games. The offline export needs no Python or web server."""
import argparse
import json
from pathlib import Path
import re
from .monitor import WEB,RUNS,read,tail
from .compare import match,floor


def snapshot_v8(run,version=8):
    if version not in (8,9,10):
        raise ValueError("Unsupported version")
    prefix=f"v{version}test"
    def stream(name):
        return tail(run/name,0)["rows"]
    fit=read(run/"fit.json",{})
    result=dict(fit=fit,bc=stream("imitation.jsonl"),deck=stream("deck.jsonl"),
                groups=[],paired=[],traces=[],trials={},complete=False)
    reports=[]
    tags=(["control-plain"] if version>=9 else [])+["control",prefix+"-blend",prefix+"-search"]
    for tag in tags:
        doc=read(run/(tag+".json"),None)
        if doc is None:
            rows=stream(tag+"/games.jsonl")
        else:
            reports.append(doc)
            rows=doc["runs"]
        done=[r for r in rows if r["status"]=="finished"]
        result["groups"].append(dict(total=len(rows),finished=len(done),
            wins=[r["seed"] for r in done if r["victory"]],
            errors=[dict(seed=r["seed"],message=r.get("message") or r["status"])
                    for r in rows if r["status"]!="finished"]))
        if tag==prefix+"-search":
            roots=[b for r in rows for b in r["branches"]]
            trials=[t for b in roots for t in b["trials"]]
            result["trials"]=dict(roots=len(roots),tested=len(trials),
                failed=sum(t["status"] in ("error","limit") for t in trials),
                planned=sum(b["chosen"] is not None for b in roots),
                changed=sum(b["chosen"] not in (None,0) for b in roots),
                executed=sum(r["replayed"] for r in rows),diverged=sum(r["diverged"] for r in rows))
        for r in done:
            if not (r["victory"] or ((version>=9 or tag!="control") and 3 in r["boss_acts"])):
                continue
            seed=r["seed"]
            if not re.fullmatch(prefix.upper()+"[0-9]{5}",seed):
                raise ValueError("Unexpected seed")
            trace=read(run/tag/(seed+".json"),None)
            if version==8 and tag=="control" and trace is None:
                continue
            if trace is None or any(trace["result"][k]!=r[k] for k in
                ("seed","victory","boss_acts","act","floor","status","steps")) or len(trace["rows"])!=r["steps"]:
                raise ValueError("Invalid replay")
            result["traces"].append(dict(seed=seed,group=len(result["groups"])-1,win=r["victory"],
                rows=[[x[k] for k in ("i","act","floor","room","round","hp","after","text","original","foes")]
                    for x in trace["rows"]]))
    result["traces"].sort(key=lambda x:(not x["win"],-x["group"],x["seed"]))
    if len(reports)==len(tags):
        groups,seeds=match(reports)
        for seed in seeds:
            def compact(r):
                return [floor(r),r["act"],r["floor"],3 in r["boss_acts"],bool(r["victory"])]
            result["paired"].append([seed]+[compact(g[seed]) for g in groups])
        result["complete"]=True
    return result


def render(run):
    data=json.dumps(snapshot_v8(run),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    data=data.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    page=(WEB/"v8.html").read_text(encoding="utf8")
    code=(WEB/"v8.js").read_text(encoding="utf8")
    return page.replace('<script src="/v8.js"></script>',
        '<script type="application/json" id="data">'+data+'</script><script>'+code+'</script>')


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--run",type=Path,default=RUNS/"iron-a0-v8")
    args=p.parse_args()
    if args.out.suffix.lower()!=".html":
        p.error("Expect .html")
    with args.out.open("x",encoding="utf8") as f:
        f.write(render(args.run))
