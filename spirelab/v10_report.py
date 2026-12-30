"""V10 dashboard: boss practice and independent evaluation are separate."""
import argparse
import json
from pathlib import Path
from .v8_report import snapshot_v8
from .monitor import WEB,RUNS,read,tail


def snapshot_v10(run):
    result=snapshot_v8(run,10)
    def stream(path):
        return tail(run/path,0)["rows"]
    rows=stream("corpus/index.jsonl")
    trials=[t for r in rows for t in r["trials"]]
    pool=[]
    for k in range(3):
        maps=[r for r in rows if r.get("boss")==k and r["floor"]==13]
        done=[t for r in maps for t in r["trials"] if t["status"]=="finished"]
        pool.append(dict(maps=len(maps),attempts=len(done),wins=sum(t["win"] for t in done),
            solved=sum(r["rate"]>0 for r in maps)))
    report=[]
    for tag in ("control","v10test-search"):
        games=read(run/(tag+".json"),{}).get("runs",[])
        bosses=[b for g in games if g["status"]=="finished" for b in g["branches"]
                if b["act"]==3 and b["room"]=="Boss"]
        report.append(dict(total=len(bosses),stuck=sum(b["chosen"] is None for b in bosses),
            wins=sum(bool(g["victory"]) for g in games)))
    result.update(pool=pool,bosses=report,maps=len(rows),attempts=len(trials),
                  build=stream("build.jsonl"),learning=stream("experts.jsonl"),
                  verified=read(run/"verified.json",{}))
    return result


def render(run):
    data=json.dumps(snapshot_v10(run),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    data=data.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    page=(WEB/"v10.html").read_text(encoding="utf8")
    code=(WEB/"v10.js").read_text(encoding="utf8")
    return page.replace('<script src="/v10.js"></script>',
        '<script type="application/json" id="data">'+data+'</script><script>'+code+'</script>')


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--run",type=Path,default=RUNS/"iron-a0-v10")
    a=p.parse_args()
    if a.out.suffix.lower()!=".html":
        p.error("Expect .html")
    with a.out.open("x",encoding="utf8") as f:
        f.write(render(a.run))
