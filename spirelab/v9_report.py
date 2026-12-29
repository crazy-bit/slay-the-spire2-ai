"""Local and self-contained reporting for the V9 tournament."""
import argparse
import json
from pathlib import Path
from .monitor import WEB,RUNS,read,tail
from .v8_report import snapshot_v8


def snapshot_v9(run):
    result=snapshot_v8(run,9)
    def stream(name):
        return tail(run/name,0)["rows"]
    rows=stream("teacher/index.jsonl")
    result.update(ppo=stream("ppo.jsonl"),
        boss=[dict(update=r["update"],wins=r["wins"],count=len(r["rows"])) for r in stream("boss-val.jsonl")],
        expert=read(run/"specialist.json",{}),verified=read(run/"verified.json",{}),
        teacher=dict(attempts=len(rows),planned=sum(r.get("planned",0) for r in rows),
                     changed=sum(r.get("overrides",0) for r in rows)))
    return result


def render(run):
    data=json.dumps(snapshot_v9(run),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    data=data.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    page=(WEB/"v9.html").read_text(encoding="utf8")
    code=(WEB/"v9.js").read_text(encoding="utf8")
    return page.replace('<script src="/v9.js"></script>',
        '<script type="application/json" id="data">'+data+'</script><script>'+code+'</script>')


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--run",type=Path,default=RUNS/"iron-a0-v9")
    args=p.parse_args()
    if args.out.suffix.lower()!=".html":
        p.error("Expect .html")
    with args.out.open("x",encoding="utf8") as f:
        f.write(render(args.run))
