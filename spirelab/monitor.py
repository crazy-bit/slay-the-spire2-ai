"""Read-only loopback dashboard. The trainer owns its append-only logs."""
import argparse
import gzip
import json
import mimetypes
import os
from pathlib import Path
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from . import videos

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"runs"
WEB=ROOT/"dashboard"
FILES={"metrics":"metrics.jsonl","episodes":"episodes.jsonl","evaluations":"evaluations.jsonl",
       "errors":"errors.jsonl"}
STATIC={"/":"index.html","/index.html":"index.html","/style.css":"style.css",
        "/videos":"videos.html","/videos.js":"videos.js","/videos.css":"videos.css",
        "/v8":"v8.html","/v8.js":"v8.js",
        "/v14":"v14.html","/v14.js":"v14.js",
        "/v13":"v13.html","/v13.js":"v13.js",
        "/v10":"v10.html","/v10.js":"v10.js",
        "/v9":"v9.html","/v9.js":"v9.js",
        "/app.js":"app.js","/scene.js":"scene.js","/mark.svg":"mark.svg"}


def read(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError,ValueError):
        return default


def tail(path, offset):
    rows=[]
    try:
        with path.open("rb") as f:
            size=os.fstat(f.fileno()).st_size
            start=offset if 0<=offset<=size else 0
            f.seek(start)
            if start:
                f.seek(start-1)
                if f.read(1)!=b"\n":
                    start=0
                    f.seek(0)
            pos=start
            for line in f:
                if not line.endswith(b"\n"):
                    break
                pos+=len(line)
                try:
                    obj=json.loads(line)
                    if isinstance(obj,dict):
                        rows.append(obj)
                except ValueError:
                    continue
            return {"from":start,"next":pos,"rows":rows}
    except FileNotFoundError:
        return {"from":0,"next":0,"rows":[]}


def available():
    if not RUNS.exists():
        return []
    return sorted([p.name for p in RUNS.iterdir()
                   if not p.is_symlink() and p.resolve().parent==RUNS.resolve()
                   and (p/"config.json").is_file() and (p/"metrics.jsonl").is_file()],
                  key=lambda n:(n=="iron-a0-1m",(RUNS/n/"metrics.jsonl").stat().st_mtime),
                  reverse=True)


def snapshot(name="",offsets=None):
    names=available()
    if not names:
        return {"names":[]}
    if name and name not in names:
        raise ValueError("unknown run")
    run=RUNS/(name or names[0])
    streams={k:tail(run/f,int((offsets or {}).get(k,0))) for k,f in FILES.items()}
    for e in streams["errors"]["rows"]:
        e["message"]=str(e.get("message","")).split("\n")[0][:240]
    bench=[]
    for filename in ("benchmark.json","verification.json"):
        raw=read(ROOT/"reports"/filename,{})
        bench.append([a["summary"] for a in raw.get("results",[])])
    return dict(names=names,name=run.name,time=time.time(),streams=streams,
                config=read(run/"config.json",{}),progress=read(run/"progress.json",{}),
                updated=(run/"metrics.jsonl").stat().st_mtime,benchmark=bench,
                fixed=read(run/"evaluation.json",[]))


class Handler(BaseHTTPRequestHandler):
    hosts=("127.0.0.1","localhost")
    def log_message(self,*args):
        pass

    def send_data(self, data, mime):
        self.send_response(200)
        if len(data)>2048 and "gzip" in self.headers.get("Accept-Encoding",""):
            data=gzip.compress(data,compresslevel=3)
            self.send_header("Content-Encoding","gzip")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data:; frame-ancestors 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self):
        if not videos.ROUTE.fullmatch(urlsplit(self.path).path):
            return self.send_error(404)
        self.do_GET()

    def do_GET(self):
        if self.headers.get("Host","").split(":")[0] not in self.hosts:
            return self.send_error(403)
        u=urlsplit(self.path)
        try:
            media=videos.ROUTE.fullmatch(u.path)
            if media:
                return videos.stream(self,RUNS,media)
            if u.path=="/api/videos":
                return self.send_data(json.dumps(videos.library(RUNS),ensure_ascii=False,
                                                allow_nan=False).encode(),"application/json")
            if u.path in STATIC:
                p=WEB/STATIC[u.path]
                mime="application/javascript" if p.suffix==".js" else mimetypes.guess_type(p.name)[0]
                return self.send_data(p.read_bytes(),mime or "application/octet-stream")
            if u.path=="/api/v14":
                from .v14_report import snapshot as experiment_report
                doc=experiment_report(RUNS)
                return self.send_data(json.dumps(doc,ensure_ascii=False,allow_nan=False,
                                                separators=(",",":")).encode(),"application/json")
            if u.path=="/api/v13":
                from .v13_report import snapshot as training_report
                doc=training_report(RUNS)
                return self.send_data(json.dumps(doc,ensure_ascii=False,allow_nan=False,
                                                separators=(",",":")).encode(),"application/json")
            if u.path=="/api/v10":
                from .v10_report import snapshot_v10
                doc=snapshot_v10(RUNS/"iron-a0-v10")
                return self.send_data(json.dumps(doc,ensure_ascii=False,allow_nan=False,
                                                separators=(",",":")).encode(),"application/json")
            if u.path=="/api/v9":
                from .v9_report import snapshot_v9
                doc=snapshot_v9(RUNS/"iron-a0-v9")
                return self.send_data(json.dumps(doc,ensure_ascii=False,allow_nan=False,
                                                separators=(",",":")).encode(),"application/json")
            if u.path=="/api/v8":
                from .v8_report import snapshot_v8
                doc=snapshot_v8(RUNS/"iron-a0-v8")
                return self.send_data(json.dumps(doc,ensure_ascii=False,allow_nan=False,
                                                separators=(",",":")).encode(),"application/json")
            if u.path=="/api/data":
                q={k:v[0] for k,v in parse_qs(u.query).items()}
                data=snapshot(q.get("run",""),q)
                return self.send_data(json.dumps(data,ensure_ascii=False,allow_nan=False,
                                                separators=(",",":")).encode(),"application/json")
            self.send_error(404)
        except (ValueError,OverflowError):
            self.send_error(400)
        except (BrokenPipeError,ConnectionResetError):
            pass


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8791)
    args=p.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        print(f"SpirePilotLab http://127.0.0.1:{server.server_port}/",flush=True)
        server.serve_forever()


if __name__=="__main__":
    main()
