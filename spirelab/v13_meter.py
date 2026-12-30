import sys,time,subprocess,os,json,shutil,threading,queue
from pathlib import Path

def check():
    p=subprocess.Popen([shutil.which("codex"),"app-server"],stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding="utf8",
        creationflags=subprocess.CREATE_NO_WINDOW)
    messages=queue.Queue()
    def reader():
        for line in p.stdout:
            messages.put(json.loads(line))
        messages.put(None)
    t=threading.Thread(target=reader,daemon=True)
    t.start()
    def request(n,method,params):
        message={"method":method,"params":params}
        if n is not None: message["id"]=n
        p.stdin.write(json.dumps(message)+"\n")
        p.stdin.flush()
        if n is None:return
        while True:
            obj=messages.get(timeout=20)
            if not obj: raise RuntimeError("no response")
            if obj.get("id")==n:
                if "error" in obj: raise RuntimeError(obj["error"].get("message","read failed")[:120])
                return obj["result"]
    try:
        request(1,"initialize",{"clientInfo":{"name":"spirelab_meter","title":"SpireLab Meter","version":"1.0"}})
        request(None,"initialized",{})
        result=request(2,"account/rateLimits/read",{})
        r=(result.get("rateLimitsByLimitId") or {}).get("codex") or result["rateLimits"]
        values=[100-x["usedPercent"] for x in (r.get("primary"),r.get("secondary")) if x and x.get("usedPercent") is not None]
        if not values or not 0<=min(values)<=100:raise RuntimeError("no window")
        data=dict(remaining=min(values),time=int(time.time()))
        path=Path(os.environ["SPIRELAB_ALLOWANCE"])
        tmp=path.with_suffix(".new")
        tmp.write_text(json.dumps(data),encoding="utf8")
        tmp.replace(path)
        print(data,flush=True)
        return data["remaining"]
    finally:
        p.stdin.close()
        try:p.wait(3)
        except subprocess.TimeoutExpired:p.terminate();p.wait()

if __name__=="__main__":
    while True:
        try:
            if check()<50:sys.exit(50)
        except Exception as ex:
            print(type(ex).__name__,str(ex)[:140],flush=True)
            if "--watch" not in sys.argv: sys.exit(1)
        if "--watch" not in sys.argv:break
        time.sleep(58)

