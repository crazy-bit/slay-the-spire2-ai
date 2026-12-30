"""Verify the frozen test against new processes. No map snapshots or branch search."""
from .v13_eval import RUN, read, save, game_info
from .v13_rollout import LIMITS
from .v11_policy import Guard
from .verify_v8 import replay
from .v13_train import ROOT, Strategist
from .v13_rollout import stream
import json
import torch
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path


def validate(folder,version):
    config=read(folder.parent/"test-config.json")
    plan=read(folder/"plan.json")
    expected=[f"L{version}TEST{i:05}" for i in range(1000)]
    if config["weights"]!=[read(folder.parent/s/"checkpoint.json")["champion"] for s in ("train0","train1")]:
        raise ValueError("Test weights differ from registered checkpoints")
    for module,registered in config["hashes"].items():
        if sha256(Path(__file__).with_name(module+".py").read_bytes()).hexdigest()!=registered:
            raise ValueError("Source changed: "+module)
    if (plan["seeds"]!=expected or config["weights"]!=plan["weights"] or not plan["search"]
            or plan["character"]!="Ironclad" or plan["ascension"]!=0 or plan["game"]!=game_info()
            or plan["limits"]!={str(k):v for k,v in LIMITS.items()}):
        raise ValueError("Inconsistent registered plan")
    rows=list(map(json.loads,(folder/"games.jsonl").read_text(encoding="utf8").splitlines()))
    if sorted(x["seed"] for x in rows)!=expected:
        raise ValueError("Need every held-out seed precisely once")
    for split in folder.parent.glob("*"):
        if not split.is_dir() or split==folder: continue
        for log in split.rglob("games.jsonl"):
            if any(json.loads(line)["seed"] in expected for line in log.read_text(encoding="utf8").splitlines()):
                raise ValueError("Holdout seed in training or validation")
    for x in rows:
        attempts=x["attempts"]
        greedy=attempts[0]["original"]
        if greedy["victory"] and "rejected" in attempts[0]:
            greedy=dict(greedy,status="unverified",victory=False)
        if (len(attempts)>len(plan["weights"]) or x["plain"]!=greedy
                or [a["route"] for a in attempts]!=list(range(len(attempts)))):
            raise ValueError("Route accounting")
        if not x["search"]["victory"] and len(attempts)!=len(plan["weights"]):
            raise ValueError("Incomplete search budget")
        for a in attempts:
            if a["original"]["seed"]!=x["seed"] or a["result"]["seed"]!=x["seed"]:
                raise ValueError("Wrong branch seed")
            for trial in a["trials"]:
                if not 1<=trial["retry"]<=LIMITS.get((trial["act"],trial["room"]),0):
                    raise ValueError("Branch budget exceeded")
        if x["search"]["victory"] and not (x["search"]==attempts[-1]["result"] and
                attempts[-1].get("proof",{}).get("seed")==x["seed"]):
            raise ValueError("Missing evidence")
        for arm in ("plain","search"):
            r=x[arm]
            if r["seed"]!=x["seed"]: raise ValueError("Wrong seed")
            if r["victory"] and (r["status"]!="finished" or r["boss_acts"]!=[1,2,3]):
                raise ValueError("Invalid victory")
    summary=read(folder/"summary.json")
    if summary["count"]!=len(rows): raise ValueError("Count mismatch")
    for arm in ("plain","search"):
        if summary[arm]["wins"]!=sum(x[arm]["victory"] for x in rows):
            raise ValueError("Win count mismatch")
    return plan,rows


def audit(folder=RUN/"test",version=13,policy=Strategist):
    guard=Guard()
    guard(True)
    plan,rows=validate(folder,version)
    proof={}
    def confirm(arm,x):
        guard(True)
        record=read(folder/arm/(x["seed"]+".json"))
        if record["result"]!=x[arm]: raise ValueError("Report and trace disagree")
        verified=replay(record)
        print(arm,verified,flush=True)
        return verified
    with ThreadPoolExecutor(8) as pool:
        for arm in ("plain","search"):
            jobs=[pool.submit(confirm,arm,x) for x in rows if x[arm]["victory"]]
            proof[arm]=[j.result() for j in jobs]
    # Re-run the actual greedy controller on the winning seeds, in addition to command replay.
    torch.set_num_threads(1)
    winners=[v["seed"] for v in proof["plain"]]
    repeats=[]
    if winners:
        net=policy(ROOT,guard)
        for seed,(first,_,_) in stream(net,winners,plan["weights"][:1],6,False):
            r,lines=first
            rec=read(folder/"plain"/(seed+".json"))
            repeats.append(dict(seed=seed,win=r["victory"],same=lines==rec["rows"]))
    success=len(proof["search"])>=30 and sum(v["win"] for v in repeats)>=2
    doc=dict(game=game_info(),count=len(rows),verified=proof,repeats=repeats,success=success)
    save(folder/"verified.json",doc)
    print("Verified",len(proof["search"]),"/ 1000. Repeat wins",sum(v["win"] for v in repeats),"Goal",success)


if __name__=="__main__": audit()

