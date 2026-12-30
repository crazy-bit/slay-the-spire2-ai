"""Local training and evaluation summary, with separate splits and route counts."""
import json


def rows(path):
    if not path.is_file(): return []
    data=path.read_bytes().splitlines(keepends=True)
    return [json.loads(v) for v in data if v.endswith(b"\n")]


def stats(records):
    return dict(count=len(records),completed=sum(r["status"]=="finished" for r in records),
        act3=sum(r["act"]==3 for r in records),boss=sum(3 in r["boss_acts"] for r in records),
        wins=sum(r["victory"] for r in records))


def snapshot(runs):
    logs=[]
    arms=[]
    games=[]
    for v in (14,):
        root=runs/f"iron-a0-v{v}"
        for stage in sorted(root.glob("*")):
            if not stage.is_dir(): continue
            grouped=[r for path in stage.glob("*/games.jsonl") for r in rows(path)]
            if grouped:
                logs.append(dict(version=v,stage=stage.name,**stats(grouped)))
            if stage.name not in ("test","tune","smoke"): continue
            records=rows(stage/"games.jsonl")
            if not records: continue
            proof=stage/"verified.json"
            doc=json.loads(proof.read_text(encoding="utf8")) if proof.exists() else {}
            plan=json.loads((stage/"plan.json").read_text(encoding="utf8"))
            arms.append(dict(version=v,stage=stage.name,limit=len(plan["weights"]),
                plain=stats([r["plain"] for r in records]),search=stats([r["search"] for r in records]),
                routes=sum(len(r["attempts"]) for r in records),
                trials=sum(len(a["trials"]) for r in records for a in r["attempts"]),
                verified=len(doc.get("verified",{}).get("search",[])),
                repeats=sum(r["win"] for r in doc.get("repeats",[])),success=doc.get("success",False)))
            if stage.name=="test":
                for r in records:
                    games.append(dict(seed=r["seed"],plain=r["plain"]["victory"],search=r["search"]["victory"],
                        status=r["search"]["status"],act=r["search"]["act"],floor=r["search"]["floor"],
                        routes=len(r["attempts"]),trials=sum(len(a["trials"]) for a in r["attempts"])))
    return dict(logs=logs,arms=arms,games=games)
