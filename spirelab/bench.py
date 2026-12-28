"""Measure fixed-seed full episodes with independent .NET processes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from .actions import baseline
from .env import Env, HostError, ROLES, ROOT


def episode(job):
    seed, character, cfg = job
    t0 = perf_counter()
    record = dict(seed=seed, character=character, status="error")
    times, counts = [], Counter()
    digest = hashlib.sha256()
    with Env(character, cfg.ascension, timeout=cfg.timeout, max_steps=cfg.limit) as e:
        try:
            state = e.reset(seed)
            record.update(pid=e.proc.pid, reset_s=round(perf_counter()-t0, 5))
            while True:
                counts[state["decision"]] += 1
                choice = baseline(state, e.actions)
                digest.update(json.dumps([state, e.actions[choice]], sort_keys=True,
                                         separators=(",", ":")).encode())
                before = perf_counter()
                state, reward, terminal, truncated, info = e.step(choice)
                times.append(perf_counter()-before)
                if terminal or truncated:
                    digest.update(json.dumps(state, sort_keys=True).encode())
                    record.update(status="finished" if terminal else "truncated",
                                  victory=state.get("victory") if terminal else None,
                                  act=state["context"]["act"], floor=state["context"]["floor"],
                                  hp=state["player"]["hp"], trace=digest.hexdigest())
                    break
        except HostError as ex:
            record.update(error=str(ex)[:1400])
        record.update(decisions=dict(counts), steps=len(times), step_s=round(sum(times), 6))
    record.update(elapsed_s=round(perf_counter()-t0, 5))
    return record, times


def measure(n, jobs):
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        data = list(pool.map(episode, jobs))
    wall = perf_counter()-start
    rows = [r for r, _ in data]
    ok = [r for r in rows if r["status"] == "finished"]
    latencies = sorted(t for row, times in data if row["status"] == "finished" for t in times)
    steps = sum(r["steps"] for r in ok)
    def ms(p):
        return round(latencies[math.ceil(p*len(latencies))-1]*1000, 3) if latencies else None
    summary = dict(workers=n, episodes=len(rows), completed=len(ok),
                   wins=sum(bool(r["victory"]) for r in ok), steps=steps,
                   wall_s=round(wall, 3), steps_per_s=round(steps/wall, 2),
                   games_per_min=round(60*len(ok)/wall, 2),
                   avg_reset_s=round(sum(r["reset_s"] for r in ok)/len(ok), 3) if ok else None,
                   step_p50_ms=ms(.5), step_p95_ms=ms(.95))
    return dict(summary=summary, runs=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", nargs="+", type=int, default=[1,4,8])
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--character", choices=ROLES+("all",), default="Ironclad")
    p.add_argument("--ascension", type=int, choices=range(11), default=0)
    p.add_argument("--limit", type=int, default=3000)
    p.add_argument("--timeout", type=float, default=25)
    p.add_argument("--prefix", default="run_")
    p.add_argument("--output", type=Path, default=ROOT/"reports/benchmark.json")
    cfg=p.parse_args()
    if min(cfg.workers)<1 or max(cfg.workers)>cfg.episodes:
        p.error("workers must be within 1..episodes")
    roles=ROLES if cfg.character=="all" else (cfg.character,)
    jobs=[(cfg.prefix+str(i//len(roles)+1), roles[i%len(roles)], cfg) for i in range(cfg.episodes)]
    cfg.output.parent.mkdir(exist_ok=True,parents=True)
    config=ROOT/"local.json"
    metadata=json.loads(config.read_text(encoding="utf-8-sig")) if config.exists() else {}
    report=dict(local_time=datetime.now().isoformat(timespec="seconds"), ascension=cfg.ascension,
                engine={k:metadata.get(k) for k in ("version","commit","sha256")},
                policy="first candidate, prefer HEAL at rest", results=[])
    passed=True
    for n in cfg.workers:
        result=measure(n,jobs)
        rows=result["runs"]
        if report["results"]:
            reference=report["results"][0]["runs"]
            mismatch=[i for i,(a,b) in enumerate(zip(reference,rows))
                      if not a.get("trace") or a["trace"]!=b.get("trace")]
            result["unmatched_indices"]=mismatch
            passed=passed and not mismatch
        if result["summary"]["completed"]!=len(jobs):
            passed=False
        report["results"].append(result)
        cfg.output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        print(result["summary"],"unmatched",result.get("unmatched_indices",[]),flush=True)
        for r in rows:
            if r["status"]!="finished":
                print(r["character"],r["seed"],r["status"],r.get("error","")[:200],flush=True)
    print(cfg.output)
    return 0 if passed else 1


if __name__=="__main__":
    raise SystemExit(main())
