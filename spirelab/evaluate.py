"""Greedy evaluation on fixed seeds disjoint from V3 training seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean
import torch
from .env import Env, HostError
from .rl.ppo import Policy, act, observe
from .train import game_info, load, resolve_device
from .rl.lookahead import plan


def evaluate(path, seeds, workers, device, limit, search=False):
    state=load(path)
    if state["game"]!=game_info():
        raise ValueError("Host fingerprint mismatch")
    cfg=state["config"]
    model=Policy(**state["spec"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    rows=[]
    overrides={seed:0 for seed in seeds}
    with ThreadPoolExecutor(workers) as pool:
        for base in range(0,len(seeds),workers):
            group=seeds[base:base+workers]
            envs=[Env(cfg["character"],cfg["ascension"],max_steps=limit) for s in group]
            try:
                list(pool.map(lambda e,s:e.reset(s),envs,group))
                live=envs[:]
                while live:
                    obs=[observe(e.state,e.actions,model.hierarchical) for e in live]
                    picks,_,_=act(model,obs,device,greedy=True)
                    if search:
                        for j,e in enumerate(live):
                            picks[j],why=plan(e.state,e.actions,picks[j])
                            overrides[e.seed]+=int(why is not None)
                    jobs=[pool.submit(e.step,i) for e,i in zip(live,picks)]
                    pending=[]
                    for e,job in zip(live,jobs):
                        try:
                            s,_,d,t,_=job.result()
                        except HostError as ex:
                            rows.append(dict(seed=e.seed,status="error",overrides=overrides[e.seed],
                                message=str(ex).splitlines()[0][:200]))
                            continue
                        if d or t:
                            ctx=s["context"]
                            rows.append(dict(seed=e.seed,steps=e.steps,act=ctx["act"],floor=ctx["floor"],
                                boss_acts=sorted(e.boss_acts),victory=s.get("victory"),overrides=overrides[e.seed],
                                status="finished" if d else "truncated"))
                        else:
                            pending.append(e)
                    live=pending
            finally:
                for e in envs:
                    e.close()
    done=[x for x in rows if x["status"]=="finished"]
    return dict(checkpoint=path.name,training_steps=state["steps"],character=cfg["character"],search=search,
        ascension=cfg["ascension"],finished=len(done),incomplete=len(rows)-len(done),
        wins=sum(bool(x["victory"]) for x in done),
        mean_act=mean(x["act"] for x in done) if done else None,
        mean_floor_in_act=mean(x["floor"] for x in done) if done else None,
        runs=sorted(rows,key=lambda x:x["seed"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints",type=Path,nargs="+")
    p.add_argument("--episodes",type=int,default=16)
    p.add_argument("--suite",choices=("V3EVAL","V4VAL","V5VAL","V6VAL","V7DEV","V7TEST"),default="V3EVAL")
    p.add_argument("--search",action="store_true")
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--limit",type=int,default=1800)
    p.add_argument("--device",choices=("cpu","cuda","auto"),default="cpu")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if min(args.episodes,args.workers,args.limit)<1:
        p.error("episodes, workers and limit must be positive")
    torch.set_num_threads(4)
    device=resolve_device(args.device)
    seeds=[f"{args.suite}{i:05}" for i in range(args.episodes)]
    out=args.output or args.checkpoints[0].parent/"evaluation.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    results=[]
    for path in args.checkpoints:
        report=evaluate(path,seeds,args.workers,device,args.limit,args.search)
        results.append(report)
        print({k:v for k,v in report.items() if k!="runs"},flush=True)
    out.write_text(json.dumps(results,indent=2),encoding="utf-8")
    if any(r["incomplete"] for r in results):
        raise SystemExit("Evaluation contains incomplete episodes; inspect "+str(out))


if __name__=="__main__":
    main()
