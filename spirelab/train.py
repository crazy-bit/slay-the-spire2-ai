"""PPO runner for the real headless game. Each --updates value is additional work."""
import argparse
from datetime import datetime
import json
import os
import time
import traceback
from pathlib import Path
from time import perf_counter

import torch

from .env import ROOT, ROLES
from .rl.features import SCHEMA
from .rl.ppo import Policy, update
from .rl.rollout import Collector
from .rl.curriculum import Curriculum
from .rl.practice import Practice
from .selection import DEV, promote


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="New output directory. Existing checkpoints are protected.")
    p.add_argument("--resume", type=Path, help="Continue latest.pt and restart games on fresh seeds")
    p.add_argument("--init-from", type=Path, help="Initialize a new run from compatible model weights only")
    p.add_argument("--curriculum",action="store_true",help="Enable V4 full-run milestone rewards")
    p.add_argument("--hierarchical",action="store_true",help="V5 shared encoder and three decision policies")
    p.add_argument("--practice",action="store_true",help="V6 mixed full-run and Act 2 starts")
    p.add_argument("--endgame",action="store_true",help="V7 Act 3 starts and development-set promotion")
    p.add_argument("--map-source",type=Path,help="Optional prior V6 training directory")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--updates",type=int,default=10)
    group.add_argument("--target-steps",type=int,help="Finish the first complete rollout reaching this total")
    p.add_argument("--eval-every",type=int,default=0,help="Evaluate every N steps (24 V3, 32 V4, 64 V5 seeds)")
    p.add_argument("--save-every",type=int,default=10)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--envs",type=int,default=8)
    p.add_argument("--prefetch",type=int,default=2)
    p.add_argument("--horizon",type=int,default=64)
    p.add_argument("--limit",type=int,default=1800)
    p.add_argument("--timeout",type=float,default=20.)
    p.add_argument("--character",choices=ROLES,default="Ironclad")
    p.add_argument("--ascension",type=int,choices=range(11),default=0)
    p.add_argument("--seed",type=int,default=73)
    p.add_argument("--width",type=int,default=96)
    p.add_argument("--layers",type=int,default=3)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--minibatch",type=int,default=64)
    p.add_argument("--lr",type=float,default=0.0003)
    p.add_argument("--gamma",type=float,default=.995)
    p.add_argument("--lam",type=float,default=.95)
    p.add_argument("--clip",type=float,default=.2)
    p.add_argument("--target-kl",type=float,default=.03)
    p.add_argument("--ent-coef",type=float,default=.01)
    p.add_argument("--vf-coef",type=float,default=.5)
    p.add_argument("--sparse",action="store_true",help="Use only terminal +/-1 rewards")
    return p


def resolve_device(value):
    if value=="auto":
        value="cuda" if torch.cuda.is_available() else "cpu"
    if value=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install a CUDA build of torch or use --device cpu.")
    return torch.device(value)


def load(path):
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["schema"]!=SCHEMA:
        raise ValueError("Observation schema differs")
    return state


def save(path, state):
    tmp=path.with_suffix(".tmp")
    torch.save(state,tmp)
    os.replace(tmp,path)


def append(path, data):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")


def game_info():
    path=ROOT/"local.json"
    if not path.is_file():
        raise FileNotFoundError("Build the V1/V2 host with setup_lab.py first")
    info=json.loads(path.read_text(encoding="utf-8-sig"))
    return {k:info[k] for k in ("version","commit","sha256")}


def main(argv=None):
    p=parser()
    args=p.parse_args(argv)
    if args.eval_every<0 or (args.target_steps is not None and args.target_steps<1):
        p.error("Invalid evaluation period or step target")
    if args.resume and (args.run or args.init_from):
        p.error("resume cannot be combined with run or init-from")
    if args.curriculum and args.sparse:
        p.error("curriculum requires shaped rewards")
    if args.practice and not args.resume and not (args.curriculum and args.hierarchical):
        p.error("--practice requires --hierarchical --curriculum")
    if args.endgame and not args.resume and not args.practice:
        p.error("--endgame requires --practice")
    if args.map_source and (args.resume or not args.endgame):
        p.error("--map-source requires a new endgame run")
    if not args.resume:
        if not args.run:
            args.run=ROOT/"runs"/datetime.now().strftime("ppo-%Y%m%d-%H%M%S")
        if args.run.exists():
            p.error("Use a new directory, or --resume for an existing run")
        if args.init_from and not args.init_from.is_file():
            p.error("Initial checkpoint does not exist")
    if os.name=="nt":
        import msvcrt
        if not args.resume:
            args.run.mkdir(parents=True,exist_ok=False)
        directory=args.resume.parent if args.resume else args.run
        with (directory/"writer.lock").open("a+b") as lock:
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                p.error("Another trainer owns this run")
            return train(p,args,argv,created=not args.resume)
    return train(p,args,argv)


def train(p,args,argv,created=False):
    dynamic={"run","resume","init_from","updates","device","threads","save_every","target_steps","eval_every","map_source"}
    state=load(args.resume) if args.resume else None
    game=game_info()
    if state:
        if args.endgame and not state["config"].get("endgame"):
            p.error("Use --init-from to start an endgame run")
        if args.practice and not state["config"].get("practice"):
            p.error("Use --init-from to start practice")
        if args.hierarchical and not state["config"].get("hierarchical"):
            p.error("Use --init-from to migrate to a new V5 run")
        if args.curriculum and not state["config"].get("curriculum"):
            p.error("Use --init-from for a new curriculum")
        if game!=state["game"]:
            p.error("game fingerprint changed; use a new run")
        if args.resume.name!="latest.pt":
            p.error("resume from latest.pt to keep the metric timeline intact")
        run=args.resume.resolve().parent
        import sys
        supplied={s.split("=")[0] for s in (sys.argv[1:] if argv is None else argv)}
        for k,v in state["config"].items():
            if "--"+k.replace("_","-") in supplied and getattr(args,k)!=v:
                p.error(f"resume requires original {k}={v}")
            setattr(args,k,v)
    else:
        run=args.run.resolve()
    if min(args.threads,args.envs,args.horizon,args.epochs,args.minibatch,args.layers,
           args.heads,args.width,args.limit,args.updates,args.save_every)<1 or args.prefetch<0:
        p.error("invalid batch size, model size or step count")
    if not (0<args.gamma<=1 and 0<=args.lam<=1 and 0<args.clip<1 and args.lr>0
            and args.timeout>0 and args.target_kl>=0 and args.width%args.heads==0):
        p.error("invalid PPO or attention parameters")
    device=resolve_device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    spec=dict(width=args.width,layers=args.layers,heads=args.heads)
    if args.hierarchical:
        spec["hierarchical"]=True
    model=Policy(**spec).to(device)
    groups=model.parameters()
    if args.hierarchical:
        shared=[p for n,p in model.named_parameters() if not n.startswith(("actors.","critics."))]
        groups=[dict(params=shared,lr=args.lr*.25),dict(params=model.actors.parameters()),
                dict(params=model.critics.parameters())]
    optim=torch.optim.AdamW(groups,lr=args.lr,eps=1e-5,weight_decay=.001)
    config={k:v for k,v in vars(args).items() if k not in dynamic}
    params=sum(x.numel() for x in model.parameters())
    steps=episodes=count=next_seed=0
    prior_maps=state.get("maps") if state else None
    drills=state.get("drills",0) if state else 0
    origin=state.get("origin") if state else None
    course=Curriculum(state.get("course") if state else None) if args.curriculum else None
    if course and state and not state.get("boss_guard") and (run/"episodes.jsonl").exists():
        with (run/"episodes.jsonl").open(encoding="utf8") as f:
            course.restore_verified_window(e for e in map(json.loads,f) if e["update"]<=state["update"])
    if args.init_from:
        source=load(args.init_from)
        migrate=args.hierarchical and not source["spec"].get("hierarchical")
        expected={k:v for k,v in spec.items() if not (migrate and k=="hierarchical")}
        if (source["game"]!=game or source["spec"]!=expected or
                source["config"]["character"]!=args.character or
                source["config"]["ascension"]!=args.ascension):
            p.error("initial model does not match game, architecture, character or ascension")
        if migrate:
            model.import_single(source["model"])
        else:
            model.load_state_dict(source["model"])
        origin=dict(checkpoint=args.init_from.name, steps=source["steps"])
        if args.hierarchical:
            origin["run"]=args.init_from.parent.name
            if course and source.get("course"):
                course=Curriculum(dict(stage=source["course"]["stage"]))
                origin["stage"]=course.stage
        del source
    if state:
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        steps,episodes,count,next_seed=(state[k] for k in ("steps","episodes","update","next_seed"))
        torch.set_rng_state(state["rng"])
        if device.type=="cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    elif not created:
        run.mkdir(parents=True,exist_ok=False)
    practice=Practice(run,args.seed,prior_maps,args.endgame) if args.practice else None
    if args.map_source:
        old=load(args.map_source/"latest.pt")
        if (old["game"]!=game or old["config"]["character"]!=args.character or
                old["config"]["ascension"]!=args.ascension):
            p.error("Map source game or character differs")
        practice.import_training(args.map_source,old["maps"])
        print("Imported training starts:",len(practice.items),flush=True)
        del old
    print(f"{run} | {device} | {params:,} params | {args.character} A{args.ascension} | "
          f"{args.envs} x {args.horizon} | starting at {steps:,} steps",flush=True)

    def snapshot():
        return dict(schema=SCHEMA,game=game,spec=spec,config=config,model=model.state_dict(),
                    optimizer=optim.state_dict(),steps=steps,episodes=episodes,update=count,
                    course=course.state() if course else None,origin=origin,boss_guard=True,
                    next_seed=next_seed,rng=torch.get_rng_state(),maps=practice.items if practice else [],drills=drills,
                    cuda_rng=torch.cuda.get_rng_state() if device.type=="cuda" else None)
    if not args.resume:
        (run/"config.json").write_text(json.dumps(dict(game=game,model=spec,params=params,
             training=config,origin=origin,torch=str(torch.__version__)),indent=2),encoding="utf-8")
        save(run/"initial.pt",snapshot())
    target=args.target_steps
    started=time.time()
    def status(phase):
        tmp=run/"progress.tmp"
        tmp.write_text(json.dumps(dict(pid=os.getpid(),phase=phase,started=started,at=time.time(),
            update=count,steps=steps,target=target,eval_every=args.eval_every)),encoding="utf-8")
        os.replace(tmp,run/"progress.json")
    if target and steps>=target:
        status("complete")
        return
    status("starting")
    if args.endgame and args.eval_every and not (run/"evaluation.json").exists():
        from .evaluate import evaluate
        status("evaluating")
        with torch.random.fork_rng(devices=[]):
            baseline=evaluate(run/"initial.pt",DEV,min(args.envs,12),device,args.limit)
        promote(run,baseline)
        (run/"evaluation.json").write_text(json.dumps([baseline]),encoding="utf8")
    start=perf_counter()
    last=count+args.updates
    with Collector(args,next_seed,course,practice) as collector:
        while (steps<target if target else count<last):
            if (run/"pause.request").exists():
                status("paused")
                return
            status("training")
            previous=steps
            data, finished, errors, mean_r=collector.sample(model,device)
            sampled=perf_counter()
            stats=update(model,optim,data,args,device)
            count+=1
            steps+=len(data[0])
            next_seed=collector.next_seed
            partial=[e for e in finished if "start_floor" in e]
            finished=[e for e in finished if "start_floor" not in e]
            done=[e for e in finished if not e["truncated"]]
            episodes+=len(done)
            dt=perf_counter()-start
            metrics=dict(update=count,steps=steps,at=time.time(),episodes=episodes,finished=len(done),
                wins=sum(bool(e["win"]) for e in done),truncated=len(finished)-len(done),
                invalid=len(errors),reward_per_step=mean_r,device=str(device),
                sample_s=sampled-start,train_s=dt-(sampled-start),steps_per_s=len(data[0])/dt,
                **stats)
            if course:
                metrics["course"]=course.metrics()
                metrics["boss_guard"]=True
            if practice:
                drills+=sum(not e["truncated"] for e in partial)
                metrics["practice"]=dict(maps=len(practice.items),drills=drills,
                    steps=collector.drill_steps,act2_steps=collector.act2_steps,
                    passed=sum(e["start_act"]==2 and e["act"]>=3 and not e["truncated"] for e in partial),
                    rejected=len(practice.errors))
                if args.endgame:
                    drills3=[e for e in partial if e["start_act"]==3 and not e["truncated"]]
                    metrics["practice"].update(act3_steps=collector.act3_steps,
                        maps3=sum(x.get("act")==3 for x in practice.items),drills3=len(drills3),
                        wins3=sum(bool(e["win"]) for e in drills3),
                        boss3=sum(any(f["act"]==3 and f["room"]=="Boss" for f in e["fights"]) for e in drills3))
                errors.extend(practice.errors)
                practice.errors.clear()
            checkpoint=snapshot()
            save(run/"latest.pt",checkpoint)
            if count%args.save_every==0:
                save(run/f"update-{count:06}.pt",checkpoint)
            for row in finished:
                if "decisions" in row:
                    decisions=row.pop("decisions")
                    append(run/"victories.jsonl",dict(update=count,seed=row["seed"],rows=decisions))
                append(run/"episodes.jsonl",dict(update=count,**row))
            for row in partial:
                append(run/"practice.jsonl",dict(update=count,**row))
            for error in errors:
                append(run/"errors.jsonl",dict(update=count,**error))
            append(run/"metrics.jsonl",metrics)
            print(f"update={count} steps={steps} episodes={episodes} "
                  f"rollout_wins={metrics['wins']}/{len(done)} invalid={len(errors)} "
                  f"steps/s={metrics['steps_per_s']:.1f} kl={stats['approx_kl']:.5f} "
                  f"entropy={stats['entropy']:.3f}",flush=True)
            if args.eval_every and (steps//args.eval_every>previous//args.eval_every
                                    or (args.endgame and previous<50000<=steps)
                                    or (target and steps>=target)):
                status("evaluating")
                path=run/f"milestone-{steps:07}.pt"
                save(path,checkpoint)
                # Preserve the training RNG even while creating a separate inference model.
                try:
                    from .evaluate import evaluate
                    with torch.random.fork_rng(devices=[]):
                        seeds=(DEV if args.endgame else
                               [f"V6VAL{i:05}" for i in range(128)] if practice else
                               [f"V5VAL{i:05}" for i in range(64)] if args.hierarchical else
                               [f"V4VAL{i:05}" for i in range(32)] if course else
                               [f"V3EVAL{i:05}" for i in range(24)])
                        report=evaluate(path,seeds,min(args.envs,12 if practice else 8),device,args.limit)
                    if args.endgame:
                        promote(run,report)
                    append(run/"evaluations.jsonl",report)
                except Exception:
                    traceback.print_exc()
                    append(run/"errors.jsonl",dict(update=count,step=steps,message="Evaluation failed"))
            start=perf_counter()
    status("complete")


if __name__=="__main__":
    main()
