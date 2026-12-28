"""Play one complete test episode and write a compact action trace."""
import argparse
from pathlib import Path
import json
from spirelab import Env, baseline
from spirelab.env import ROLES, ROOT
from spirelab.route import choose


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed",default="run_1")
    p.add_argument("--character",choices=ROLES,default="Ironclad")
    p.add_argument("--ascension",type=int,default=0)
    p.add_argument("--lang",choices=("en","zh"),default="en")
    p.add_argument("--route",action="store_true",help="Use the cross-act smoke test policy")
    p.add_argument("--output",type=Path,default=ROOT/"reports/episode.jsonl")
    cfg=p.parse_args()
    policy=choose if cfg.route else baseline
    cfg.output.parent.mkdir(exist_ok=True,parents=True)
    with Env(cfg.character,cfg.ascension,lang=cfg.lang) as env, cfg.output.open("w",encoding="utf-8") as out:
        state=env.reset(cfg.seed)
        print("Seed",cfg.seed,"role",cfg.character,"A",cfg.ascension,"pid",env.proc.pid)
        last=None
        while True:
            ctx=state["context"]
            key=(ctx["act"],ctx["floor"],state["decision"])
            if key!=last:
                print(*key,"HP",state["player"]["hp"],"gold",state["player"]["gold"])
                last=key
            i=policy(state,env.actions)
            row=dict(step=env.steps+1,seed=env.seed,context=ctx,decision=state["decision"],
                     hp=state["player"]["hp"],index=i,action=env.actions[i])
            state,reward,done,limit,_=env.step(i)
            row.update(reward=reward,terminated=done,truncated=limit,next_hp=state["player"]["hp"],
                       next_context=state["context"],victory=state.get("victory"))
            print(json.dumps(row,ensure_ascii=False),file=out)
            if done or limit:
                print("steps",env.steps,"winner",state.get("victory"),"truncated",limit,cfg.output)
                return int(limit)


if __name__=="__main__":
    raise SystemExit(main())
