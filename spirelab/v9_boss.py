"""On-policy PPO solely on final boss fights, from verified training maps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from types import SimpleNamespace
import numpy as np
import torch
from .v9_collect import late_maps
from .distill import validation
from .experience import policy,reset
from .train import append,load,save
from .env import Env,HostError
from .rl.ppo import act,observe,gae,update


def boss(s):
    return (s["context"]["act"]==3 and s["context"].get("room_type")=="Boss"
            and s["decision"] in ("combat_play","card_select"))


def reward(before,after,done):
    """Potential changes cancel over a complete episode apart from discounting."""
    def potential(s):
        hp=s["player"]["hp"]/max(1,s["player"]["max_hp"])
        foes=sum(x["hp"] for x in s.get("enemies") or [])
        return .7*hp-min(1.4,foes/480)
    final=(3.0 if after.get("victory") else -3.0) if done else .995*potential(after)
    return final-potential(before)


def training_data(episodes):
    obs,picks,lp,values,advantages,returns=[],[],[],[],[],[]
    for ep in episodes:
        if not ep:
            continue
        states,actions,logs,vals,rewards=zip(*ep)
        v=np.asarray(vals,np.float32)
        boot=np.r_[v[1:],np.float32(0)]
        boundaries=np.zeros(len(v),bool)
        boundaries[-1]=True
        a,r=gae(np.asarray(rewards,np.float32)[:,None],v[:,None],boot[:,None],
                boundaries[:,None],gamma=.995,lam=.97)
        obs.extend(states)
        picks.extend(actions)
        lp.extend(logs)
        values.extend(vals)
        advantages.extend(a[:,0])
        returns.extend(r[:,0])
    return (obs,np.asarray(picks,np.int64),*(np.asarray(x,np.float32) for x in
            (lp,values,advantages,returns)))


@torch.no_grad()
def play(base,items,frozen,net,pool,greedy):
    envs=[Env(max_steps=480) for _ in items]
    paths=[[] for _ in items]
    complete=[]
    records=[]
    try:
        def finish(i,status,error=None):
            s=envs[i].state or {}
            records.append(dict(key=items[i]["key"],seed=items[i]["seed"],status=status,
                boss_steps=len(paths[i]),win=status=="finished" and bool(s.get("victory")),
                hp=s.get("player",{}).get("hp",0),error=error))
            if status=="finished" and paths[i]:
                complete.append(paths[i])
            envs[i].close()
        init=[pool.submit(reset,e,base,(m["seed"],m)) for e,m in zip(envs,items)]
        live=[]
        for i,f in enumerate(init):
            try:
                f.result()
                live.append(i)
            except HostError as ex:
                finish(i,"error",str(ex).splitlines()[0])
        while live:
            jobs={}
            for active in (False,True):
                group=[i for i in live if boss(envs[i].state)==active]
                if not group:
                    continue
                obs=[observe(envs[i].state,envs[i].actions,True) for i in group]
                picks,lp,val=act(net if active else frozen,obs,"cpu",greedy=greedy or not active)
                for i,o,k,l,v in zip(group,obs,picks,lp,val):
                    e=envs[i]
                    jobs[i]=(e.state,(o,k,l,v) if active else None,pool.submit(e.step,k))
            pending=[]
            for i,(before,step,f) in jobs.items():
                try:
                    s,_,done,cut,_=f.result()
                    if step is not None:
                        paths[i].append((*step,reward(before,s,done)))
                    if cut or done:
                        finish(i,"finished" if done else "cut")
                    elif paths[i] and not boss(s):
                        finish(i,"error","unexpected boss boundary")
                    else:
                        pending.append(i)
                except HostError as ex:
                    finish(i,"error",str(ex).splitlines()[0])
            live=pending
        return records,complete
    finally:
        for e in envs:
            e.close()


def tune(base,teacher,run,rounds=48,width=16):
    torch.manual_seed(91)
    rng=random.Random(91)
    run.mkdir(exist_ok=True,parents=True)
    if (run/"ppo.jsonl").exists():
        raise ValueError("Use fresh PPO output")
    maps=late_maps(base)
    train=[m for m in maps if not validation(m["seed"])]
    held=[m for m in maps if validation(m["seed"])]
    if not held or not train or min(rounds,width)<1:
        raise ValueError("Insufficient training or validation maps")
    frozen=policy(teacher/"imitator.pt")
    net=policy(teacher/"imitator.pt")
    ck=load(teacher/"imitator.pt")
    net.requires_grad_(False)
    groups=[]
    for module,lr in [(net.actors["combat"],.000065),(net.critics["combat"],.0002),
                      (net.blocks[-1],.000017)]:
        module.requires_grad_(True)
        groups.append(dict(params=module.parameters(),lr=lr))
    opt=torch.optim.AdamW(groups,eps=1e-5)
    cfg=SimpleNamespace(epochs=2,minibatch=96,clip=.16,target_kl=.025,ent_coef=.008,vf_coef=.2)
    steps=0
    best=None
    queue=[]
    with ThreadPoolExecutor(width) as pool:
        for k in range(rounds+1):
            if k:
                if len(queue)<width:
                    queue+=rng.sample(train,len(train))
                items,queue=queue[:width],queue[width:]
                rows,episodes=play(base,items,frozen,net,pool,False)
                data=training_data(episodes)
                if not data[0]:
                    raise RuntimeError("No valid boss transitions")
                net.eval()
                stats=update(net,opt,data,cfg,"cpu")
                steps+=len(data[0])
                for row in rows:
                    append(run/"drills.jsonl",dict(update=k,**row))
                info=dict(update=k,steps=steps,battles=len(episodes),wins=sum(r["win"] for r in rows),
                          interrupted=sum(r["status"]!="finished" for r in rows),
                          kl=stats["approx_kl"],entropy=stats["entropy"],loss=stats["policy_loss"])
                append(run/"ppo.jsonl",info)
                print("PPO",k,"boss steps",steps,"wins",info["wins"],flush=True)
            if k%12==0 or k==rounds:
                net.eval()
                rows=[]
                for start in range(0,len(held),width):
                    rows.extend(play(base,held[start:start+width],frozen,net,pool,True)[0])
                wins=sum(r["win"] for r in rows)
                hp=sum(r["hp"] for r in rows if r["win"])
                score=(wins,hp)
                append(run/"boss-val.jsonl",dict(update=k,steps=steps,wins=wins,hp=hp,rows=rows))
                print("Validation",k,wins,hp,flush=True)
                saved={key:ck[key] for key in ("schema","game","spec","config")}
                saved.update(steps=steps,model=net.state_dict(),update=k,validation_wins=wins)
                if k and (best is None or score>best):
                    best=score
                    save(run/"boss.pt",saved)
                if k==rounds:
                    save(run/"boss-last.pt",saved)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("teacher",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--rounds",type=int,default=48)
    p.add_argument("--width",type=int,default=16)
    a=p.parse_args()
    torch.set_num_threads(3)
    tune(a.base,a.teacher,a.run,a.rounds,a.width)
