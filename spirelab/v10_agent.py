"""Boss-aware card and relic choices, with matched V9/V10 search budgets."""
import numpy as np
import torch
from .v9_agent import Student,tactical
from .v9_boss import boss
from .v9_resources import prioritize
from .v10_features import build_features,boss_id,traits,BOSSES
from .v10_fit import BuildNet
from .rl.ppo import Policy,observe,collate
from .rl.features import SCHEMA
from .train import game_info


def card_plan(s,c):
    """Visible deck coverage and card-relic interactions; no seed or future act lookup."""
    deck=s["player"]["deck"]
    count=len(deck)
    who=boss_id(s)
    z=sum((traits(v) for v in deck),np.zeros(16,np.float32))
    r=sum((traits(v) for v in s["player"].get("relics",[])),np.zeros(16,np.float32))
    t=traits(c)
    copies=sum(x.get("name")==c.get("name") for x in deck)
    stats=c.get("stats") or {}
    cost=max(0,c.get("card_cost",c.get("cost")) or 0)
    # Coverage first, then synergy. Preserve room to skip low-impact duplicates.
    value=.25*bool(c.get("upgraded"))+.18*(c.get("rarity")=="Rare")
    value+=.24*(t[0] and count<13)
    value+=t[2]*(.60 if z[2]<count*.31 else .12)
    value+=t[3]*(.72 if z[3]<count*.17 else .28)
    value+=t[7]*(1. if z[7]<2 else .12)
    value+=.43*(t[5] and z[5]<3)+.48*(t[6] and z[6]<2)
    value+=.55*(t[1] and z[1]<3)
    if (stats.get("strengthpower") or (t[4] and t[1])):
        value+=1.55 if z[4]<3 else .5
    value+=.33*(t[13] and z[4]+r[4]>=1)
    value+=.26*(t[9] and z[9]>=5)+.38*(t[8] and r[8]>0)
    value+=.33*(t[10] and r[10]+r[11]>0)
    value+=.30*(t[12] and z[3]>=3)
    value-=.19*max(0,cost-1)+.35*max(0,copies-1)
    if who==0:
        value+=.52*t[4]+.34*t[1]+.32*t[5]
    elif who==1:
        value+=.85*t[7]+.28*t[6]+.24*t[3]
    elif who==2:
        value+=.46*t[2]+.34*t[6]+.44*t[4]
    return float(np.clip(value,-1.2,3.2))


def resource_scores(s,actions,raw,build,scale):
    if s["decision"] not in ("card_reward","shop"):
        return raw
    reward=s["decision"]=="card_reward"
    size=len(s["player"]["deck"])
    who=boss_id(s)
    current=build_features(s) if who>=0 else None
    offers=[]
    # Center before scaling. Absolute logits from different states need not be comparable.
    out=(raw-np.median(raw))*(.30 if reward and size>=14 else (.53 if reward else .50))
    for i,a in enumerate(actions):
        op,args=a["action"],a["args"]
        extra={}
        if op in ("select_card_reward","buy_card"):
            c=s["cards"][args["card_index"]]
            extra["card"]=c
            out[i]+=card_plan(s,c)
            if op=="buy_card":
                out[i]-=.65+.003*c["cost"]+.045*max(0,size-18)
        elif op=="skip_card_reward":
            out[i]+=min(3.8,.30+.203*max(0,size-16))
        elif op=="buy_relic":
            c=s["relics"][args["relic_index"]]
            extra["relic"]=c
            out[i]+=1.45-min(.75,c["cost"]/320)
        elif op=="remove_card":
            out[i]+=.65+.045*max(0,size-17)
        elif op=="buy_potion" and who>=0:
            out[i]+=.60
        if current is not None:
            offers.append(build_features(s,**extra) if extra else current)
    if current is not None:
        values=build(torch.from_numpy(np.stack([current]+offers)),
                     torch.full((len(actions)+1,),who,dtype=torch.long)).detach().numpy()
        out+=np.clip((values[1:]-values[0])*scale,-.80,.80)
    return out


class Planner(Student):
    def __init__(self,teacher,previous,run):
        super().__init__(None,teacher,previous)
        ck=torch.load(run/"experts.pt",map_location="cpu",weights_only=True)
        if ck["names"]!=list(BOSSES) or ck["game"]!=game_info() or ck["schema"]!=SCHEMA:
            raise ValueError("Invalid specialist or game version")
        self.experts=[]
        self.weights=ck["mix"]
        for state in ck["models"]:
            expert=Policy(**ck["spec"])
            expert.load_state_dict(state)
            self.experts.append(expert.eval())
        ck=torch.load(run/"build.pt",map_location="cpu",weights_only=True)
        self.build=BuildNet()
        self.build.load_state_dict(ck["model"])
        self.build.eval()
        self.scale=4. if ck["loss"]<ck["baseline"] else 1.

    @torch.inference_mode()
    def __call__(self,envs):
        output=super().__call__(envs)
        buckets=[[] for _ in BOSSES]
        for i,e in enumerate(envs):
            if len(e.actions)<=1:
                continue
            s=e.state
            k=boss_id(s)
            if boss(s) and k>=0 and self.weights[k]>0:
                buckets[k].append(i)
            if s["decision"] in ("card_reward","shop"):
                output[i]=resource_scores(s,e.actions,output[i],self.build,self.scale)
        for k,ids in enumerate(buckets):
            if not ids:
                continue
            obs=[observe(envs[i].state,envs[i].actions,True) for i in ids]
            logits=self.experts[k](*collate(obs,"cpu"))[0].numpy()
            w=self.weights[k]
            for j,i in enumerate(ids):
                e=envs[i]
                x=prioritize(e.state,e.actions,logits[j,:len(e.actions)])
                output[i]=(1-w)*output[i]+w*tactical(e.state,e.actions,x)
        return output
