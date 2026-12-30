"""Policy search over visible route, draft, camp and combat preferences."""
import json
import os
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from .v10_agent import Planner
from .rl.features import incoming

# Rest, events, elites, shops, heal threshold, skip, card quality, block,
# power, potions, attacks, previous logits.
INIT = np.array([2., 1., -2., 1., .81, 1.2, 1.25, .65, 1., .8, .55, .32])
STD = np.array([1., .85, 1.4, 1., .14, 1., .6, .5, .8, .9, .45, .15])
LOW = np.array([0., -1., -5., -1., .32, -2., 0., -.4, -.3, -.8, -.2, .06])
HIGH = np.array([5., 4., 2., 4., 1., 5., 3., 2.5, 4., 4., 2., .95])


def check(path):
    try:
        info=json.loads(path.read_text(encoding="utf8"))
        age=time.time()-info["time"]
        left=float(info["remaining"])
        if -5<=age<=150 and 0<=left<=100:
            return "stop" if left<50 else "run"
    except (ValueError, KeyError, OSError, TypeError):
        pass
    return "wait"


class Guard:
    def __init__(self):
        self.path=Path(os.environ["SPIRELAB_ALLOWANCE"])
        self.next=0

    def __call__(self,force=False):
        if not force and time.monotonic()<self.next:
            return
        while True:
            result=check(self.path)
            if result=="stop" or self.path.with_name("STOP").exists():
                raise SystemExit("Paused at quota or local stop. Restart to resume.")
            if result=="run":
                self.next=time.monotonic()+1
                return
            time.sleep(2)


def key(c):
    return str(c.get("id") or c.get("text_key") or c.get("name") or "").split(".")[-1].upper().replace(" ","_").rstrip("+")


def route(e,w,stone):
    s=e.state
    p=s["player"]
    act=s["context"]["act"]
    if getattr(e,"_graph_act",None)!=(e.seed,act):
        e._graph={(v["col"],v["row"]):v for row in e.map()["rows"] for v in row}
        e._graph_act=(e.seed,act)
    hp=p["hp"]/p["max_hp"]
    @lru_cache(None)
    def path(x,y,bought):
        v=e._graph.get((x,y))
        if not v:
            return 0
        typ=v["type"]
        score={"RestSite":w[0]+2*stone+2*(1-hp),"Unknown":w[1],
               "Elite":w[2]-2*(1-hp)-.4*(act-1),
               "Shop":w[3]+min(2,(p["gold"]-130)/80) if not bought else -.6}.get(typ,0)
        return score+.87*max((path(c["col"],c["row"],bought or typ=="Shop")
                                for c in v.get("children") or []),default=0.)
    return np.array([path(c["col"],c["row"],False) for c in s["choices"]])


TIERS={}
for rank,names in enumerate((
        "ANGER IRON_WAVE POMMEL_STRIKE TRUE_GRIT CLEAVE HEADBUTT UPPERCUT SWORD_BOOMERANG COMBUST FLAME_BARRIER BATTLE_TRANCE",
        "SETUP_STRIKE WHIRLWIND TEAR_ASUNDER SPITE SHRUG_IT_OFF OFFERING STAMPEDE PRIMAL_FORCE DISARM IMPERVIOUS CORRUPTION FEEL_NO_PAIN BARRICADE",
        "ARMAMENTS INFLAME DEMON_FORM FEED REAPER IMPATIENCE"),1):
    TIERS.update(dict.fromkeys(names.split(),rank))
RELICS=set("DAUGHTER_OF_THE_WIND SHURIKEN BEATING_REMNANT RAZOR_TOOTH BRONZE_SCALES LIZARD_TAIL KUNAI ORICHALCUM TORII VAJRA ANCHOR MEAT_ON_THE_BONE".split())


def combat(s,actions,out,w):
    foes=s["enemies"]
    p=s["player"]
    danger=max(0,sum(map(incoming,foes))-p["block"])
    boss=s["context"].get("room_type")=="Boss"
    for i,a in enumerate(actions):
        op=a["action"]
        if op=="use_potion":
            out[i]+=w[9]*(2 if boss or danger>=p["hp"] else .55)
        if op!="play_card":
            continue
        c=s["hand"][a["args"]["card_index"]]
        name=key(c)
        stats=c.get("stats") or {}
        block=stats.get("block") or 0
        cost=max(1,c.get("cost") or 0)
        if block:
            out[i]+=w[7]*min(block,danger)/5/cost
            if not danger and c.get("rarity")=="Basic":
                out[i]-=2
        if c.get("type")=="Power":
            out[i]+=w[8]*(1.6 if boss else 1)
        if name in ("ARMAMENTS","INFLAME","OFFERING","BATTLE_TRANCE"):
            out[i]+=.6*w[8]
        if c.get("type")!="Attack":
            continue
        target=a["args"].get("target_index")
        dmg=0
        for hit in c.get("damage_by_target") or []:
            j=hit["target_index"]
            if target!=j and c.get("target_type")!="AllEnemies":
                continue
            h=foes[j]["hp"]+foes[j].get("block",0)
            power=hit.get("total_damage") or hit.get("damage") or 0
            if power>=h and h>0:
                out[i]+=1.6+.1*incoming(foes[j])+5*(name=="FEED")
            dmg+=min(h,power)
        out[i]+=w[10]*(min(30,dmg)/9/cost+.25*bool(stats.get("vulnerablepower")))


def adjust(e,raw,w):
    s=e.state
    d=s["decision"]
    p=s["player"]
    out=raw*w[11]
    if d=="combat_play":
        combat(s,e.actions,out,w)
        return out
    stone=any(key(c)=="STONE_HUMIDIFIER" for c in p.get("relics",[]))
    if d=="map_select":
        return route(e,w,stone)+raw*.05
    if d in ("rest_site","event_choice"):
        for i,a in enumerate(e.actions):
            opt=next((o for o in s["options"] if o["index"]==a["args"].get("option_index")),{})
            if d=="rest_site" and opt.get("option_id")=="HEAL":
                out[i]=100 if stone or p["hp"]<w[4]*p["max_hp"] else -100
            if d=="event_choice":
                out[i]+={"STONE_HUMIDIFIER":30,"NUTRITIOUS_OYSTER":6,"HEFTY_TABLET":-2}.get(key(opt),0)
        return out
    if d not in ("card_reward","shop"):
        return raw
    deck=p["deck"]
    size=len(deck)
    for i,a in enumerate(e.actions):
        op=a["action"]
        if op in ("select_card_reward","buy_card"):
            c=s["cards"][a["args"]["card_index"]]
            name=key(c)
            bonus=TIERS.get(name,0)+.45*bool(c.get("upgraded"))
            if name in ("DEMON_FORM","CORRUPTION","BARRICADE","ARMAMENTS") and any(key(k)==name for k in deck):
                bonus-=2.
            out[i]+=w[6]*bonus
            if op=="buy_card":
                out[i]-=2+c["cost"]*.006
        elif op=="skip_card_reward":
            out[i]+=w[5]+min(2.,.13*(size-16))
        elif op=="buy_relic":
            relic=s["relics"][a["args"]["relic_index"]]
            out[i]+=1.2+3*(key(relic) in RELICS)
        elif op=="remove_card":
            out[i]+=.5
        elif op=="buy_potion":
            out[i]+=.7*(s["context"]["act"]==3)
    return out


class Navigator(Planner):
    def __init__(self,root,guard):
        super().__init__(*(root/f"iron-a0-v{i}" for i in (8,9,10)))
        self.guard=guard
        self.theta=INIT

    @torch.inference_mode()
    def __call__(self,envs):
        self.guard()
        scores=super().__call__(envs)
        if self.theta is None:
            return scores
        return [adjust(e,r,self.theta) if len(r)>1 else r for e,r in zip(envs,scores)]

