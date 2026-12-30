"""Act-specific build economics, potion reserves, and scalable damage."""
from collections import Counter
import numpy as np
from .v13_policy import tactics as old_tactics, macro as old_macro
from .v11_policy import key, incoming
from .v12_policy import BLOCK, WIDE, SCALING
from .v13_train import INITIAL, SIGMA, MIN, MAX

# Extend the V13 search space with synergy, reserve, efficiency and boon scores.
BASE=np.r_[INITIAL,[1.25,1.,.9,1.1,1.,1.25,.8,1.]]
DEV=np.r_[SIGMA*.64,[.9,.7,.65,.95,.7,.8,.6,.85]]
LO=np.r_[MIN,[-.3,0.,-.4,-.5,0.,-.5,-.2,-.5]]
HI=np.r_[MAX,[3.,2.5,2.4,3.,3.,3.,2.4,3.]]
MULTI=set("SWORD_BOOMERANG WHIRLWIND SPITE TWIN_STRIKE TEAR_ASUNDER THRASH CONFLAGRATION ANGER".split())
BOOST=set("DEMON_FORM HELLRAISER DOMINATE INFLAME FIGHT_ME STAMPEDE".split())
DEFENSE=set("TORIC_TOUGHNESS STONE_ARMOR SHRUG_IT_OFF ARMAMENTS TAUNT FLAME_BARRIER UNMOVABLE IMPERVIOUS CRIMSON_MANTLE".split())
BEST=set("DIAMOND_DIADEM MUSIC_BOX DELICATE_FROND SEAL_OF_GOLD NUTRITIOUS_SOUP PAELS_FLESH STRIKE_DUMMY DAUGHTER_OF_THE_WIND KUNAI SHURIKEN PANTOGRAPH ICE_CREAM BURNING_STICKS RUINED_HELMET".split())
BOON=dict(DIAMOND_DIADEM=7,DELICATE_FROND=5,MUSIC_BOX=5,SEAL_OF_GOLD=4,
    NUTRITIOUS_SOUP=5,YUMMY_COOKIE=3,PAELS_FLESH=3,TOY_BOX=3,PAELS_LEGION=2,
    FIDDLE=3,CLAWS=1,MEAT_CLEAVER=-3,DISTINGUISHED_CAPE=-4,
    GOLDEN_COMPASS=-2,BLACK_STAR=-2,FISHING_ROD=3,SILVER_CRUCIBLE=3)


def macro(e,r,w):
    s=e.state
    out=old_macro(e,r,w)
    d=s["decision"]
    if len(w)==18 or d not in ("event_choice","shop","card_reward"):return out
    p=s["player"]
    deck=Counter(key(c) for c in p["deck"])
    relics={key(c) for c in p.get("relics",[])}
    opts={o["index"]:o for o in s.get("options") or []}
    strength=sum(deck[n] for n in SCALING)+len(relics&{"VAJRA","SHURIKEN","RED_SKULL"})
    act=s["context"]["act"]
    for i,a in enumerate(e.actions):
        op=a["action"]
        args=a["args"]
        if op=="choose_option":
            name=key(opts.get(args.get("option_index"),{}))
            out[i]+=w[25]*BOON.get(name,0)
        elif op in ("select_card_reward","buy_card"):
            c=s["cards"][args["card_index"]]
            n=key(c)
            if n in BOOST and not deck[n]:
                out[i]+=w[18]*(1.4 if not strength else .7)
            if n in MULTI and strength:out[i]+=w[18]*.65
            if n in DEFENSE:out[i]+=w[20]*(1.15 if sum(deck[t] for t in DEFENSE)<3 else .35)
            if n in ("ANGER","POMMEL_STRIKE","SETUP_STRIKE","BATTLE_TRANCE","OFFERING","PILLAGE"):
                out[i]+=w[21]*(1.1 if deck[n]==0 else .3)
            if n in ("UNRELENTING","INFERNAL_BLADE","RAGE","UPPERCUT","TAUNT","EXTERMINATE","BREAKTHROUGH","STOMP"):
                out[i]+=w[24]
            if n in ("DEMON_FORM","PYRE","HELLRAISER","BARRICADE","CRUELTY","UNMOVABLE","INFERNO") and deck[n]:
                out[i]-=3
            if n in ("WHIRLWIND","CONFLAGRATION","EXTERMINATE") and not any(deck[k] for k in WIDE):
                out[i]+=w[24]
            if n in ("BLOOD_WALL","HEMOKINESIS","BREAKTHROUGH") and not deck["RUPTURE"]:
                out[i]-=.6*w[20]
            if op=="buy_card" and n in BOOST|DEFENSE:out[i]+=.55*w[18]
        elif op=="buy_relic":
            n=key(s["relics"][args["relic_index"]])
            if n in BEST:out[i]+=2.2*w[25]
        elif op=="buy_potion":
            n=key(s["potions"][args["potion_index"]])
            if act==3:
                out[i]+=w[19]*(1.8 if any(x in n for x in ("POWER","STRENGTH","DEXTERITY","ENERGY","DUPLICATION")) else .45)
        elif op=="skip_card_reward":
            out[i]+=w[23]*min(1.8,max(0.,(len(p["deck"])-17)/6))
    return out


def tactics(s,actions,w):
    out=old_tactics(s,actions,w)
    if len(w)==18:return out
    p=s["player"]
    c=s["context"]
    boss=c.get("room_type")=="Boss"
    risk=max(0,sum(incoming(v) for v in s["enemies"])-p["block"])
    energy=s["energy"]
    for i,a in enumerate(actions):
        args=a["args"]
        if a["action"]=="use_potion" and not boss and risk<p["hp"]*.55:
            if c["act"]>=2 and p["hp"]>.38*p["max_hp"] and not any(key(x)=="DELICATE_FROND" for x in p.get("relics",[])):
                out[i]-=w[19]*(24 if c["act"]==3 else 10)
        if a["action"]!="play_card":continue
        item=s["hand"][args["card_index"]]
        n=key(item)
        cost=item.get("cost") or 0
        if n in BOOST and boss:out[i]+=w[18]*4
        if n in ("ARMAMENTS","OFFERING","BATTLE_TRANCE","PILLAGE","POMMEL_STRIKE","SHRUG_IT_OFF") and energy>cost:
            out[i]+=w[21]*2.5
        if n in ("UPPERCUT","TAUNT","BASH","THUNDERCLAP","DOMINATE") and energy>cost:
            out[i]+=w[24]*2.
        if n in ("TORIC_TOUGHNESS","FLAME_BARRIER","STONE_ARMOR","IMPERVIOUS"):
            if risk>7:out[i]+=w[20]*3
        block=(item.get("stats") or {}).get("block") or 0
        if risk>=p["hp"] and block:out[i]+=w[22]*min(16,block)
        if n=="DEFEND_IRONCLAD" and risk>0:out[i]+=(w[22]-1.)*3
        if n=="NOT_YET" and p["hp"]<p["max_hp"]-5:out[i]+=20
    return out

