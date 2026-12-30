"""Act-entry, focus-fire and scaling improvements learned with matched rollouts."""
import numpy as np
from .v11_policy import key, incoming, route, Navigator, Planner
from .v12_policy import fight, draft, BOONS, BLOCK, SCALING, VALUES, adjust

EVENTS=dict(BOONS, PAELS_HORN=6,PAELS_BLOOD=5,PAELS_LEGION=6,PAELS_CLAW=4,
        ALCHEMICAL_COFFER=3, GLASS_EYE=-2, MINIATURE_TENT=5,STRIKE_DUMMY=6,
        VENERABLE_TEA_SET=1,INTIMIDATING_HELMET=5,NEOWS_TORMENT=6,
        PHILOSOPHERS_STONE=6,SHURIKEN=10,KUNAI=9,ROYAL_POISON=-6,LARGE_CAPSULE=-4,
        LEAFY_POULTICE=-2,BOOK_OF_FIVE_RINGS=2)
STRONG={"UPPERCUT","BASH","MOLTEN_FIST","SETUP_STRIKE","SHRUG_IT_OFF","FIGHT_ME","POMMEL_STRIKE",
        "ANGER","TEAR_ASUNDER","IMPERVIOUS","BLOOD_WALL","RELAX","BATTLE_TRANCE"}
UP={"ARMAMENTS":20,"DEMON_FORM":16,"HELLRAISER":14,"INFLAME":13,"UPPERCUT":12,
    "DOMINATE":11,"BASH":7,"SETUP_STRIKE":9,"ANGER":8,"FEED":8,"SHRUG_IT_OFF":6,
    "STONE_ARMOR":7,"TEAR_ASUNDER":10,"TORIC_TOUGHNESS":9,"STAMPEDE":10}


def entry(s):
    if s["decision"]=="map_select" and s["context"]["floor"]==0:
        return next((i for i,c in enumerate(s["choices"]) if c["row"]==0 and c["type"]=="Ancient"),None)


def tactics(s,actions,w):
    out=fight(s,actions,w)
    foes=s["enemies"]
    hp=[x["hp"]+x.get("block",0) for x in foes]
    alive=[j for j,x in enumerate(foes) if x["hp"]>0 and x.get("is_targetable",True)]
    danger=max(0,sum(map(incoming,foes))-s["player"]["block"])
    hand=s["hand"]
    free=sum(c["type"]=="Attack" and c.get("can_play") and c["cost"]==0 for c in hand)
    base=sum(c["type"]=="Attack" and c.get("can_play") for c in hand)
    energy=s["energy"]
    focus=min(alive,key=lambda j:hp[j]-(25 if foes[j]["name"]=="Rocket" else 0),default=-1)
    strong=any("UNMOVABLE" in key(c) for c in s.get("player_powers") or [])
    for i,a in enumerate(actions):
        if a["action"]!="play_card": continue
        t=a["args"].get("target_index")
        c=hand[a["args"]["card_index"]]
        n=key(c)
        cost=c.get("cost") or 0
        if t is not None and t!=focus and len(alive)>1:
            out[i]-=w[12]
        if n in ("INFLAME","DOMINATE","ARMAMENTS","RAGE","BRAND","TREMBLE","SETUP_STRIKE"):
            if n=="RAGE" and not danger: continue
            if n=="TREMBLE" and not base: continue
            out[i]+=w[13]*(free+int(energy>cost))
        if n in ("BASH","UPPERCUT","THUNDERCLAP","SQUASH"):
            out[i]+=w[13]*(free+.65*max(0,energy-cost))
        if n=="DEFEND_IRONCLAD" and not danger:
            out[i]=-1
        if n in ("BLOOD_WALL","FLAME_BARRIER","TORIC_TOUGHNESS","SHRUG_IT_OFF","DEFEND_IRONCLAD","IMPERVIOUS"):
            if strong and danger>=8: out[i]+=3
        if n in ("FIEND_FIRE","WHIRLWIND") and free and out[i]<80: out[i]-=9
        if n=="OFFERING" and s["player"]["hp"]<=7: out[i]=-100
        if n in ("STAMPEDE","DEMON_FORM","HELLRAISER","UNMOVABLE","PYRE","INFERNO","CRIMSON_MANTLE"):
            out[i]+=w[14]
        if n=="ANGER" and out[i]<80: out[i]-=4
    return out


def macro(e,r,w):
    s=e.state
    d=s["decision"]
    p=s["player"]
    if d in ("card_reward","shop"):
        out=draft(s,e.actions,r*w[11],w)
        for i,a in enumerate(e.actions):
            if a["action"] not in ("select_card_reward","buy_card"): continue
            n=key(s["cards"][a["args"]["card_index"]])
            if n in STRONG: out[i]+=.85
            if n in ("ANGER","SWORD_BOOMERANG","TWIN_STRIKE","TEAR_ASUNDER","HEMOKINESIS","BLUDGEON","STOMP","PERFECTED_STRIKE","PILLAGE","SPITE","WHIRLWIND"):
                out[i]+=w[15]
            if n in ("CRUELTY","OFFERING","FIEND_FIRE","INFERNO","PRIMAL_FORCE","PYRE","BRAND","EXTERMINATE"):
                out[i]-=.8
            if n in ("RUPTURE","BARRICADE","SPOILS_MAP","CORRUPTION","STOKE","PACTS_END","DARK_EMBRACE"): out[i]-=1.7
        return out
    if d=="event_choice":
        opts={v["index"]:v for v in s["options"]}
        return r*w[11]+np.array([EVENTS.get(key(opts.get(a["args"].get("option_index"),{})),0) for a in e.actions])
    if d=="map_select":
        stone=any(key(c)=="STONE_HUMIDIFIER" for c in p.get("relics",[]))
        local=w.copy()
        if s["context"]["act"]==1:
            local[1]-=w[16]
            local[2]+=w[17]
        return route(e,local,stone)+.04*r
    if d=="card_select" and s["context"].get("room_type") in ("RestSite","Shop"):
        out=r*.1
        for i,a in enumerate(e.actions):
            index=a["args"].get("indices","")
            if not index.isdigit(): continue
            card=s["cards"][int(index)]
            n=key(card)
            if s["context"]["room_type"]=="RestSite":
                out[i]+=UP.get(n,VALUES.get(n,0))
            else:
                out[i]+=20*(card.get("type")=="Curse")+7*(n in ("STRIKE","STRIKE_IRONCLAD"))+3*(n in ("DEFEND","DEFEND_IRONCLAD"))
        return out
    return adjust(e,r,w)


class Strategist(Navigator):
    def __call__(self,envs):
        self.guard()
        w=self.theta
        result=[None]*len(envs)
        ids=[]
        for i,e in enumerate(envs):
            ix=entry(e.state)
            if len(e.actions)<=1:
                result[i]=np.zeros(1)
            elif ix is not None:
                result[i]=np.zeros(len(e.actions))
                result[i][ix]=1000.
            elif e.state["decision"]=="combat_play":
                result[i]=tactics(e.state,e.actions,w)
            else:
                ids.append(i)
        if ids:
            raw=Planner.__call__(self,[envs[i] for i in ids])
            for i,r in zip(ids,raw):
                result[i]=macro(envs[i],r,w)
        return result

