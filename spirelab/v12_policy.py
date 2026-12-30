"""Visible-hand tactical policy with trainable resource tradeoffs."""
from collections import Counter
import numpy as np
from .v11_policy import Navigator, Planner, adjust, key, incoming, RELICS

# Relative utility of an energy's worth of plays. Zero-cost plays receive a bonus.
VALUES={}
for level,names in enumerate((
    "BLOODLETTING BARRICADE CLASH DARK_EMBRACE PACTS_END SECOND_WIND NORMALITY CLOTHESLINE CORRUPTION SPOILS_MAP IMPATIENCE TRUE_GRIT",
    "PERFECTED_STRIKE IRON_WAVE BATTLE_TRANCE TREMBLE RAMPAGE STOMP HAVOC TWIN_STRIKE FEEL_NO_PAIN BLOOD_WALL BULLY BODY_SLAM FLAME_BARRIER",
    "ANGER TAUNT POMMEL_STRIKE RAGE PRIMAL_FORCE SQUASH PILLAGE UPPERCUT THUNDERCLAP OFFERING BREAKTHROUGH SETUP_STRIKE INFERNO MANGLE UNRELENTING BLOOD_FOR_BLOOD SWORD_BOOMERANG AGGRESSION MOLTEN_FIST SHRUG_IT_OFF",
    "SPITE WHIRLWIND STONE_ARMOR TEAR_ASUNDER STAMPEDE RELAX BRAND FIEND_FIRE IMPERVIOUS PYRE EXTERMINATE NEOWS_FURY THRASH CONFLAGRATION CRUELTY CRIMSON_MANTLE",
    "FIGHT_ME INFLAME ARMAMENTS UNMOVABLE FEED HELLRAISER TORIC_TOUGHNESS",
    "DEMON_FORM DOMINATE NOT_YET"),0):
    VALUES.update(dict.fromkeys(names.split(),level))
BOONS=dict(STONE_HUMIDIFIER=20,NUTRITIOUS_OYSTER=5,NEOWS_TORMENT=4,SILVER_CRUCIBLE=5,
           NEOWS_TALISMAN=3,SWORD_OF_STONE=3,TOUCH_OF_OROBAS=5,PAELS_FLESH=7,
           DAUGHTER_OF_THE_WIND=18,BEATING_REMNANT=15,RAZOR_TOOTH=15,
           PHILOSOPHERS_STONE=4,SOZU=4,NEOWS_SACRIFICE=-4,BING_BONG=-5)
SCALING={"DEMON_FORM","DOMINATE","BRAND","FIGHT_ME","RUPTURE","INFLAME"}
BLOCK={"UNMOVABLE","STONE_ARMOR","TORIC_TOUGHNESS","CRIMSON_MANTLE","RAGE","FLAME_BARRIER",
       "IMPERVIOUS","RELAX","ARMAMENTS","SHRUG_IT_OFF","MANGLE","BLOOD_WALL","IRON_WAVE","TAUNT"}
WIDE={"STOMP","BREAKTHROUGH","WHIRLWIND","THUNDERCLAP","EXTERMINATE","CONFLAGRATION","INFERNO"}


def draft(s,actions,out,w):
    p=s["player"]
    cards=Counter(key(c) for c in p["deck"])
    size=len(p["deck"])
    act=s["context"]["act"]
    defense=sum(cards[n] for n in BLOCK)
    scales=sum(cards[n] for n in SCALING)
    aoe=sum(cards[n] for n in WIDE)
    for i,a in enumerate(actions):
        op=a["action"]
        if op in ("select_card_reward","buy_card"):
            c=s["cards"][a["args"]["card_index"]]
            n=key(c)
            v=VALUES.get(n,1.3)+.75*bool(c.get("upgraded"))
            if n in SCALING and scales<2: v+=1.3
            if n in WIDE and not aoe: v+=1.6
            if n in BLOCK and defense<size*.19: v+=.85
            if n in ("DEMON_FORM","HELLRAISER","UNMOVABLE","PYRE","INFERNO","BARRICADE","ARMAMENTS") and cards[n]: v-=3
            if n=="RUPTURE": v+=3*bool(cards["CRIMSON_MANTLE"]+cards["INFERNO"])
            if n in ("TWIN_STRIKE","SWORD_BOOMERANG","CONFLAGRATION","SPITE","WHIRLWIND"): v+=min(2,scales*.7)
            if "STRIKE" in n and cards["HELLRAISER"]: v+=2
            if n=="FEED": v-=act-1
            if n=="ARMAMENTS" and cards[n]: v-=1
            if n=="ANGER" and not cards[n] and act==1: v+=1
            if n=="NOT_YET": v+=1.5
            v-=.5*cards[n]
            out[i]+=v*(.7+.24*w[6])
            if op=="buy_card": out[i]-=2.2+c["cost"]/100
        elif op=="skip_card_reward":
            out[i]+=w[5]+min(2.,.22*(size-12))+.35*act
        elif op=="buy_relic":
            relic=s["relics"][a["args"]["relic_index"]]
            n=key(relic)
            out[i]+=1.5+3.5*(n in RELICS)+2*(n in ("STRIKE_DUMMY","TUNGSTEN_ROD","RED_SKULL","PANTOGRAPH","GORGET","BAG_OF_MARBLES"))
        elif op=="remove_card":
            out[i]+=.65+3*any(c.get("type")=="Curse" for c in p["deck"])
        elif op=="buy_potion":
            out[i]+=.8 if act==3 else -.3
    return out


def fight(s,actions,w):
    p=s["player"]
    enemies=s["enemies"]
    incoming_hp=[incoming(x) for x in enemies]
    danger=max(0,sum(incoming_hp)-p.get("block",0))
    hp=[x["hp"]+x.get("block",0) for x in enemies]
    room=s["context"].get("room_type")
    boss=room=="Boss"
    last=boss and s["context"]["act"]==3
    long=boss or room=="Elite" or sum(hp)>95
    energy=s["energy"]
    alive=sum(v>0 for v in hp)
    hand=s["hand"]
    attack=any(c.get("can_play") and c.get("type")=="Attack" for c in hand)
    scores=[]
    for a in actions:
        op=a["action"]
        if op=="end_turn":
            scores.append(-.1)
            continue
        args=a["args"]
        t=args.get("target_index")
        if op=="use_potion":
            item=next((v for v in p["potions"] if v["index"]==args["potion_index"]),{})
            n=key(item)
            urgent=danger>=p["hp"] or p["hp"]<.24*p["max_hp"]
            go=boss or urgent or room=="Elite" or len(p.get("potions",[]))>=p.get("max_potions",3)
            value=(18 if last or urgent else 9 if go else -3)+3*w[9]
            if "BLOCK" in n or "WEAK" in n: value=30 if danger>=9 and go else -3
            if "ENERGY" in n or "DRAW" in n or "SWIFT" in n: value=18 if go and (energy==0 if "ENERGY" in n else energy>0) else -1
            if "STRENGTH" in n or "DEXTERITY" in n or "POWER" in n: value=25 if long else -3
            if "FIRE" in n and t is not None: value=25 if 11<=hp[t]<=20 or last or urgent else -2
            if "HEAL" in n or "BLOOD" in n: value=30 if p["hp"]<.70*p["max_hp"] else -2
            scores.append(value)
            continue
        c=hand[args["card_index"]]
        n=key(c)
        st=c.get("stats") or {}
        cost=c.get("cost") or 0
        block=st.get("block") or 0
        value=0.
        damage=0
        kills=0
        priority=0
        if n=="WHIRLWIND": cost=energy
        if c.get("type")=="Attack":
            wide=c.get("target_type")=="AllEnemies"
            preview={h["target_index"]:h.get("total_damage") or h.get("damage") or 0 for h in c.get("damage_by_target") or []}
            for j,h in enumerate(hp):
                if h<=0 or (j!=t and not wide): continue
                power=preview.get(j) or st.get("calculateddamage") or st.get("damage") or 0
                if n=="WHIRLWIND" and power<15: power*=max(1,energy)
                if n=="FIEND_FIRE": power=(st.get("damage") or 7)*(len(hand)-1)
                damage+=min(power,h)
                if power>=h:
                    kills+=1
                    priority+=14+min(danger,incoming_hp[j])*1.3+40*(n=="FEED")
                elif not wide and alive>1:
                    priority+=2.5*(1-h/max(1,enemies[j].get("max_hp",h)))+15/max(6,h)+.05*incoming_hp[j]
            value+=max(3,damage)*(.75+.45*w[10])
            if n in ("BASH","UPPERCUT","THUNDERCLAP","TAUNT","SQUASH","MOLTEN_FIST"):
                value+=4+1.5*max(0,energy-cost)
            if n=="UPPERCUT": value+=min(danger*.25,5)
            if n=="MANGLE": value+=min(danger,10)
            if n=="SETUP_STRIKE": value+=max(0,energy-cost)*3
            if n=="UNRELENTING" and sum(x.get("type")=="Attack" for x in hand)>1: value+=10
            if n=="POMMEL_STRIKE" or n=="PILLAGE": value+=3 if energy>cost else .5
            if n=="FIGHT_ME": value+=7 if long else 4
            if n in ("HEMOKINESIS","BREAKTHROUGH"): value-=3
        if n=="FLAME_BARRIER" and danger: value+=5*sum(v>0 for v in incoming_hp)
        if n=="TAUNT": value+=4
        if n=="RAGE": value+=7*(attack and danger>0)
        if n=="ARMAMENTS": value+=10 if len(hand)>=4 else 3
        if n=="STONE_ARMOR": value+=12
        if n=="TORIC_TOUGHNESS": value+=14
        if n=="RELAX": value+=9
        if n=="SHRUG_IT_OFF" and energy>cost: value+=3
        if n=="BLOOD_WALL": value-=5
        if n=="TREMBLE": value+=9*attack
        if n=="DOMINATE": value+=18
        if n=="BRAND": value+=12
        if n=="BATTLE_TRANCE": value+=8
        if n=="OFFERING": value+=10 if p["hp"]>10 and long else -2
        if n=="NOT_YET": value+=20 if p["hp"]<p["max_hp"] else 0
        if n=="HAVOC": value+=7
        if n=="PRIMAL_FORCE": value+=9*attack
        if c.get("type")=="Power":
            base=20 if n in ("INFLAME","HELLRAISER","STAMPEDE","DEMON_FORM","UNMOVABLE","CRIMSON_MANTLE","PYRE","INFERNO") else 9
            value+=base*max(1,cost)*(.75+.35*w[8])*(1 if long else .65)
        if block:
            value+=min(danger,block)*(.85+.95*w[7])*(2 if danger>=p["hp"] else 1)
        if value<=0 and c.get("type")=="Skill" and not block and n not in ("NOT_YET","RAGE","OFFERING","TREMBLE","BLOODLETTING"):
            value=1.
        z=value/max(1,cost)+priority
        if cost==0 and value>0: z+=10
        if kills>=alive: z+=100
        scores.append(z)
    return np.array(scores)


class Tactician(Navigator):
    def __call__(self,envs):
        self.guard()
        w=self.theta
        result=[None]*len(envs)
        ids=[]
        for i,e in enumerate(envs):
            if len(e.actions)<=1:
                result[i]=np.zeros(1)
            elif e.state["decision"]=="combat_play":
                result[i]=fight(e.state,e.actions,w)
            else:
                ids.append(i)
        if ids:
            raw=Planner.__call__(self,[envs[i] for i in ids])
            for i,r in zip(ids,raw):
                e=envs[i]
                d=e.state["decision"]
                if d in ("card_reward","shop"):
                    result[i]=draft(e.state,e.actions,r*w[11],w)
                elif d=="event_choice":
                    opts={v["index"]:v for v in e.state["options"]}
                    result[i]=r*w[11]+np.array([BOONS.get(key(opts.get(a["args"].get("option_index"),{})),0) for a in e.actions])
                else:
                    result[i]=adjust(e,r,w)
        return result

