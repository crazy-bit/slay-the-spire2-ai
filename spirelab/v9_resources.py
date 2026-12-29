"""Small, bounded priors from visible information. Never add or remove legal commands."""
from .rl.features import incoming


def card_bonus(card,deck):
    stats=card.get("stats") or {}
    cost=max(0,card.get("card_cost",card.get("cost")) or 0)
    powers=sum(c.get("type")=="Power" for c in deck)
    aoe=sum(c.get("target_type")=="AllEnemies" for c in deck)
    defense=sum(bool((c.get("stats") or {}).get("block")) for c in deck)
    copies=sum(c.get("name")==card.get("name") for c in deck)
    value=.25*bool(card.get("upgraded"))+.23*(card.get("rarity")=="Rare")
    value+=.35*min(2,stats.get("cards") or 0)
    value+=.45*(card.get("target_type")=="AllEnemies" and aoe<2)
    value+=.42*(card.get("type")=="Power" and powers<2)
    value+=.4*(bool(stats.get("block")) and defense*4<len(deck))
    value+=.42*bool(stats.get("strengthpower"))
    value-=.20*max(0,cost-1)+.25*max(0,copies-1)+.045*max(0,len(deck)-16)
    return min(.95,max(-.85,value))


def prioritize(s,actions,scores):
    p=s["player"]
    d=s["decision"]
    if d not in ("card_reward","shop","combat_play"):
        return scores
    out=scores.copy()
    room=s["context"].get("room_type")
    last=room=="Boss" and s["context"]["act"]==3
    for i,a in enumerate(actions):
        op=a["action"]
        args=a["args"]
        if op in ("select_card_reward","buy_card"):
            card=s["cards"][args["card_index"]]
            out[i]+=card_bonus(card,p["deck"])-(.002*card["cost"] if op=="buy_card" else 0)
        elif op=="buy_relic":
            item=s["relics"][args["relic_index"]]
            out[i]+=1.15-.65*item["cost"]/max(1,p["gold"])+.15*(len(p.get("relics",[]))<5)
        elif op=="buy_potion":
            item=s["potions"][args["potion_index"]]
            out[i]+=.45*(not p.get("potions"))+.38*(p["hp"]<.55*p["max_hp"])-item["cost"]/220
        elif op=="use_potion":
            risk=sum(map(incoming,s["enemies"]))-p.get("block",0)
            full=len(p.get("potions",[]))>=p.get("max_potions",3)
            out[i]+=1.6 if last else (1.25 if risk>=p["hp"] else
                (.65 if room in ("Elite","Boss") else (.15 if full else -.32)))
    return out
