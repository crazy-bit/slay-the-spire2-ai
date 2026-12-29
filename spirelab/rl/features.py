"""Public-only tokenization. Slots 1..A are exactly Env.actions in the supplied order."""
from collections import Counter
from functools import lru_cache
from zlib import crc32

import numpy as np

SCHEMA = 1
BUCKETS = 8192
NUM = 24
WIDTH = 3 + NUM


@lru_cache(maxsize=32768)
def bucket(text):
    return 1 + crc32(text.encode("utf-8")) % (BUCKETS - 1) if text else 0


def token(kind, key="", ref="", values=()):
    return (bucket(kind), bucket(str(key or "")), bucket(str(ref or "")), *values,
            *([0.] * (NUM - len(values))))


def incoming(enemy):
    return sum(a.get("total_damage") or (a.get("damage") or 0)*(a.get("hits") or 1)
               for a in enemy.get("intents") or [])


def name(item):
    return (item.get("id") or item.get("option_id") or item.get("text_key")
            or item.get("name") or item.get("title") or item.get("type") or "")


def item_values(c):
    st = c.get("stats") or c.get("vars") or {}
    return [(c.get("card_cost", c.get("cost")) or 0)/4, (st.get("damage") or 0)/15,
            (st.get("block") or 0)/12, (st.get("cards") or 0)/4, bool(c.get("upgraded")),
            bool(c.get("can_play")), c.get("type")=="Attack", c.get("type")=="Skill",
            c.get("type")=="Power", c.get("target_type")=="AllEnemies"]


def action_token(s, a):
    op, args = a["action"], a["args"]
    c, ref, target = {}, "", []
    extra = [0.]*6
    if op == "play_card":
        c = s["hand"][args["card_index"]]
    elif op == "select_map_node":
        c = next(x for x in s["choices"] if x["col"]==args["col"] and x["row"]==args["row"])
        extra[:2] = [c["col"]/7, c["row"]/17]
    elif op == "choose_option":
        c = next(x for x in s["options"] if x["index"] == args["option_index"])
        extra[0] = args["option_index"]/5
    elif op == "select_card_reward":
        c = s["cards"][args["card_index"]]
    elif op == "select_cards" or op == "select_bundle":
        if op == "select_cards":
            group = [s["cards"][int(i)] for i in args["indices"].split(",")]
        else:
            group = s["bundles"][args["bundle_index"]]["cards"]
        if group:
            c = group[0]
            ref = "|".join(name(x) for x in group[1:])
        extra[0] = len(group)/5
    elif op.startswith("buy_"):
        item = op[4:]
        c = s[item+"s"][args[item+"_index"]]
        extra[:2] = [c["cost"]/200, bool(c.get("on_sale"))]
    elif op == "remove_card":
        extra[0] = s["card_removal_cost"]/200
    elif op == "use_potion":
        c = next(p for p in s["player"]["potions"] if p["index"] == args["potion_index"])
    if "target_index" in args:
        t = args["target_index"]
        e = s["enemies"][t]
        ref = name(e)
        dmg = next((v.get("total_damage") or v.get("damage") or 0
                    for v in c.get("damage_by_target") or [] if v["target_index"]==t), 0)
        target = [t/5, e["hp"]/80, e["block"]/30, incoming(e)/30, dmg/20,
                  dmg >= e["hp"]+e["block"], e["hp"]/max(1,e["max_hp"]), 1.]
    return token("action/"+op, name(c), ref, item_values(c)+extra+target)


def encode(s, actions):
    p, ctx = s["player"], s["context"]
    enemies = s.get("enemies") or []
    hp, maximum = p["hp"], p["max_hp"]
    damage = sum(map(incoming,enemies))
    values = [hp/100, maximum/100, hp/max(maximum,1), p.get("block",0)/30,
              p["gold"]/300, p["deck_size"]/30, ctx["act"]/3, ctx["floor"]/17,
              s.get("energy",0)/4, s.get("max_energy",0)/4, s.get("round",0)/10,
              len(s.get("hand",[]))/10, len(enemies)/5, damage/30,
              max(damage-p.get("block",0),0)/30, len(p.get("relics",[]))/15,
              len(p.get("potions",[]))/4, len(s.get("draw_pile",[]))/30,
              len(s.get("discard_pile",[]))/30, s.get("stars",0)/10,
              len(actions)/20, (s.get("min_select") or 0)/5, (s.get("max_select") or 0)/5,
              int(bool(s.get("can_skip")))]
    rows = [token("state/"+s["decision"], ctx.get("room_type"),
                  s.get("event_name") or (ctx.get("boss") or {}).get("id"), values)]
    rows.extend(action_token(s,a) for a in actions)
    for k in ("hand", "cards"):
        for i,c in enumerate(s.get(k) or []):
            rows.append(token(k,name(c),c.get("type"),item_values(c)+[i/10]))
    for i,e in enumerate(enemies):
        intent = ",".join(x["type"] for x in e.get("intents") or [])
        rows.append(token("enemy",name(e),intent,
                          [e["hp"]/80,e["max_hp"]/80,e["block"]/30,incoming(e)/30,i/5]))
        for x in e.get("powers") or []:
            rows.append(token("enemy_power",name(x),name(e),[(x.get("amount") or 0)/10,i/5]))
    for k,group in [("power",s.get("player_powers")),("relic",p.get("relics")),
                    ("potion",p.get("potions")),("orb",s.get("orbs"))]:
        for x in group or []:
            rows.append(token(k,name(x),x.get("type"),[(x.get("amount") or 0)/10]))
    deck = Counter(name(c)+("+" if c.get("upgraded") else "") for c in p.get("deck",[]))
    piles = [Counter(s.get(k,[])) for k in ("draw_pile","discard_pile","exhaust_pile")]
    for key in sorted(set(deck).union(*piles)):
        rows.append(token("deck",key,values=[deck[key]/5]+[x[key]/5 for x in piles]))
    arr = np.asarray(rows,dtype=np.float32)
    np.clip(arr[:,3:], -5, 5, out=arr[:,3:])
    return arr, len(actions)
