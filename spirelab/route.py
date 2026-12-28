"""Cross-act smoke test, using only public observation and a hand-written test policy."""
from .actions import baseline
from .env import Env


def choose(s, actions):
    d = s["decision"]
    if d == "map_select":
        ranks = {"RestSite": 8, "Treasure": 7, "Unknown": 6, "Event": 6, "Shop": 5,
                 "Merchant": 5, "Monster": 3, "Elite": 1}
        return max(range(len(actions)), key=lambda i: ranks.get(s["choices"][i]["type"], 4))
    if d == "card_reward":
        def rank(i):
            c = s["cards"][i]
            return (c.get("rarity")=="Rare", c["type"]=="Attack",
                    (c.get("stats") or {}).get("damage",0)/max(c["cost"],1))
        if s["cards"]:
            return max(range(len(s["cards"])), key=rank)
    if d != "combat_play":
        return baseline(s, actions)
    threat = sum((a.get("damage") or 0)*(a.get("repeat") or 1)
                 for e in s["enemies"] for a in e.get("intents") or [])
    need = max(0, threat - s["player"]["block"])
    def score(a):
        args = a["args"]
        if a["action"]=="use_potion":
            return 16 if s["context"]["room_type"] in ("Boss", "Elite") else -5
        if a["action"]!="play_card":
            return 0
        c = s["hand"][args["card_index"]]
        stats = c.get("stats") or {}
        t = args.get("target_index", 0)
        damage = stats.get("damage",0)
        for row in c.get("damage_by_target") or []:
            if row["target_index"] == t:
                damage = row.get("total_damage") or row.get("damage") or damage
        block = stats.get("block",0)
        enemy = s["enemies"][t] if s["enemies"] else {}
        hp = enemy.get("hp",999)+enemy.get("block",0)
        if damage>=hp:
            return 100 + 1/max(hp,1)
        if block and need:
            return 9 + min(block,need)*0.6
        if c["type"]=="Attack":
            return 5 + damage/max(1,c["cost"]) + 1/max(hp,1)
        return 2 if c["type"]=="Power" or not block else .1
    return max(range(len(actions)),key=lambda i:score(actions[i]))


def route(seed):
    with Env() as e:
        s = e.reset(seed)
        rooms = []
        while True:
            ctx=s["context"]
            room=(ctx["act"],ctx["floor"],ctx["room_type"])
            if not rooms or rooms[-1]!=room:
                rooms.append(room)
            s, _, end, limit, _ = e.step(choose(s, e.actions))
            if limit:
                raise RuntimeError("Step limit reached")
            if end:
                return dict(seed=seed, steps=e.steps, act=s["act"], floor=s["floor"],
                            victory=s["victory"], rooms=rooms)


if __name__=="__main__":
    import json, sys
    print(json.dumps(route(sys.argv[1] if len(sys.argv)>1 else "route1")))
