"""Map practice with separate Act 2 and Act 3 starting pools."""
import hashlib
import json
import random
from pathlib import Path
from ..env import HostError


def digest(state):
    data = json.dumps(state, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


class Practice:
    def __init__(self, run, seed, saved=None, endgame=False):
        self.endgame = endgame
        self.directory = Path(run)/"maps"
        self.directory.mkdir(exist_ok=True)
        self.seed = seed
        self.items = list(saved or [])
        self.errors = []

    def import_training(self, previous, metadata):
        """Import successful training starts only, never validation games."""
        source = Path(previous)
        with (source/"practice.jsonl").open(encoding="utf-8") as stream:
            passed = {(e["seed"], e["start_floor"]) for e in map(json.loads, stream)
                      if not e["truncated"] and e["act"]==3}
        for item in metadata:
            if ((item["seed"],item["floor"]) not in passed or
                    not item["seed"].startswith("V6T") or item.get("act",2)!=2):
                continue
            path=self.path(item)
            data=(source/"maps"/path.name).read_bytes()
            if hashlib.sha256(data).hexdigest()!=item["key"]:
                data=data.replace(b"\r\r\n", b"\r\n")
            if hashlib.sha256(data).hexdigest()!=item["key"]:
                raise ValueError("Training map mismatch")
            path.write_bytes(data)
            self.items.append(dict(item,act=2))

    def capture(self, env):
        s = env.state
        if s["decision"] != "map_select":
            return
        act = s["context"]["act"]
        start = getattr(env,"start_act",1)
        if (act not in ((2,3) if self.endgame else (2,)) or act<=start
                or (env.start_floor is not None and start==1)
                or not set(range(start,act)) <= env.boss_acts):
            return
        floor = s["context"]["floor"]
        if floor not in (0, 8, 13) or (act,floor) in env.captured:
            return
        env.captured.add((act,floor))
        payload = env.export_map()
        item = dict(seed=env.seed, act=act, floor=floor, state=digest(s),
                    key=hashlib.sha256(payload.encode()).hexdigest())
        if act==3 and any(x["state"]==item["state"] for x in self.items):
            return
        path = self.path(item)
        path.write_bytes(payload.encode("utf8"))
        self.items.append(item)

    def path(self, item):
        key = item["key"]
        if len(key)!=64 or any(x not in "0123456789abcdef" for x in key):
            raise ValueError("Invalid practice reference")
        return self.directory/(key+".json")

    def choose(self, index):
        if len(self.items)<6 or (index%5 in (0,2) if self.endgame else index%2==0):
            return None
        rng = random.Random(self.seed*100000000+index)
        pool=self.items
        if self.endgame:
            wanted = 3 if index%5 in (3,4) else 2
            pool = [x for x in pool if x.get("act",2)==wanted]
            if not pool:
                pool=self.items
        floors = sorted({x["floor"] for x in pool})
        floor = rng.choice(floors)
        group = [x for x in pool if x["floor"]==floor]
        return rng.choice(group)

    def restore(self, env, item):
        data = self.path(item).read_bytes()
        if hashlib.sha256(data).hexdigest()!=item["key"]:
            # Early Windows writers expanded CRLF to CRCRLF. Accept only an exact digest match.
            data = data.replace(b"\r\r\n", b"\r\n")
        if hashlib.sha256(data).hexdigest()!=item["key"]:
            raise ValueError("Changed map payload")
        s = env.reset(item["seed"],data.decode("utf8"))
        if digest(s)!=item["state"]:
            raise ValueError("Restored observation differs")
        if (s["context"]["act"],s["context"]["floor"])!=(item.get("act",2),item["floor"]):
            raise ValueError("Map location differs")
        env.start_act = item.get("act",2)
        env.start_floor = item["floor"]

    def reset(self, env, seed, item):
        env.start_floor = None
        env.start_act = 1
        env.captured = set()
        if item:
            try:
                self.restore(env,item)
                return None
            except (ValueError, OSError, HostError) as ex:
                env.reset(seed)
                return dict(seed=item["seed"],step=0,message="Map rejected: "+str(ex)[:180],key=item["key"])
        env.reset(seed)


def synergy(player):
    """Small bounded potential for complementary deck mechanics."""
    cards = player.get("deck",[])
    ids = [c.get("id","").split(".")[-1] for c in cards]
    block = sum(bool((c.get("stats") or {}).get("block")) for c in cards)
    attacks = sum(c.get("type")=="Attack" and c.get("cost")==0 for c in cards)
    return .045 * (
        ("BODY_SLAM" in ids and block>=6) +
        ("PERFECTED_STRIKE" in ids and sum("STRIKE" in k for k in ids)>=6) +
        ("RAGE" in ids and attacks>=2) +
        ("BARRICADE" in ids and block>=6))


def bonus(s, nxt, won_elite):
    # Reward deck changes once. Identical decks and repeated choice prompts earn zero.
    result = 0.
    a,b = s["player"],nxt["player"]
    if (s["decision"] in ("card_reward","shop","bundle_select","card_select")
            and a.get("deck") and b.get("deck") and a["deck"]!=b["deck"]):
        result = synergy(b)-synergy(a)
    if s["context"]["act"]==2:
        # Penalize net HP lost, with extra sensitivity below 35%. No cross-act heal.
        if nxt["context"]["act"]==2:
            def hp(p):
                return p["hp"] + min(p["hp"], .35*p["max_hp"])
            result += .005*(hp(b)-hp(a))
        if won_elite:
            result += .15
    return result
