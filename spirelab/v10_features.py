"""V10 build features use visible cards, relics and the current encounter only."""
import numpy as np
from .experience import deck_features

BOSSES=("AEONGLASS_BOSS","QUEEN_BOSS","TEST_SUBJECT_BOSS")


def boss_id(s):
    c=s["context"]
    key=(c.get("boss") or {}).get("id")
    return BOSSES.index(key) if c["act"]==3 and key in BOSSES else -1


def traits(c):
    text=(str(c.get("description") or "")+" "+str(c.get("name") or "")).lower()
    st=c.get("stats") or {}
    return np.asarray([c.get("type")=="Attack",c.get("type")=="Power",
        bool(st.get("block")) or "block" in text, "draw" in text,
        "strength" in text, "vulnerable" in text,"weak" in text,
        c.get("target_type")=="AllEnemies" or "all enemies" in text,
        "exhaust" in text or "Exhaust" in (c.get("keywords") or []),
        "strike" in text, "lose" in text and ("hp" in text or "health" in text),
        "heal" in text or "regen" in text, "energy" in text,
        "times" in text or "twice" in text, "turn" in text, "attack" in text],np.float32)


def build_features(s,card=None,relic=None):
    p=s["player"]
    if relic is not None:
        p=dict(p,relics=[*p.get("relics",[]),relic])
        s=dict(s,player=p)
    if card and "card_cost" in card:
        card=dict(card,cost=card["card_cost"])
    cards=p["deck"]+([card] if card else [])
    a=sum((traits(c) for c in cards),np.zeros(16,np.float32))/5
    b=sum((traits(c) for c in p.get("relics",[])),np.zeros(16,np.float32))/3
    pair=np.array([a[i]*a[j] for i,j in [(0,4),(4,13),(0,5),(2,6),(8,3),(8,1),(10,11),(1,3),
        (1,12),(0,9),(0,7),(3,12),(0,12),(4,7),(4,5),(13,5)]],dtype=np.float32)
    return np.concatenate((deck_features(s,card),a,b,a*b,pair)).clip(-4,4)


def progress(initial,remaining,rounds,victory,hp):
    """Full victory outranks every partial result, even after summons or phase changes."""
    if victory:
        return 5.+min(1.,max(0.,hp/100))
    fraction=max(0.,min(1.,1.-remaining/max(1,initial)))
    return 1.+1.25*fraction+.25*min(1,rounds/18)


def terminal_score(s,seen):
    if not seen:
        if s.get("victory"):
            raise ValueError("Victory without a verified boss battle")
        return .7*min(1.,s["context"]["floor"]/15)
    return progress(*seen,bool(s.get("victory")),s["player"]["hp"])

