"""V9 actor with a specialist and optional separate rules-process planner."""
import numpy as np
import torch
from .experience import policy,deck_features
from .distill import DeckValue
from .rl.ppo import observe,collate
from .rl.features import incoming
from .branches import Search
from .v9_resources import prioritize
from .v9_boss import boss
from .train import load


class DeepSearch(Search):
    @staticmethod
    def low(s):
        act=s["context"]["act"]
        p=s["player"]
        return act in (2,3) and p["hp"]<=p["max_hp"]*(.32 if act==2 else .48)

    def ready(self,s):
        if super().ready(s):
            return True
        return (s["decision"]=="combat_play" and s["context"].get("room_type")=="Monster"
                and self.key(s) not in self.seen and self.low(s))

    def remember(self,e):
        if e.state["decision"]=="map_select" and self.low(e.state):
            self.payload=e.export_map()
            self.offset=len(self.history)
        else:
            super().remember(e)

    def budget(self,s):
        act,_,room=self.key(s)
        if room=="Monster":
            return 3 if act==2 else 4
        if room=="Boss":
            return (4,9,24)[act-1]
        return super().budget(s)


def tactical(s,actions,scores):
    """Bounded current-state preferences. No host, hidden draw or speculative step."""
    if s["decision"]!="combat_play":
        return scores
    enemies=s.get("enemies",[])
    p=s["player"]
    danger=max(0,sum(incoming(e) for e in enemies)-p.get("block",0))
    urgent=danger>=p["hp"]
    out=scores.copy()
    for i,a in enumerate(actions):
        op=a["action"]
        if op=="end_turn" and urgent:
            out[i]-=2.
        if op!="play_card":
            continue
        card=s["hand"][a["args"]["card_index"]]
        if card.get("type")=="Power" and (s.get("round") or 1)<=2 and not urgent:
            out[i]+=.46
        block=(card.get("stats") or {}).get("block") or 0
        if danger:
            out[i]+=min(1.6 if urgent else .38,min(danger,block)*(.16 if urgent else .038))
        target=a["args"].get("target_index")
        hits={r["target_index"]:r.get("total_damage") or r.get("damage") or 0
              for r in card.get("damage_by_target") or []}
        alive=[j for j,x in enumerate(enemies) if x["hp"]>0]
        killed=[j for j in alive if (target==j or card.get("target_type")=="AllEnemies")
                and hits.get(j,0)>=enemies[j]["hp"]+enemies[j].get("block",0)]
        if killed:
            out[i]+=9. if len(killed)==len(alive) else (1.7 if any(incoming(enemies[j]) for j in killed) else .6)
    return out


class Student:
    search_type=DeepSearch

    def __init__(self,base,teacher,run):
        self.net=policy(run/"student.pt")
        self.specialist=policy(run/"specialist.pt")
        self.mix=load(run/"specialist.pt")["mix"]
        self.deck=DeckValue()
        self.deck.load_state_dict(torch.load(teacher/"deck.pt",map_location="cpu",weights_only=True)["model"])
        self.deck.eval()

    @torch.inference_mode()
    def __call__(self,envs):
        result=[np.zeros(1,np.float32) for _ in envs]
        ids=[i for i,e in enumerate(envs) if len(e.actions)>1]
        if not ids:
            return result
        obs=[observe(envs[i].state,envs[i].actions,True) for i in ids]
        scores=self.net(*collate(obs,"cpu"))[0].numpy()
        special=[j for j,i in enumerate(ids) if boss(envs[i].state)]
        if special:
            expert=self.specialist(*collate([obs[j] for j in special],"cpu"))[0].numpy()
            for k,j in enumerate(special):
                n=obs[j][1]
                scores[j,:n]=(1-self.mix)*scores[j,:n]+self.mix*expert[k,:n]
        for j,i in enumerate(ids):
            e=envs[i]
            s=e.state
            x=scores[j,:len(e.actions)].copy()
            if s["decision"]=="card_reward":
                offers=[deck_features(s,s["cards"][a["args"]["card_index"]]
                    if a["action"]=="select_card_reward" else None) for a in e.actions]
                strength=self.deck(torch.from_numpy(np.stack(offers))).numpy()
                x+=np.clip(strength-strength.mean(),-.45,.45)
            result[i]=tactical(s,e.actions,prioritize(s,e.actions,x))
        return result
