"""Short visible-hand beam search used only for inference, never PPO sampling."""
from .features import incoming


def plan(state, actions, greedy, depth=4, width=24):
    """Return the first action and an optional explanation. Replan after each play.

    The approximation holds current damage previews and intents fixed. It cannot
    see the draw pile order, future RNG, new powers or enemy responses.
    """
    if state["decision"]!="combat_play" or len(actions)<2:
        return greedy,None
    enemies=state.get("enemies",[])
    if not enemies or actions[greedy]["action"]=="use_potion":
        return greedy,None
    hp=state["player"]["hp"]
    guard=state["player"].get("block",0)
    energy=state["energy"]
    health=tuple(e["hp"]+e.get("block",0) for e in enemies)
    attacks=tuple(incoming(e) for e in enemies)
    danger=max(0,sum(attacks)-guard)
    if state["context"]["room_type"] not in ("Boss","Elite") and danger<hp:
        return greedy,None
    cards=[]
    for index,a in enumerate(actions):
        if a["action"]!="play_card":
            continue
        slot=a["args"]["card_index"]
        c=state["hand"][slot]
        cost=c.get("cost")
        if not isinstance(cost,int) or cost<0 or c.get("star_cost") or "X" in (c.get("keywords") or []):
            continue
        stats=c.get("stats") or {}
        block=max(0,stats.get("block") or 0)
        target=a["args"].get("target_index")
        hits=[0]*len(enemies)
        for row in c.get("damage_by_target") or []:
            t=row["target_index"]
            if t==target or c.get("target_type")=="AllEnemies":
                hits[t]=max(0,row.get("total_damage") or row.get("damage") or 0)
        if not (block or any(hits)):
            continue
        cards.append((index,slot,cost,block,target,tuple(hits)))
    if len(cards)<1:
        return greedy,None

    def grade(remaining,shield):
        loss=max(0,sum(x for x,y in zip(attacks,remaining) if y>0)-shield)
        dealt=sum(health)-sum(remaining)
        kills=remaining.count(0)
        return (not any(remaining),loss<hp,dealt+6*kills-1.75*loss),loss

    # Enumerate each possible opener once before pruning the next depth.
    first={}
    frontier=[((),0,energy,guard,health)]
    for _ in range(depth):
        next_nodes={}
        for path,mask,left,shield,rest in frontier:
            for idx,slot,cost,block,target,hits in cards:
                if (mask>>slot)&1 or cost>left or (target is not None and rest[target]<=0):
                    continue
                remain=tuple(max(0,x-y) for x,y in zip(rest,hits))
                route=path+(idx,)
                score,loss=grade(remain,shield+block)
                best=first.get(route[0])
                if best is None or score>best[0]:
                    first[route[0]]=(score,loss,route)
                if not score[0]:
                    sig=(route[0],mask|(1<<slot),remain)
                    next_nodes[sig]=(score,(route,sig[1],left-cost,shield+block,remain))
        frontier=[n for _,n in sorted(next_nodes.values(),key=lambda x:x[0],reverse=True)[:width]]
        if not frontier:
            break
    if not first:
        return greedy,None
    win,loss,path=max(first.values(),key=lambda row:(row[0],row[2][0]==greedy,-len(row[2])))
    base,base_loss,_=first.get(greedy,(*grade(health,guard),()))
    reason=None
    if win[0] and not base[0]:
        reason="finish"
    elif win[1] and not base[1]:
        reason="survive"
    elif (greedy in first and loss+5<=base_loss and win[2]>=base[2]+5
          and win[1] and not base[0]):
        reason="defend"
    if reason and path[0]!=greedy:
        return path[0],dict(reason=reason,line=list(path),before=base_loss,after=loss)
    return greedy,None
