"""V14 single-run inference. Leave the frozen offline evaluation reproducible."""
from collections import defaultdict
from .v11_policy import incoming, key
from .v14_policy import tactics as base_tactics


def is_minion(enemy):
    return (enemy.get("is_minion") or key(enemy) == "TOUGH_EGG"
            or any(key(power) in {"MINION", "MINION_POWER"}
                   for power in enemy.get("powers") or []))


def projected_damage(card, target):
    return next((hit.get("total_damage") or hit.get("damage") or 0
                 for hit in card.get("damage_by_target") or []
                 if hit["target_index"] == target), (card.get("stats") or {}).get("damage") or 0)


def tactics(state, actions, weights):
    """Focus the single surviving leader when it can be legally targeted.

    Compare targets only for the same card or potion. Keep the original
    scores for defense, AoE, untargeted actions, and dangerous attackers.
    """
    scores = base_tactics(state, actions, weights)
    foes = state["enemies"]
    alive = {i for i, e in enumerate(foes) if e["hp"] > 0}
    minions = {i for i in alive if is_minion(foes[i])}
    leaders = alive - minions
    if not minions or len(leaders) != 1:
        return scores
    leader = next(iter(leaders))
    if not foes[leader].get("is_targetable", True):
        return scores
    player = state["player"]
    exposed = sum(incoming(foes[i]) for i in alive) - player.get("block", 0)
    groups = defaultdict(dict)
    for i, action in enumerate(actions):
        args = action["args"]
        target = args.get("target_index")
        op = action["action"]
        if target in alive and op in ("play_card", "use_potion"):
            slot = args.get("card_index") if op == "play_card" else args.get("potion_index")
            groups[op, slot][target] = i

    # V13 prefers the lowest effective HP. Undo only its penalty on the
    # leader, never a bonus on a defensive action or an unrelated card.
    focus = min(sorted(i for i in alive if foes[i].get("is_targetable", True)),
                key=lambda i: foes[i]["hp"] + foes[i].get("block", 0)
                - 25 * (foes[i]["name"] == "Rocket"))
    for (op, slot), targets in groups.items():
        if leader not in targets or len(targets) < 2:
            continue
        primary = targets[leader]
        if op == "play_card" and focus != leader:
            scores[primary] += weights[12]
        damage = {}
        debuff = False
        if op == "play_card":
            card = state["hand"][slot]
            damage = {i: projected_damage(card, i) for i in targets}
            stats = card.get("stats") or {}
            debuff = any(stats.get(v) for v in ("weakpower", "strengthloss"))
        else:
            potion = next((p for p in player.get("potions", []) if p["index"] == slot), {})
            if key(potion) == "FIRE_POTION":
                damage = dict.fromkeys(targets, 20)
            debuff = key(potion) == "WEAK_POTION"
        lethal = damage.get(leader, 0) >= foes[leader]["hp"] + foes[leader].get("block", 0)
        for target, index in targets.items():
            if target not in minions:
                continue
            enemy = foes[target]
            kill = damage.get(target, 0) >= enemy["hp"] + enemy.get("block", 0)
            # Don't chase a low-HP egg for the kill bonus. Preserve a defensive
            # target only when the hit can mitigate this turn's incoming damage.
            if not lethal and incoming(enemy) and exposed > 0 and (kill or debuff):
                continue
            scores[index] = min(scores[index], scores[primary] - 1.)
    return scores
