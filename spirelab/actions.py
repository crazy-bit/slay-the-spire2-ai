"""Map public state to candidate commands. The game remains the final validator."""
from itertools import combinations


def candidates(s):
    d = s["decision"]
    out = []

    def add(action, **args):
        out.append(dict(action=action, args=args))

    def targets(name, item, **args):
        if item.get("target_type") == "AnyEnemy":
            for i, enemy in enumerate(s["enemies"]):
                if (enemy.get("hp", 1) > 0 and enemy.get("is_targetable", True)
                        and (item.get("valid_targets") is None or i in item["valid_targets"])):
                    add(name, **args, target_index=i)
        else:
            add(name, **args)

    if d == "game_over":
        return []
    if d == "map_select":
        for point in s["choices"]:
            add("select_map_node", col=point["col"], row=point["row"])
    elif d == "combat_play":
        for card in s["hand"]:
            if card["can_play"]:
                targets("play_card", card, card_index=card["index"])
        add("end_turn")
        for item in s["player"].get("potions", []):
            if item.get("can_use", False):
                targets("use_potion", item, potion_index=item["index"])
    elif d in ("event_choice", "rest_site"):
        for opt in s["options"]:
            if not opt.get("is_locked") and opt.get("is_enabled", True):
                add("choose_option", option_index=opt["index"])
        if not out:
            add("leave_room")
    elif d == "card_reward":
        for i in range(len(s["cards"])):
            add("select_card_reward", card_index=i)
        if s.get("can_skip", True):
            add("skip_card_reward")
    elif d == "card_select":
        n = len(s["cards"])
        lo = max(0, s["min_select"])
        hi = min(n, s["max_select"])
        # Enumerate small sets, bound large selections. Do not materialize 2**deck.
        for size in range(max(1, lo), hi + 1):
            for group in combinations(range(n), size):
                add("select_cards", indices=",".join(map(str, group)))
                if len(out) >= 512:
                    break
            if len(out) >= 512:
                break
        if lo == 0:
            add("skip_select")
    elif d == "bundle_select":
        for i in range(len(s["bundles"])):
            add("select_bundle", bundle_index=i)
    elif d == "shop":
        add("leave_room")
        p = s["player"]
        for k in ("card", "relic", "potion"):
            if k == "potion" and len(p.get("potions", [])) >= p.get("max_potions", 0):
                continue
            for item in s[k+"s"]:
                if item.get("is_stocked") and item["cost"] <= p["gold"]:
                    add("buy_"+k, **{k+"_index": item["index"]})
        cost = s.get("card_removal_cost")
        if cost is not None and cost <= p["gold"] and s.get("can_remove", True):
            add("remove_card")
    return out


def baseline(state, actions):
    """Deterministic test policy, deliberately simple. No learned weights."""
    if state["decision"] == "rest_site":
        for i, a in enumerate(actions):
            idx = a["args"].get("option_index")
            if any(o["index"] == idx and o.get("option_id") == "HEAL" for o in state["options"]):
                return i
    return 0
