"""V5: route each decision to one of three policies at different time scales."""
import numpy as np

ROLES = ("combat", "deck", "route")


def role_id(state):
    decision = state["decision"]
    if decision == "combat_play":
        return 0
    if decision == "card_select":
        room = state["context"].get("room_type")
        return 0 if room in ("Monster", "Elite", "Boss") else 1
    if decision in ("card_reward", "bundle_select", "shop"):
        return 1
    if decision in ("map_select", "event_choice", "rest_site"):
        return 2
    raise ValueError(f"Unhandled V5 decision: {decision}")


def decision_gae(rewards, values, bootstrap, boundaries, roles, gamma, lam):
    """For route/deck choices, apply lambda at the next same-level decision.

    Within an option, discount each reward by gamma but do not decay the
    trace by lambda on every card play. At rollout cuts use the current
    acting critic, including truncations. Terminals use zero bootstrap.
    """
    delta = rewards + gamma * bootstrap - values
    advantage = np.zeros_like(values)
    for level in range(len(ROLES)):
        trace = np.zeros_like(values[0])
        for i in reversed(range(len(delta))):
            decay = lam
            if level and i + 1 < len(delta):
                decay = np.where(roles[i + 1] == level, lam, 1.)
            trace = delta[i] + gamma * (~boundaries[i]) * decay * trace
            mask = roles[i] == level
            advantage[i, mask] = trace[mask]
    return advantage, advantage + values
