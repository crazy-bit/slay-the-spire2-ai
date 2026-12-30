import unittest
import numpy as np
from spirelab.live_policy import tactics
from spirelab.v14_policy import BASE, tactics as original


def enemy(name, hp, attack=0, minion=False, block=0):
    return dict(id=name, name=name, hp=hp, max_hp=hp, block=block,
                powers=[dict(id="POWER.MINION_POWER")] if minion else [],
                intents=[dict(total_damage=attack)])


def scenario(foes):
    card = dict(id="STRIKE_IRONCLAD", type="Attack", can_play=True, cost=1,
                target_type="AnyEnemy", stats=dict(damage=8))
    state = dict(player=dict(hp=12, max_hp=80, block=0, potions=[]),
                 context=dict(act=2, room_type="Monster"), energy=1, enemies=foes, hand=[card])
    actions = [dict(action="play_card", args=dict(card_index=0, target_index=i))
               for i in range(len(foes))]
    actions.append(dict(action="end_turn", args={}))
    return state, actions


class TestLivePolicy(unittest.TestCase):
    def test_no_kill_farming(self):
        state, actions = scenario([enemy("TOUGH_EGG", 3), enemy("OVICOPTER", 92, 24)])
        self.assertEqual(original(state, actions, BASE).argmax(), 0)
        self.assertEqual(tactics(state, actions, BASE).argmax(), 1)
        self.assertEqual(tactics(state, actions, BASE)[-1], original(state, actions, BASE)[-1])

    def test_possible_lethal_is_prevented(self):
        state, actions = scenario([enemy("Leader", 92), enemy("Add", 3, 16, True)])
        self.assertEqual(tactics(state, actions, BASE).argmax(), 1)
        state["player"]["block"] = 16
        self.assertEqual(tactics(state, actions, BASE).argmax(), 0)

    def test_armor_and_preview_are_respected(self):
        state, actions = scenario([enemy("Add", 7, 14, True, 5), enemy("Leader", 92)])
        self.assertEqual(tactics(state, actions, BASE).argmax(), 1)
        state["hand"][0]["damage_by_target"] = [dict(target_index=0, total_damage=12)]
        self.assertEqual(tactics(state, actions, BASE).argmax(), 0)

    def test_finishing_the_leader_wins(self):
        state, actions = scenario([enemy("Add", 2, 16, True), enemy("Leader", 8)])
        self.assertEqual(tactics(state, actions, BASE).argmax(), 1)

    def test_only_compare_legal_targets_for_same_card(self):
        state, actions = scenario([enemy("Add", 3, minion=True), enemy("Leader", 92)])
        limited = [actions[0], actions[-1]]
        np.testing.assert_array_equal(tactics(state, limited, BASE), original(state, limited, BASE))
        state["enemies"][1]["is_targetable"] = False
        np.testing.assert_array_equal(tactics(state, limited, BASE), original(state, limited, BASE))

    def test_regular_fights_and_multiple_leaders_unchanged(self):
        for foes in ([enemy("A", 4), enemy("B", 60)],
                     [enemy("A", 4), enemy("B", 60), enemy("C", 2, minion=True)]):
            state, actions = scenario(foes)
            np.testing.assert_array_equal(tactics(state, actions, BASE), original(state, actions, BASE))

    def test_targeted_potion(self):
        state, _ = scenario([enemy("Add", 13, minion=True), enemy("Leader", 84)])
        state["player"]["potions"] = [dict(index=1, id="FIRE_POTION")]
        actions = [dict(action="use_potion", args=dict(potion_index=1, target_index=i)) for i in (0, 1)]
        self.assertEqual(tactics(state, actions, BASE).argmax(), 1)
