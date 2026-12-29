import tempfile
import unittest
from pathlib import Path
from spirelab.rl.practice import Practice, bonus, synergy


class MapEnv:
    def __init__(self):
        self.seed="V6T73X3"
        self.start_floor=None
        self.boss_acts={1}
        self.captured=set()
        self.state=dict(decision="map_select",context=dict(act=2,floor=8),player=dict(hp=32))

    def export_map(self):
        return '{\r\n  "seed": "V6T73X3"\r\n}'

    def reset(self,seed,payload=None):
        self.seed,self.payload=seed,payload
        return self.state


class PracticeTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        self.bank=Practice(self.path,73)
        self.env=MapEnv()

    def test_map_eligibility(self):
        e=self.env
        e.boss_acts.clear()
        self.bank.capture(e)
        self.assertFalse(self.bank.items)
        e.boss_acts.add(1)
        e.start_floor=0
        self.bank.capture(e)
        self.assertFalse(self.bank.items)
        e.start_floor=None
        self.bank.capture(e)
        self.bank.capture(e)
        self.assertEqual(len(self.bank.items),1)
        self.assertIsNone(self.bank.choose(3))

    def test_crlf_and_resume(self):
        e=self.env
        self.bank.capture(e)
        bank=Practice(self.path,73,self.bank.items)
        item=bank.items[0]
        p=bank.path(item)
        self.assertEqual(p.read_bytes(),e.export_map().encode())
        for data in [e.export_map(),e.export_map().replace("\n","\r\n")]:
            p.write_bytes(data.encode())
            self.assertIsNone(bank.reset(e,"V6T73X4",item))
            self.assertEqual((e.payload,e.start_floor),(e.export_map(),8))

    def test_bad_data_and_mismatched_observations_restart(self):
        e=self.env
        self.bank.capture(e)
        item=self.bank.items[0]
        e.state["player"]["hp"]=30
        self.assertIn("differs",self.bank.reset(e,"V6T73X5",item)["message"])
        self.assertIsNone(e.start_floor)
        self.bank.path(item).write_bytes(b"changed")
        self.assertIn("Changed",self.bank.reset(e,"V6T73X6",item)["message"])
        self.assertEqual(e.seed,"V6T73X6")
        with self.assertRaises(ValueError):
            self.bank.path({"key":"../file"})

    def test_mix_and_determinism(self):
        for i in range(6):
            e=MapEnv()
            e.state["context"]["floor"]=(0,8,13)[i%3]
            self.bank.capture(e)
        self.assertIsNone(self.bank.choose(8))
        self.assertEqual(self.bank.choose(9),Practice(self.path,73,self.bank.items).choose(9))
        self.assertEqual({self.bank.choose(i)["floor"] for i in range(1,100,2)},{0,8,13})

    def test_hp_and_elite(self):
        def s(hp,act=2):
            return dict(decision="combat_play",context=dict(act=act),player=dict(hp=hp,max_hp=100))
        self.assertAlmostEqual(bonus(s(80),s(70),False),-.05)
        self.assertAlmostEqual(bonus(s(30),s(20),False),-.1)
        self.assertAlmostEqual(bonus(s(30),s(20),True),.05)
        self.assertEqual(bonus(s(30),s(80,3),False),0.)
        self.assertEqual(bonus(s(30,1),s(20,1),True),0.)

    def test_deck_changes(self):
        cards=[dict(id="CARD.STRIKE_IRONCLAD")]*5
        def state(deck):
            return dict(decision="card_reward",context=dict(act=1),player=dict(deck=deck))
        a=state(cards)
        b=state(cards+[dict(id="CARD.PERFECTED_STRIKE")])
        self.assertEqual(synergy(a["player"]),0.)
        self.assertAlmostEqual(bonus(a,b,False),.045)
        self.assertEqual(bonus(b,b,False),0.)
        self.assertAlmostEqual(bonus(b,a,False),-.045)
