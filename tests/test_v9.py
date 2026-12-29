import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
import numpy as np

from spirelab.v9_boss import boss,training_data,reward
from spirelab.v9_agent import DeepSearch,tactical
from spirelab.v9_resources import prioritize,card_bonus
from spirelab.v9_collect import Recorder
from spirelab.v9_distill import read_data
from spirelab.v9_report import render,snapshot_v9
from spirelab.branches import Search


def scene(act=3,room="Boss",hp=18):
    return dict(decision="combat_play",context=dict(act=act,floor=11,room_type=room),
                player=dict(hp=hp,max_hp=80,gold=120,deck=[],potions=[]),
                enemies=[dict(hp=8,block=2,intents=[dict(damage=20)])],hand=[])


class Resources(unittest.TestCase):
    def test_shop_uses_card_energy_cost(self):
        a=dict(name="A",type="Power",card_cost=1,cost=150)
        b=dict(a,cost=10)
        self.assertEqual(card_bonus(a,[]),card_bonus(b,[]))
        s=scene()
        s.update(decision="shop",relics=[dict(cost=80),dict(cost=105)])
        actions=[dict(action="buy_relic",args=dict(relic_index=i)) for i in [0,1]]
        before=np.zeros(2)
        after=prioritize(s,actions,before)
        self.assertGreater(after[0],after[1])
        self.assertFalse(before.any())

    def test_potions(self):
        actions=[dict(action="use_potion",args={}),dict(action="end_turn",args={})]
        def score(s):
            return prioritize(s,actions,np.zeros(2))[0]
        self.assertGreater(score(scene()),score(scene(2,"Monster",80)))
        self.assertGreater(score(scene(2,"Monster",8)),score(scene(2,"Monster",80)))

    def test_lethal_includes_block(self):
        s=scene()
        s["hand"]=[{"damage_by_target":[dict(target_index=0,total_damage=d)]} for d in [9,10]]
        choices=[dict(action="play_card",args=dict(card_index=i,target_index=0)) for i in [0,1]]
        self.assertEqual(tactical(s,choices,np.zeros(2)).argmax(),1)


class Planning(unittest.TestCase):
    def test_v8_is_unchanged(self):
        v8=Search("x")
        v9=DeepSearch("x")
        self.assertEqual(v8.budget(scene()),12)
        self.assertEqual(v9.budget(scene()),24)
        self.assertFalse(v8.ready(scene(3,"Monster")))
        self.assertTrue(v9.ready(scene(3,"Monster")))
        self.assertFalse(v9.ready(scene(3,"Monster",75)))
        self.assertFalse(v9.ready(scene(1,"Monster")))

    def test_one_rescue_per_room(self):
        s=scene(2,"Monster",10)
        v9=DeepSearch("x")
        self.assertTrue(v9.ready(s))
        v9.seen.add(v9.key(s))
        self.assertFalse(v9.ready(s))


class Fit(unittest.TestCase):
    def test_specialist_scope(self):
        self.assertTrue(boss(scene()))
        self.assertFalse(boss(scene(2)))
        self.assertFalse(boss(scene(3,"Elite")))
        s=scene()
        s["decision"]="card_reward"
        self.assertFalse(boss(s))

    def test_terminal_bonus(self):
        a=reward(scene(),dict(victory=True),True)
        b=reward(scene(),dict(victory=False),True)
        self.assertAlmostEqual(a-b,6.)

    def test_no_return_leakage(self):
        first=[(None,0,-.5,.2,3.)]
        second=[(None,0,-1.,.3,-3.)]
        data=training_data([first,second])
        np.testing.assert_allclose(data[-1],[3.,-3.])
        np.testing.assert_allclose(data[-2],[2.8,-3.3])

    def test_reject_held_out(self):
        with TemporaryDirectory() as folder:
            folder=Path(folder)
            (folder/"complete").write_text("1")
            for seed in ("V8TEST00001","V9TEST00001","V9DEV00001"):
                (folder/"index.jsonl").write_text(json.dumps(dict(source=None,seed=seed)))
                with self.assertRaisesRegex(ValueError,"Not training data"):
                    read_data(folder)

    def test_discard_diverged_plan(self):
        with TemporaryDirectory() as folder:
            recorder=Recorder(None,Path(folder))
            b=SimpleNamespace(start=("V9T91X1",None),log=[],diverged=1,
                samples=[((np.ones((3,27)),2,0),1,0,True,5,"play_card")])
            recorder.finish(SimpleNamespace(state=scene(),steps=7),b,dict(status="finished",victory=True))
            r=json.loads((Path(folder)/"index.jsonl").read_text())
            self.assertEqual(r["decisions"],0)


class Report(unittest.TestCase):
    def test_snapshot_and_export(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)
            self.assertFalse(snapshot_v9(p)["complete"])
            for tag in ["control-plain","control","v9test-blend","v9test-search"]:
                r=dict(seed="V9TEST00000",status="finished",victory=False,act=1,floor=6,boss_acts=[],
                       branches=[],replayed=0,diverged=0)
                (p/(tag+".json")).write_text(json.dumps(dict(character="Ironclad",ascension=0,runs=[r])))
            html=render(p)
            self.assertNotIn("<script src=",html)
            self.assertIn("V9 独立评估",html)
            self.assertEqual(snapshot_v9(p)["paired"][0][0],"V9TEST00000")
