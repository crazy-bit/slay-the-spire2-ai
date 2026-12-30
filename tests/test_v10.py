from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import numpy as np
import torch
from spirelab.v10_features import BOSSES,boss_id,build_features,progress,terminal_score
from spirelab.v10_agent import card_plan,resource_scores,Planner
from spirelab.v10_fit import BuildNet,corpus
from spirelab.v10_collect import store
from spirelab.v10_report import snapshot_v10,render
from spirelab.v9_agent import Student


def scene(act=3,who=0):
    card=dict(id="CARD.TEST",name="Example",cost=1,type="Attack",stats=dict(damage=8))
    return dict(decision="card_reward",context=dict(act=act,floor=8,boss=dict(id=BOSSES[who])),
                player=dict(hp=36,max_hp=80,gold=90,deck=[card]*12,relics=[]),cards=[card])


class Features(unittest.TestCase):
    def test_hides_future(self):
        a,b=scene(2,1),scene(2,2)
        self.assertEqual(boss_id(a),-1)
        self.assertEqual(card_plan(a,a["cards"][0]),card_plan(b,b["cards"][0]))
        np.testing.assert_array_equal(build_features(a),build_features(b))

    def test_current_boss(self):
        s=scene()
        self.assertEqual(boss_id(s),0)
        s["context"]["boss"]=None
        self.assertEqual(boss_id(s),-1)
        aoe=dict(type="Attack",name="Group",target_type="AllEnemies")
        self.assertGreater(card_plan(scene(3,1),aoe),card_plan(scene(3,0),aoe))

    def test_offers_are_counterfactual(self):
        s=scene()
        x=build_features(s)
        self.assertEqual(x.shape,(608,))
        self.assertFalse(np.array_equal(x,build_features(s,s["cards"][0])))
        self.assertFalse(np.array_equal(x,build_features(s,relic=dict(name="Example",description="Strength"))))
        self.assertEqual(len(s["player"]["deck"]),12)
        self.assertFalse(s["player"]["relics"])

    def test_energy_not_gold(self):
        s=scene()
        c=s["cards"][0]
        np.testing.assert_array_equal(build_features(s,c),build_features(s,dict(c,cost=130,card_cost=1)))

    def test_early_no_value_query(self):
        a=[dict(action="select_card_reward",args=dict(card_index=0)),dict(action="skip_card_reward",args={})]
        out=resource_scores(scene(1),a,np.array([1.,0.]),None,1.)
        self.assertTrue(np.isfinite(out).all())

    def test_interaction_model(self):
        net=BuildNet().eval()
        x=torch.from_numpy(np.stack([build_features(scene())]*3))
        y=net(x,torch.arange(3))
        self.assertEqual(y.shape,(3,))
        y.sum().backward()
        self.assertGreater(net.factors.grad.abs().sum().item(),0)

    def test_search_budget(self):
        self.assertIs(Planner.search_type,Student.search_type)


class Reward(unittest.TestCase):
    def test_win_dominates(self):
        win=progress(10,10,1,True,1)
        self.assertGreater(win,progress(10,0,500,False,0))
        self.assertGreater(progress(10,1,1,False,0),progress(10,9,1,False,0))
        self.assertGreater(progress(10,200,1,False,0),terminal_score(scene(),None))

    def test_invalid_win_rejected(self):
        with self.assertRaises(ValueError):
            terminal_score(dict(victory=True),None)

    def test_rank_and_omit_failures(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            initial=(build_features(scene()),0)
            samples=[((np.ones((3,27)),2,0),0)]
            attempts=[(initial,(dict(win=False,score=1+i*.1,status="finished",reached=True,decisions=1),samples))
                      for i in range(6)]+[(initial,(dict(status="error"),[]))]
            store(p,dict(key="f"*64,seed="V7T74X12",floor=13),attempts)
            row=json.loads((p/"index.jsonl").read_text())
            self.assertEqual(row["selected"],[5,4,3,2])
            self.assertAlmostEqual(row["score"],1.25)

    def test_test_data_rejected(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/"complete").write_text("1")
            for prefix in ("V10TEST","V10DEV","V9TEST","V7TEST"):
                (p/"index.jsonl").write_text(json.dumps(dict(source="e"*64,seed=prefix+"00000")))
                with self.assertRaisesRegex(ValueError,"Unexpected training data"):
                    corpus(p)


class Dashboard(unittest.TestCase):
    def test_offline_snapshot(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            self.assertFalse(snapshot_v10(p)["complete"])
            for tag in ("control-plain","control","v10test-blend","v10test-search"):
                row=dict(status="finished",seed="V10TEST00000",act=2,floor=9,boss_acts=[1],
                    victory=False,branches=[],replayed=0,diverged=0)
                (p/(tag+".json")).write_text(json.dumps(dict(character="Ironclad",ascension=0,runs=[row])))
            snap=snapshot_v10(p)
            self.assertTrue(snap["complete"])
            self.assertEqual(len(snap["paired"][0]),5)
            page=render(p)
            self.assertNotIn("<script src=",page)
            self.assertIn("V10 独立评估",page)

