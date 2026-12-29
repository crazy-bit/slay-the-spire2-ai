import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from spirelab.selection import DEV,TEST,promote,score
from spirelab.rl.practice import Practice
from spirelab.rl.lookahead import plan
from spirelab.env import Env


class EndgameTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run=Path(tmp.name)

    def report(self,step,act=1,miss=0):
        name="initial.pt" if step==0 else f"milestone-{step:07}.pt"
        (self.run/name).write_text(str(step))
        rows=[dict(seed=s,status="error" if i<miss else "finished",act=act,
                   floor=12,victory=False) for i,s in enumerate(DEV)]
        return dict(checkpoint=name,training_steps=step,finished=len(DEV)-miss,wins=0,runs=rows)

    def test_promotion_freezes_best_and_rejects_bad_coverage(self):
        for step,act,miss,expected in [(0,1,0,0),(100,2,0,100),(200,1,0,100),(300,3,4,100),(400,2,0,100)]:
            result=promote(self.run,self.report(step,act,miss))
            self.assertEqual(result["steps"],expected)
            self.assertEqual((self.run/"best.pt").read_text(),str(expected))

    def test_dev_only(self):
        self.assertTrue(set(DEV).isdisjoint(TEST))
        r=self.report(0)
        r["runs"][0]["seed"]=TEST[0]
        with self.assertRaises(ValueError):
            score(r)

    def test_third_act_requires_a_boss_and_does_not_recycle(self):
        bank=Practice(self.run,74,endgame=True)
        env=SimpleNamespace(state=dict(context=dict(act=3,floor=13),decision="map_select"),
            seed="V7T74X6",start_floor=8,start_act=2,captured=set(),boss_acts=set(),
            export_map=lambda:"map")
        bank.capture(env)
        self.assertFalse(bank.items)
        env.boss_acts.add(2)
        bank.capture(env)
        self.assertEqual(bank.items[0]["act"],3)
        env.start_act=3
        env.state["context"]["floor"]=8
        bank.capture(env)
        self.assertEqual(len(bank.items),1)
        bank.items += [dict(act=2,floor=0)]*6
        self.assertEqual([x and x["act"] for x in map(bank.choose,range(5))],[None,2,None,3,3])

    def test_shop_noop_mask(self):
        with Env() as env:
            item=dict(index=0,cost=5,is_stocked=True)
            s=dict(decision="shop",type="decision",context=dict(act=1),cards=[],relics=[],
                   potions=[item],player=dict(gold=10,max_potions=2))
            env.proc=SimpleNamespace(pid=1)
            env.steps=env.slow_steps=0
            env.failed_buys=[]
            env.boss_acts=set()
            env.seed="x"
            try:
                env._accept(s)
                with patch.object(env,"_request",return_value=s):
                    env.step(1)
                self.assertEqual([a["action"] for a in env.actions],["leave_room"])
            finally:
                env.proc=None

    def test_replay_version_and_explanation(self):
        from spirelab.trace import render
        html=render(dict(version=7,search=True,rows=[]))
        self.assertIn("V7 根据策略",html)
        self.assertIn("V6 对照",html)
        self.assertIn("前瞻调整",html)


class PlanTests(unittest.TestCase):
    def setUp(self):
        hit=dict(cost=1,damage_by_target=[dict(target_index=0,damage=6)])
        self.s=dict(decision="combat_play",context=dict(room_type="Boss"),
            enemies=[dict(hp=12,intents=[dict(damage=10)])],player=dict(hp=7),
            hand=[hit,hit,dict(cost=1,stats=dict(block=7))],energy=2)
        self.a=[dict(action="play_card",args=dict(card_index=i,**({"target_index":0} if i<2 else {}))) for i in range(3)]
        self.a.append(dict(action="end_turn",args={}))

    def test_combo_and_single_use(self):
        pick,why=plan(self.s,self.a,2)
        self.assertIn(pick,[0,1])
        self.assertEqual(why["reason"],"finish")
        self.assertEqual(sorted(why["line"]),[0,1])
        self.s["energy"]=1
        self.assertEqual(plan(self.s,self.a,2),(2,None))
        self.assertEqual(plan(self.s,self.a,0)[1]["reason"],"survive")

    def test_avoid_reusing_same_slot(self):
        self.assertEqual(plan(self.s,[self.a[0],self.a[0],self.a[2]],2),(2,None))

    def test_guard_and_potion(self):
        self.s["context"]["room_type"]="Monster"
        self.s["player"]["hp"]=50
        self.assertEqual(plan(self.s,self.a,2),(2,None))
        self.s["context"]["room_type"]="Boss"
        self.a[3]["action"]="use_potion"
        self.assertEqual(plan(self.s,self.a,3),(3,None))
