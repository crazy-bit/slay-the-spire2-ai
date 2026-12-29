from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from spirelab.experience import examples,deck_features,store_episode,reset
from spirelab.distill import validation,dataset,actor_batch
from spirelab.branches import Search,search
from spirelab.env import HostError
from spirelab.v8_report import render,snapshot_v8
from spirelab.rl.ppo import Policy
from spirelab.rl.practice import digest


def state(room="Boss",act=2,floor=16):
    return dict(decision="combat_play",hand=[],enemies=[],
                context=dict(act=act,floor=floor,room_type=room),
                player=dict(hp=44,max_hp=80,gold=100,deck=[]))


def sample(pos,room="Elite",role=0,n=2):
    return ((np.ones((n+1,27),np.float32),n,role),1,pos,room,44,dict(action="end_turn"))


class Training(unittest.TestCase):
    def test_pick_has_no_side_effects(self):
        s=state()
        card=dict(id="example",type="Attack",cost=1,stats=dict(damage=6))
        after=deck_features(s,card)
        self.assertEqual(s["player"]["deck"],[])
        self.assertFalse(np.array_equal(after,deck_features(s)))
        s["player"]["deck"].append(card)
        np.testing.assert_array_equal(deck_features(s),after)

    def test_exclude_final_loss_and_forced_actions(self):
        steps=[sample(5),sample(6,role=1),sample(7,n=1),sample(10,"Boss")]
        self.assertEqual(len(examples(steps,10,False)),1)
        self.assertEqual(len(examples(steps,10,True)),3)

    def test_holdout_rejected(self):
        for prefix in ["V8TEST","V8DEV","V7TEST","V6VAL"]:
            with self.assertRaises(ValueError):
                reset(None,None,(prefix+"00000",None))

    def test_seed_split_and_labels(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            seeds=["V8T84X"+str(i) for i in range(100)]
            a=next(s for s in seeds if not validation(s))
            b=next(s for s in seeds if validation(s))
            rows=[]
            for i,seed in enumerate([a,b,a]):
                rows.append(store_episode(path,i,seed,None,[sample(10),sample(33,"Boss")],
                    [(deck_features(state()),28),(deck_features(state()),29)],state()))
            (path/"complete").write_text("3")
            (path/"index.jsonl").write_text("\n".join(map(json.dumps,rows)))
            split,maps,_=dataset(path)
            self.assertEqual(list(map(len,split)),[2,1])
            self.assertEqual(maps[0][1].tolist(),[1,0,1,0])

    def test_mask(self):
        batch,_,_=actor_batch([(sample(0,n=n)[0],1,1.) for n in (2,4)])
        model=Policy(width=16,layers=1,heads=2,hierarchical=True)
        scores=model(*batch)[0]
        self.assertTrue(torch.isneginf(scores[0,2:]).all())
        self.assertTrue(torch.isfinite(scores[1]).all())


class Report(unittest.TestCase):
    def test_common_finished_only(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            for i,tag in enumerate(["control","v8test-blend","v8test-search"]):
                rows=[dict(seed="V8TEST00000",status="finished",act=1,floor=5+i,boss_acts=[],
                           victory=False,branches=[],replayed=0,diverged=0)]
                if i==1:
                    rows.append(dict(seed="V8TEST00001",status="error",message="</script>"))
                else:
                    rows.append(dict(rows[0],seed="V8TEST00001"))
                report=dict(character="Ironclad",ascension=0,runs=rows)
                (path/(tag+".json")).write_text(json.dumps(report))
            doc=snapshot_v8(path)
            self.assertTrue(doc["complete"])
            self.assertEqual(len(doc["paired"]),1)
            self.assertEqual(doc["groups"][1]["finished"],1)
            self.assertEqual(doc["paired"][0][3][0],7)
            content=render(path)
            self.assertNotIn("<script src=",content)
            self.assertIn(r"\u003c/script\u003e",content)

    def test_partial_logs(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"v8test-search").mkdir()
            (path/"v8test-search/games.jsonl").write_text('{"seed":"unfinished"')
            doc=snapshot_v8(path)
            self.assertFalse(doc["complete"])
            self.assertEqual(doc["groups"][2]["total"],0)


class Branches(unittest.TestCase):
    def test_ready(self):
        b=Search("dev")
        self.assertFalse(b.ready(state("Elite",1)))
        s=state("Elite",2,4)
        self.assertTrue(b.ready(s))
        b.seen.add(b.key(s))
        self.assertFalse(b.ready(s))
        self.assertTrue(b.ready(state("Elite",2,10)))
        self.assertTrue(b.ready(state("Boss",2,16)))

    def test_replay_fails_closed(self):
        b=Search("dev")
        e=SimpleNamespace(state=state(),actions=[{},{"x":1}])
        b.line.extend([(digest(e.state),e.actions[1])]*3)
        self.assertEqual(b.execute(e,0),1)
        e.state["player"]["hp"]-=1
        self.assertEqual(b.execute(e,0),0)
        self.assertEqual((b.executed,b.diverged,len(b.line)),(1,1,0))

    def test_choose_clear_and_close_all(self):
        b=Search("dev")
        class Mock:
            def __init__(self,hp):
                self.state=state(act=1)
                self.actions=[dict(action="end_turn")]
                self.hp=hp
                self.closed=False
            def step(self,i):
                self.state["player"]["hp"]=self.hp
                self.state["decision"]="card_reward"
                return self.state,0,self.hp==0,False,{}
            def close(self):
                self.closed=True
        envs=[Mock(i) for i in (0,12,30,19)]
        clones=iter(envs)
        b.clone=lambda s:next(clones)
        e=SimpleNamespace(steps=0,state=state(act=1))
        with ThreadPoolExecutor(1) as pool:
            search([(e,b)],lambda group:[np.zeros(1) for _ in group],pool)
        self.assertEqual(b.log[0]["chosen"],2)
        self.assertEqual(len(b.line),1)
        self.assertTrue(all(x.closed for x in envs))

    def test_unavailable_branch_never_replayed(self):
        b=Search("dev")
        def fail(s):
            raise HostError("different state")
        b.clone=fail
        e=SimpleNamespace(steps=0,state=state(act=1))
        with ThreadPoolExecutor(2) as pool:
            search([(e,b)],None,pool)
        self.assertIsNone(b.log[0]["chosen"])
        self.assertFalse(b.line)
