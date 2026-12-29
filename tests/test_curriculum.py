import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from spirelab import Env, HostError
from spirelab.rl.curriculum import Curriculum


class CourseTest(unittest.TestCase):
    def test_unobserved_boss_is_not_a_win(self):
        e=Env()
        e.seed, e.actions, e.steps, e.slow_steps, e.boss_acts = "boss", [dict(action="select_map_node")], 0, 0, set()
        e.state={"decision":"map_select","context":{"act":2,"room_type":"Map"}}
        reward={"decision":"card_reward","context":{"act":2,"room_type":"Boss"}}
        with patch.object(e,"validate"), patch.object(e,"_request"), patch.object(e,"_accept",return_value=reward):
            with self.assertRaisesRegex(HostError,"unverified boss combat"):
                e.step(0)
        c=Curriculum(dict(stage=2,history=[1,1]))
        defeat=dict(stage=2,act=2,win=False,truncated=False,fights=[dict(room="Boss",act=1)])
        c.restore_verified_window([defeat,dict(defeat,act=3),
                dict(defeat,act=3,fights=[dict(room="Boss",act=1),dict(room="Boss",act=2)])])
        self.assertEqual(c.state()["history"],[0,1])

    def test_matched_reports(self):
        from spirelab.compare import match, render
        def report(act):
            return dict(character="Ironclad", ascension=0, runs=[
                dict(seed="a", status="finished", floor=5, act=act),
                dict(seed="b", status="error" if act==2 else "finished", floor=2, act=1)])
        left, right = report(1), report(2)
        self.assertEqual(match([left, right])[1], ["a"])
        page=render([left, right], ["old","<new>"])
        self.assertIn("+17.00", page)
        self.assertIn("&lt;new&gt;", page)
        right["runs"][0]["seed"]="z"
        self.assertRaises(ValueError, match, [left, right])

    def test_promote_and_restore(self):
        c = Curriculum()
        def finish(stage, act, truncated=False):
            c.observe(dict(stage=stage, act=act, truncated=truncated, win=False))
        finish(1, 2, True)
        for _ in range(80):
            finish(1, 1)
        for _ in range(19):
            finish(1, 2)
        self.assertEqual(c.metrics()["games"], 99)
        self.assertEqual(c.stage, 1)
        c = Curriculum(c.state())
        finish(1, 2)
        self.assertEqual(c.stage, 2)
        finish(1, 3)
        self.assertEqual(c.metrics()["games"], 0)
        for _ in range(96):
            finish(2, 1)
        for _ in range(4):
            finish(2, 3)
        self.assertEqual(c.stage, 2)
        finish(2, 3)
        self.assertEqual(c.stage, 3)
        c.observe(dict(stage=3, act=3, win=True, truncated=False))
        self.assertEqual(c.metrics()["successes"], 1)

    def test_bonus_requires_transition(self):
        self.assertEqual(Curriculum.bonus(1, 1, 2, False), 1.2)
        self.assertEqual(Curriculum.bonus(1, 2, 2, False), 0)
        self.assertEqual(Curriculum.bonus(2, 2, 3, False), 2.)
        self.assertEqual(Curriculum.bonus(3, 3, 3, True), 4.)
        self.assertEqual(Curriculum.bonus(3, 3, 3, False), 0)

    def test_consecutive_slow_steps(self):
        e = Env()
        e.slow_steps, e.steps, e.seed = 0, 0, "test"
        e.actions = [dict(action="end_turn")]
        import unittest.mock as mock
        with patch.object(e,"validate"), patch.object(e,"_request"), patch.object(e,"_accept",
            return_value={"decision":"combat_play"}), patch("spirelab.env.monotonic",
            side_effect=[0,5,5,5.01,6,11,11,16,16,21]):
            e.proc = mock.Mock()
            e.proc.wait.return_value = 0
            e.step(0)
            e.step(0)
            self.assertEqual(e.slow_steps, 0)
            e.step(0)
            e.step(0)
            with self.assertRaisesRegex(HostError, "three consecutive"):
                e.step(0)
            self.assertIsNone(e.proc)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_warm_start_then_resume(self):
        from spirelab.train import main, load
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            fresh = Path(tmp) / "new"
            options = ["--envs","1","--prefetch","0","--horizon","4","--minibatch","4",
                       "--updates","1","--device","cpu","--epochs","1"]
            main(["--run",str(old),*options])
            main(["--run",str(fresh),"--init-from",str(old/"latest.pt"),"--curriculum",*options])
            init = load(fresh/"initial.pt")
            self.assertEqual(init["steps"],0)
            self.assertEqual(init["origin"]["steps"],4)
            self.assertFalse(init["optimizer"]["state"])
            for key,value in load(old/"latest.pt")["model"].items():
                self.assertTrue(init["model"][key].equal(value))
            main(["--resume",str(fresh/"latest.pt"),"--updates","1","--device","cpu"])
            saved = load(fresh/"latest.pt")
            self.assertEqual(saved["steps"],8)
            self.assertTrue(saved["config"]["curriculum"])
            self.assertEqual(saved["course"]["stage"],1)
            self.assertEqual(saved["origin"],init["origin"])
