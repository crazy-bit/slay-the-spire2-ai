import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from spirelab.v11_policy import check
from spirelab.v11_train import score
from spirelab.v13_policy import entry
from spirelab.v13_report import snapshot
from spirelab.v13_rollout import run


class TestV13(unittest.TestCase):
    def test_budget(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"usage.json"
            self.assertEqual(check(f),"wait")
            for v,age,want in [(50,0,"run"),(49.9,0,"stop"),(93,170,"wait"),(104,0,"wait"),(0,0,"stop")]:
                f.write_text(json.dumps(dict(remaining=v,time=time.time()-age)),encoding="utf8")
                self.assertEqual(check(f),want)

    def test_new_act(self):
        s=dict(decision="map_select",context=dict(act=2,floor=0),
               choices=[dict(type="Monster",row=1),dict(type="Ancient",row=0)])
        self.assertEqual(entry(s),1)
        s["context"]["floor"]=1
        self.assertIsNone(entry(s))

    def test_progress(self):
        r=dict(act=1,floor=17,boss_acts=[1],status="finished",victory=False)
        self.assertGreater(score(dict(r,act=2,floor=1)),score(r))
        self.assertEqual(score(dict(r,status="error")),0)

    def test_single_pass(self):
        r=dict(act=1,floor=1,boss_acts=[],status="finished",victory=False)
        with patch("spirelab.v13_rollout.route_run",return_value=((r,[]),(r,[]),[])) as route:
            first,final,attempts=run("A",[[1],[2]],None,lambda *_:None,False)
            self.assertEqual(first,final)
            self.assertEqual(route.call_count,1)
            self.assertEqual(len(attempts),1)

    def test_reject_bad_replay(self):
        r=dict(seed="A",steps=500,act=3,floor=16,boss_acts=[1,2,3],status="finished",victory=True)
        with patch("spirelab.v13_rollout.route_run",return_value=((r,[]),(r,[]),[])):
            first,final,attempts=run("A",[[1]],None,lambda *_:None,True)
            self.assertFalse(first[0]["victory"])
            self.assertFalse(final[0]["victory"])
            self.assertIn("rejected",attempts[0])

    def test_separate_stage_stats(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"iron-a0-v13"
            r=dict(act=3,floor=16,boss_acts=[1,2,3],status="finished",victory=True)
            record=dict(seed="S",plain=dict(r,victory=False),search=r,
                        attempts=[dict(trials=[{}]),dict(trials=[{},{}])])
            for stage in ("test","tune"):
                path=root/stage/"games.jsonl"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(record)+"\n{",encoding="utf8")
            data=snapshot(Path(td))
            self.assertEqual(len(data["games"]),1)
            self.assertEqual(data["arms"][0]["trials"],3)
            self.assertEqual(data["arms"][0]["search"]["wins"],1)
            self.assertFalse(data["arms"][0]["success"])

