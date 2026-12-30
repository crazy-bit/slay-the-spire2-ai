import unittest
from unittest.mock import patch
from spirelab.v14_eval import cap,portfolio,summary,BASE,CALIBRATION,MAX_ROUTES
from spirelab.v14_rollout import run
from spirelab.v14_policy import tactics,macro
from spirelab.v13_train import INITIAL
from spirelab.v13_policy import tactics as old_tactics

def calibration(wins,depth):
    return [dict(search=dict(victory=i<wins),attempts=[{}]*(depth if i<wins else 12))
            for i in range(CALIBRATION)]

class TestV14(unittest.TestCase):
    def test_budget_selection(self):
        for wins,depth,limit in [(29,8,8),(28,9,10),(26,12,12),(22,10,16),(21,9,MAX_ROUTES)]:
            self.assertEqual(cap(calibration(wins,depth)),limit)
        with self.assertRaises(ValueError):cap(calibration(40,1)[:-1])

    def test_portfolio(self):
        t=dict(candidates=[BASE.tolist(),(BASE+.01).tolist()],ranking=[1,0])
        with patch("spirelab.v14_eval.read",return_value=dict(weights=[INITIAL.tolist()]*2)):
            first=portfolio(t)
            self.assertEqual(first[0],t["candidates"][1])
            self.assertEqual(first,portfolio(t))
            self.assertEqual(len(first),MAX_ROUTES)

    def test_control_and_stopping(self):
        lost=dict(seed="X",act=2,floor=4,boss_acts=[1],status="finished",victory=False)
        won=dict(seed="X",act=3,floor=16,boss_acts=[1,2,3],status="finished",victory=True)
        attempts=[((lost,[]),(lost,[]),[{}]),((lost,[]),(won,[1]),[{},{}])]
        with patch("spirelab.v14_rollout.route_run",side_effect=attempts),patch("spirelab.v14_rollout.replay",return_value=dict(seed="X")):
            first,final,log=run("X",[BASE]*3,None,lambda *_:None,True)
            self.assertEqual(first[0],lost)
            self.assertEqual(final[0],won)
            data=summary([dict(plain=first[0],search=final[0],attempts=log)])
            self.assertEqual((data["count"],data["branches"],data["routes"]),(1,3,2))
            self.assertEqual(data["by_route"],{"2":1})
        with patch("spirelab.v14_rollout.route_run",side_effect=attempts):
            first,final,log=run("X",[BASE]*3,None,lambda *_:None,False)
            self.assertEqual(first,final)
            self.assertEqual(len(log),1)

    def test_v13_compatibility(self):
        state=dict(context=dict(room_type="Boss",act=3),hand=[],energy=0,
            player=dict(hp=50,block=0),enemies=[dict(hp=50,name="Target")])
        actions=[dict(action="end_turn",args={})]
        self.assertEqual(tactics(state,actions,INITIAL).tolist(),old_tactics(state,actions,INITIAL).tolist())

