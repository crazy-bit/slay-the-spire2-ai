import unittest
from spirelab import Env, HostError, VectorEnv, baseline, candidates
from spirelab.route import route


class Actions(unittest.TestCase):
    def test_mask_and_targets(self):
        s=dict(decision="combat_play",hand=[
            dict(index=0,can_play=False),dict(index=1,can_play=True,
                                            target_type="AnyEnemy",valid_targets=[1])],
            player=dict(potions=[]),enemies=[{"hp":9},{"hp":8}])
        self.assertEqual(candidates(s),[
            dict(action="play_card",args=dict(card_index=1,target_index=1)),
            dict(action="end_turn",args={})])

    def test_selection_and_shop(self):
        s=dict(decision="card_select",cards=[1,2,3],min_select=2,max_select=2)
        self.assertEqual([a["args"]["indices"] for a in candidates(s)],["0,1","0,2","1,2"])
        s.update(min_select=0,max_select=1)
        self.assertEqual(candidates(s)[-1]["action"],"skip_select")
        s=dict(decision="shop",player={"gold":50},cards=[
            dict(index=0,is_stocked=False,cost=10),dict(index=1,is_stocked=True,cost=60),
            dict(index=2,is_stocked=True,cost=20)],potions=[],relics=[],card_removal_cost=70)
        self.assertEqual([a["action"] for a in candidates(s)],["leave_room","buy_card"])


class Runtime(unittest.TestCase):
    def test_natural_end_and_map(self):
        with Env() as e:
            s=e.reset("run_1")
            self.assertTrue(e.map()["rows"])
            self.assertRaises(ValueError,e.step,-1)
            screens=set()
            while True:
                screens.add(s["decision"])
                if s["decision"]=="combat_play":
                    self.assertEqual(len(s["draw_pile"]),s["draw_pile_count"])
                    self.assertEqual(s["draw_pile"],sorted(s["draw_pile"]))
                s,r,d,t,_=e.step(baseline(s,e.actions))
                if d or t: break
                self.assertEqual(r,0)
            self.assertTrue(d and not t)
            self.assertEqual(s["decision"],"game_over")
            self.assertIn("combat_play",screens)
            self.assertIn("map_select",screens)
            self.assertEqual(r,1 if s["victory"] else -1)
            self.assertFalse(e.actions)
            self.assertRaises(RuntimeError,e.step,0)

    def test_parallel_slots_repeat_and_partial_reset(self):
        with VectorEnv(3,max_steps=15) as v:
            states=v.reset(["run_1","run_1","run_2"])
            self.assertEqual(states[0],states[1])
            self.assertNotEqual(states[1],states[2])
            procs=[e.proc for e in v.envs]
            self.assertEqual(len(set(p.pid for p in procs)),3)
            self.assertRaises(ValueError,v.step,[0,8888,0])
            self.assertEqual([e.steps for e in v.envs],[0,0,0])
            for i in range(15):
                a,b,c=v.step([0,0,None])
                self.assertEqual(a[:4],b[:4])
                self.assertIsNone(c)
            self.assertTrue(a[3] and not a[2])
            self.assertEqual(a[1],0)
            obs=v.reset_at({0:"run_1"})
            self.assertEqual(obs,[states[0],None,None])
            self.assertIsNotNone(procs[0].poll())
            self.assertIs(v.envs[2].proc,procs[2])
            self.assertEqual(v.envs[2].state,states[2])
            self.assertIsNotNone(v.step([0,None,0])[2])
        self.assertTrue(all(p.poll() is not None for p in procs))

    def test_process_failure_is_not_a_defeat(self):
        with Env() as e:
            e.reset("run_1")
            e.proc.kill()
            e.proc.wait()
            self.assertRaises(HostError,e.step,0)
            self.assertIsNone(e.proc)
            self.assertEqual(e.reset("run_1")["decision"],"event_choice")

    def test_cross_act(self):
        result=route("route1")
        self.assertGreaterEqual(result["act"],2)


if __name__=="__main__":
    unittest.main()
