import tempfile
import importlib.util
import unittest
from pathlib import Path
import json

AVAILABLE = importlib.util.find_spec('torch') and importlib.util.find_spec('numpy')
if AVAILABLE:
    import numpy as np
    import torch
    from spirelab.rl.hierarchy import decision_gae, role_id, ROLES
    from spirelab.rl.ppo import Policy, collate
    from spirelab.rl.features import WIDTH
    from spirelab.train import main, load


@unittest.skipUnless(AVAILABLE, "needs torch and numpy")
class TestHierarchy(unittest.TestCase):
    def test_route(self):
        for action,room,expected in [
            ("map_select","Map",2), ("rest_site","RestSite",2), ("event_choice","Event",2),
            ("card_select","Shop",1), ("card_reward","Boss",1), ("shop","Shop",1),
            ("bundle_select","Event",1), ("card_select","Boss",0), ("combat_play","Monster",0)]:
            self.assertEqual(role_id(dict(decision=action,context=dict(room_type=room))),expected)
        with self.assertRaises(ValueError):
            role_id(dict(decision="unsupported"))

    def test_discount_and_boundaries(self):
        roles=np.array([[2],[0],[1],[2],[0],[0]])
        r=np.array([[0],[0],[4],[8],[16],[1000]],dtype=np.float32)
        ends=np.array([[0],[0],[0],[0],[1],[1]],dtype=bool)
        z=np.zeros_like(r)
        a,ret=decision_gae(r,z,z,ends,roles,.5,.5)
        # Route at t0 sees t2 in full, then applies lambda at the next route choice.
        np.testing.assert_allclose(a[:,0],[2,1.75,12,16,16,1000])
        np.testing.assert_array_equal(a,ret)
        a,_=decision_gae(r[:1],z[:1],np.array([[10.]]),ends[:1],roles[:1],.5,.5)
        self.assertEqual(a.item(),5)

    def test_migration_and_gradients(self):
        torch.manual_seed(5)
        base=Policy(32,1,4)
        split=Policy(32,1,4,hierarchical=True)
        split.import_single(base.state_dict())
        x=np.ones((4,WIDTH),np.float32)
        x[1:,3:]=np.arange(3)[:,None]
        obs=[(x,3),(x,1),(x,2)]
        mixed=[(*o,i) for i,o in enumerate(obs)]
        old=base(*collate(obs,"cpu"))
        new=split(*collate(mixed,"cpu"))
        torch.testing.assert_close(old,new)
        self.assertTrue(torch.isneginf(new[0][1,1:]).all())
        logits,v=split(*collate(mixed[:1],"cpu"))
        (logits.sum()+v.sum()).backward()
        for heads in [split.actors,split.critics]:
            self.assertEqual(len({heads[k][0].weight.data_ptr() for k in ROLES}),3)
            self.assertIsNotNone(heads['combat'][0].weight.grad)
            self.assertIsNone(heads['route'][0].weight.grad)
            self.assertIsNone(heads['deck'][0].weight.grad)

    def test_real_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'pilot'
            main(['--run',str(run),'--hierarchical','--curriculum','--envs','2',
                  '--prefetch','0','--horizon','16','--epochs','1','--updates','1','--device','cpu'])
            main(['--resume',str(run/'latest.pt'),'--updates','1','--device','cpu'])
            s=load(run/'latest.pt')
            self.assertTrue(s['spec']['hierarchical'])
            self.assertEqual(s['update'],2)
            self.assertEqual(len(s['optimizer']['param_groups']),3)
            rows=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(sum(h['steps'] for m in rows for h in m['experts'].values()),s['steps'])
            self.assertGreaterEqual(s['next_seed'],4)

    def test_trace_labels_and_html(self):
        from spirelab.trace import label, render
        s=dict(hand=[dict(name="Hit")],enemies=[dict(name="Enemy")])
        a=dict(action="play_card",args=dict(card_index=0,target_index=0))
        self.assertIn("Enemy #1",label(s,a))
        page=render(dict(seed="</script><b>seed</b>",rows=[]))
        self.assertNotIn("</script><b>",page)
        self.assertNotIn("__REPORT__",page)

    def test_parallel_boundaries(self):
        # An invalid transition has zero TD residual and ends the trajectory,
        # even with a nonzero baseline. Other slots must still propagate.
        r=np.array([[0,0],[2,6],[100,8]],dtype=np.float32)
        v=np.array([[0,0],[2,0],[0,0]],dtype=np.float32)
        b=np.array([[2,0],[0,0],[0,0]],dtype=np.float32)
        end=np.array([[False,False],[True,False],[True,True]])
        role=np.array([[2,1],[1,0],[0,2]])
        adv,_=decision_gae(r,v,b,end,role,.5,.5)
        np.testing.assert_allclose(adv[0], [1.,5.])
