import unittest
import importlib.util

from spirelab import Env, baseline

AVAILABLE = importlib.util.find_spec("torch") and importlib.util.find_spec("numpy")
if AVAILABLE:
    import numpy as np
    import torch
    from spirelab.rl.features import encode, token
    from spirelab.rl.ppo import Policy, act, collate, gae, update
    from spirelab.train import parser


class EventRegression(unittest.TestCase):
    def test_dense_vegetation_heal_then_fight(self):
        # Recorded candidate indices, game build cc1f9462. Reproduce the real
        # transition without constructing an artificial event or editing HP.
        prefix = (0,1,4,3,3,4,2,0,0,2,1,1,0,4,0,1,0,0,0,0,0,3,1,0,0,4,2,0,0,1,1,2,
                  3,2,1,0,1,1,0,3,0,6,0,1,2,0,1,0,1,0,3,2,1,0,1,1,0,0,0,1,0,0,4,3,
                  0,1,8,0,0)
        with Env() as e:
            s=e.reset("V3T73X123")
            for i in prefix:
                s,*_=e.step(i)
            self.assertEqual(s["options"][1]["text_key"],"DENSE_VEGETATION.pages.INITIAL.options.REST")
            expected=min(s["player"]["max_hp"],s["player"]["hp"]+s["options"][1]["vars"]["Heal"])
            s,*_=e.step(1)
            self.assertEqual(s["player"]["hp"],expected)
            s,*_=e.step(0)
            self.assertEqual(s["decision"],"combat_play")

    def test_join_forces_uses_real_gold(self):
        with Env() as e:
            s = e.reset("V3T73X44")
            for i in range(60):
                if any("JOIN_FORCES" in opt.get("text_key","") for opt in s.get("options",[])):
                    before = s["player"]["gold"]
                    gold = s["options"][1]["vars"]["JoinForcesGold"]
                    s, _, _, _, _ = e.step(1)
                    self.assertEqual(s["player"]["gold"],before+gold)
                    self.assertEqual(s["decision"],"map_select")
                    return
                k = baseline(s,e.actions)
                if s["decision"] == "map_select":
                    k = next((i for i,x in enumerate(s["choices"]) if x["col"]==5),k)
                s, _, _, _, _ = e.step(k)
            self.fail("regression seed did not reach Jungle Maze Adventure")


@unittest.skipUnless(AVAILABLE,"Install optional V3 training dependencies")
class PPO(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(2)
        self.model = Policy(width=32,layers=1,heads=4)
        self.obs = [(np.asarray([token("state"), token("a"), token("b"),
                                token("unit")],np.float32),2),
                    (np.asarray([token("state"),token("a")],np.float32),1)]

    def test_mask_padding_and_permutation(self):
        self.model.eval()
        batch = collate(self.obs,"cpu")
        logits,val = self.model(*batch)
        self.assertTrue(torch.isneginf(logits[1,1]))
        self.assertEqual(logits.softmax(-1)[1,1].item(),0.)
        alone, single_val = self.model(*collate(self.obs[1:],"cpu"))
        torch.testing.assert_close(val[1:],single_val)
        torch.testing.assert_close(logits[1:,:1],alone)
        swap = self.obs[0][0][[0,2,1,3]]
        perm,val2 = self.model(*collate([(swap,2)],"cpu"))
        torch.testing.assert_close(logits[:1].flip(1),perm)
        torch.testing.assert_close(val[:1],val2)

    def test_gae_terminal_and_truncation(self):
        r=np.asarray([[1.],[2.],[3.]],np.float32)
        v=np.asarray([[4.],[5.],[6.]],np.float32)
        bootstrap=np.asarray([[5.],[0.],[8.]],np.float32)
        boundaries=np.asarray([[False],[True],[True]])
        adv,returns=gae(r,v,bootstrap,boundaries,gamma=.5,lam=1.)
        np.testing.assert_allclose(returns[:,0],[2.,2.,7.])
        np.testing.assert_allclose(adv[:,0],[-2.,-3.,1.])

    def test_optimizer_changes_policy_and_value(self):
        self.model.eval()
        picks,lp,v = act(self.model,self.obs,"cpu")
        self.assertEqual(picks[1],0)
        cfg=parser().parse_args(["--epochs","1"])
        opt=torch.optim.AdamW(self.model.parameters(),lr=cfg.lr)
        adv=np.asarray([1.,-.25],np.float32)
        heads=[self.model.actor[-1],self.model.critic[-1]]
        start=[h.weight.detach().clone() for h in heads]
        stats=update(self.model,opt,(self.obs,np.asarray(picks),lp,v,adv,adv+v),cfg,"cpu")
        self.assertTrue(all(np.isfinite(x) for x in stats.values()))
        self.assertLess(stats["approx_kl"],1e-5)
        self.assertTrue(all(not torch.equal(h.weight,b) for h,b in zip(heads,start)))

    def test_real_observations(self):
        with Env() as e:
            state=e.reset("run_1")
            while e.actions:
                obs=encode(state,e.actions)
                self.assertEqual(len(e.actions),obs[1])
                self.assertTrue(np.isfinite(obs[0]).all())
                state,*_=e.step(baseline(state,e.actions))
            self.assertEqual(state["decision"],"game_over")

    def test_checkpoint_roundtrip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from spirelab.train import save, load
        from spirelab.rl.features import SCHEMA
        opt=torch.optim.AdamW(self.model.parameters())
        logits,v=self.model(*collate(self.obs,"cpu"))
        (v.sum()+logits[:,0].sum()).backward()
        opt.step()
        with TemporaryDirectory() as folder:
            path=Path(folder)/"latest.pt"
            save(path,dict(schema=SCHEMA,model=self.model.state_dict(),optimizer=opt.state_dict()))
            restored=load(path)
            new=Policy(width=32,layers=1,heads=4)
            new.load_state_dict(restored["model"])
            new_opt=torch.optim.AdamW(new.parameters())
            new_opt.load_state_dict(restored["optimizer"])
            self.assertTrue(len(new_opt.state)>0)
            torch.testing.assert_close(new(*collate(self.obs,"cpu")),
                                      self.model(*collate(self.obs,"cpu")))


if __name__=="__main__":
    unittest.main()
