"""Batched decisions across independent V2 Env processes with bounded reset prefetch."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from ..env import Env, HostError
from ..actions import candidates
from .hierarchy import decision_gae, ROLES
from .curriculum import Curriculum
from .practice import bonus
from .ppo import act, collate, shaped_reward, gae, observe


class Collector:
    def __init__(self, cfg, next_seed=0, curriculum=None, practice=None):
        self.practice = practice
        self.cfg, self.next_seed = cfg, next_seed
        self.hierarchical = getattr(cfg, "hierarchical", False)
        self.counts = [dict.fromkeys(ROLES,0) for _ in range(cfg.envs)]
        self.course = curriculum
        self.stages = [curriculum.stage if curriculum else 0] * cfg.envs
        self.pool = ThreadPoolExecutor(max_workers=cfg.envs+cfg.prefetch)
        self.waiting = deque()
        self.envs = []
        self.scores = [0.]*cfg.envs
        self.battles = [[] for _ in range(cfg.envs)]
        self.fight = [None]*cfg.envs
        self.history = [[] for _ in range(cfg.envs)]

    def track(self, j, old, new, terminal):
        """Keep one accumulator across in-combat card-selection prompts."""
        if old['decision']=='combat_play' and self.fight[j] is None:
            c=old['context']
            self.fight[j]=dict(act=c['act'],floor=c['floor'],room=c['room_type'],
                enemy=' / '.join(x.get('name','?') for x in old.get('enemies',[])),
                loss=0,rounds=0)
        f=self.fight[j]
        if not f:
            return
        f['loss']+=max(0,old['player']['hp']-new['player']['hp'])
        f['rounds']=max(f['rounds'],old.get('round') or 0)
        if terminal or new['decision'] in ('card_reward','map_select','rest_site','event_choice','shop'):
            self.battles[j].append(f)
            self.fight[j]=None

    def _schedule(self):
        version = 7 if getattr(self.cfg,"endgame",False) else 6 if self.practice else 5 if self.hierarchical else 4 if self.course else 3
        seed = f"V{version}T{self.cfg.seed}X{self.next_seed}"
        self.next_seed += 1
        env = Env(self.cfg.character,self.cfg.ascension,max_steps=self.cfg.limit,
                  timeout=self.cfg.timeout)
        if self.practice:
            item = self.practice.choose(self.next_seed-1)
            job = self.pool.submit(self.practice.reset,env,seed,item)
        else:
            job = self.pool.submit(env.reset,seed)
        self.waiting.append((env,job))

    def _take(self):
        if not self.waiting:
            self._schedule()
        env, job = self.waiting.popleft()
        try:
            result = job.result()
            if self.practice and result:
                self.practice.errors.append(result)
                self.practice.items[:] = [x for x in self.practice.items if x["key"]!=result["key"]]
        except BaseException:
            env.close()
            raise
        return env

    def __enter__(self):
        try:
            for _ in range(self.cfg.envs+self.cfg.prefetch):
                self._schedule()
            for _ in range(self.cfg.envs):
                self.envs.append(self._take())
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
        for env in self.envs+[x[0] for x in self.waiting]:
            env.close()

    def __exit__(self,*exc):
        self.close()

    def obs(self):
        return [observe(e.state,e.actions,self.hierarchical) for e in self.envs]

    @torch.no_grad()
    def sample(self, model, device):
        cfg = self.cfg
        audit=getattr(cfg,"endgame",False)
        if audit:
            from ..trace import label
        model.eval()
        shape = (cfg.horizon,cfg.envs)
        rewards, values, logps = (np.zeros(shape,np.float32) for _ in range(3))
        ends, valid = np.zeros(shape,bool), np.ones(shape,bool)
        actions = np.zeros(shape,np.int64)
        observations, completed, failures, truncations = [], [], [], []
        self.drill_steps = self.act2_steps = self.act3_steps = 0
        for t in range(cfg.horizon):
            batch = self.obs()
            observations.extend(batch)
            picks, logps[t], values[t] = act(model,batch,device)
            actions[t] = picks
            before = [e.state for e in self.envs]
            jobs = [self.pool.submit(e.step,i) for e,i in zip(self.envs,picks)]
            replace = []
            for j,job in enumerate(jobs):
                env = self.envs[j]
                try:
                    nxt, r, terminal, limit, info = job.result()
                    if self.practice and not (terminal or limit):
                        self.practice.capture(env)
                except HostError as err:
                    # Cut this trajectory, bootstrap the preceding valid transition at
                    # its own successor and exclude the failed action from PPO.
                    valid[t,j] = False
                    ends[t,j] = True
                    failures.append(dict(seed=env.seed,step=env.steps,message=str(err)[:450]))
                    replace.append(j)
                    continue
                rewards[t,j] = r if cfg.sparse else shaped_reward(before[j],nxt,r)
                if audit and env.start_floor is None:
                    s=before[j]
                    ctx=s["context"]
                    self.history[j].append(dict(step=env.steps,act=ctx["act"],floor=ctx["floor"],
                        room=ctx.get("room_type"),turn=s.get("round"),hp=s["player"]["hp"],
                        after=nxt["player"]["hp"],energy=s.get("energy"),block=s["player"].get("block",0),
                        role=ROLES[batch[j][2]],action=info["action"],text=label(s,info["action"]),
                        enemies=[[e.get("name","?"),e["hp"]] for e in s.get("enemies") or []]))
                if self.hierarchical:
                    self.counts[j][ROLES[batch[j][2]]] += 1
                if self.course:
                    rewards[t,j] += Curriculum.bonus(self.stages[j], before[j]["context"]["act"],
                        nxt["context"]["act"], terminal and nxt.get("victory"))
                prior_fights = len(self.battles[j])
                self.track(j,before[j],nxt,terminal)
                if self.practice:
                    self.drill_steps += int(env.start_floor is not None)
                    self.act2_steps += int(before[j]["context"]["act"]==2)
                    self.act3_steps += int(before[j]["context"]["act"]==3)
                    if self.practice.endgame and terminal and nxt.get("victory"):
                        rewards[t,j] += 3.
                    elite = (not terminal and len(self.battles[j])>prior_fights
                             and self.battles[j][-1]["room"]=="Elite")
                    rewards[t,j] += bonus(before[j],nxt,elite)
                self.scores[j] += float(rewards[t,j])
                if not (terminal or limit):
                    continue
                ends[t,j] = True
                if limit:
                    truncations.append((t,j,observe(nxt,candidates(nxt),self.hierarchical)))
                ctx = nxt["context"]
                completed.append(dict(seed=env.seed,steps=info["steps"],act=ctx["act"],
                    floor=ctx["floor"],hp=nxt["player"]["hp"],truncated=limit,
                    win=nxt.get("victory") if terminal else None,score=self.scores[j],
                    fights=self.battles[j]))
                if self.hierarchical:
                    completed[-1]["experts"] = self.counts[j]
                if audit and terminal and nxt.get("victory") and env.start_floor is None:
                    completed[-1]["decisions"]=self.history[j]
                if self.course:
                    completed[-1]["stage"] = self.stages[j]
                    if self.practice and env.start_floor is not None:
                        completed[-1]["start_floor"] = env.start_floor
                        completed[-1]["start_act"] = env.start_act
                    else:
                        self.course.observe(completed[-1])
                replace.append(j)
            if len(failures)>max(3,cfg.envs):
                raise HostError(f"excessive invalid transitions: {failures[-1]}")
            for j in replace:
                self.envs[j].close()
                self._schedule()
            for j in replace:
                self.envs[j] = self._take()
                if self.course:
                    self.stages[j] = self.course.stage
                self.scores[j] = 0.
                self.counts[j] = dict.fromkeys(ROLES,0)
                self.history[j]=[]
                self.battles[j]=[]
                self.fight[j]=None

        bootstrap = np.empty_like(values)
        bootstrap[:-1] = values[1:]
        bootstrap[-1] = model(*collate(self.obs(),device))[1].cpu().numpy()
        bootstrap[ends] = 0.
        for t,j,obs in truncations:
            bootstrap[t,j] = model(*collate([obs],device))[1].item()
        # Invalid steps must have zero TD residual, also when the critic is nonzero.
        rewards[~valid] = values[~valid]
        if self.hierarchical:
            roles = np.asarray([o[2] for o in observations]).reshape(shape)
            adv, returns = decision_gae(rewards,values,bootstrap,ends,roles,cfg.gamma,cfg.lam)
        else:
            adv, returns = gae(rewards,values,bootstrap,ends,cfg.gamma,cfg.lam)
        if not valid.any():
            raise HostError("rollout contains no valid actions")
        samples = [obs for obs,keep in zip(observations,valid.flat) if keep]
        data = (samples,actions[valid],logps[valid],values[valid],adv[valid],returns[valid])
        return data, completed, failures, float(rewards[valid].mean())
