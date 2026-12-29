"""Masked entity Transformer and clipped PPO. No pretraining or teacher policy."""
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .features import BUCKETS, NUM, WIDTH, encode
from .hierarchy import ROLES, role_id


def observe(state, actions, hierarchical):
    tokens = encode(state, actions)
    return (*tokens, role_id(state)) if hierarchical else tokens


def collate(obs, device):
    length = max(len(item[0]) for item in obs)
    batch = np.zeros((len(obs),length,WIDTH),np.float32)
    counts = []
    for i,item in enumerate(obs):
        x,n = item[:2]
        batch[i,:len(x)] = x
        counts.append(n)
    data = (torch.from_numpy(batch).to(device), torch.tensor(counts,device=device), max(counts))
    if len(obs[0]) == 3:
        return (*data, torch.tensor([item[2] for item in obs],device=device))
    return data


class Policy(nn.Module):
    def __init__(self, width=96, layers=3, heads=4, hierarchical=False):
        super().__init__()
        self.hierarchical = hierarchical
        self.embed = nn.Embedding(BUCKETS,width,padding_idx=0)
        nn.init.normal_(self.embed.weight, std=.08)
        with torch.no_grad():
            self.embed.weight[0].zero_()
        self.numbers = nn.Linear(NUM,width)
        self.pre = nn.LayerNorm(width)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width,heads,3*width,dropout=0.,
                activation="gelu",batch_first=True,norm_first=True)
            for _ in range(layers)])
        self.post = nn.LayerNorm(width)
        self.actor = nn.Sequential(nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        self.critic = nn.Sequential(nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        nn.init.orthogonal_(self.actor[-1].weight,gain=.01)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.zeros_(self.critic[-1].bias)
        if hierarchical:
            import copy
            self.actors = nn.ModuleDict({k:copy.deepcopy(self.actor) for k in ROLES})
            self.critics = nn.ModuleDict({k:copy.deepcopy(self.critic) for k in ROLES})
            del self.actor, self.critic

    def import_single(self, params):
        """Copy the single policy into independent heads, validating every tensor."""
        if not self.hierarchical:
            raise ValueError("Requires hierarchical policy")
        expanded = {}
        for key,tensor in params.items():
            part,_,suffix = key.partition(".")
            if part in ("actor", "critic"):
                for name in ROLES:
                    expanded[f"{part}s.{name}.{suffix}"] = tensor
            else:
                expanded[key] = tensor
        self.load_state_dict(expanded)

    def forward(self, batch, counts, size, roles=None):
        ids = batch[:,:,:3].long()
        padding = ids[:,:,0].eq(0)
        x = self.pre(self.embed(ids).sum(dim=2) + self.numbers(batch[:,:,3:]))
        for block in self.blocks:
            x = block(x,src_key_padding_mask=padding)
        x = self.post(x)
        if self.hierarchical:
            if roles is None or not torch.all((roles>=0)&(roles<len(ROLES))):
                raise ValueError("Invalid or missing decision roles")
            logits, v = x.new_zeros(len(x),size), x.new_zeros(len(x))
            for j,name in enumerate(ROLES):
                chosen = (roles==j).nonzero(as_tuple=True)[0]
                if len(chosen):
                    subset=x.index_select(0,chosen)
                    logits[chosen] = self.actors[name](subset[:,1:1+size]).squeeze(-1)
                    v[chosen] = self.critics[name](subset[:,0]).squeeze(-1)
        else:
            logits = self.actor(x[:,1:1+size]).squeeze(-1)
            v = self.critic(x[:,0]).squeeze(-1)
        valid = torch.arange(size,device=x.device)[None,:] < counts[:,None]
        return logits.masked_fill(~valid,-torch.inf), v


@torch.no_grad()
def act(model, obs, device, greedy=False):
    logits, value = model(*collate(obs,device))
    dist = Categorical(logits=logits)
    choices = logits.argmax(-1) if greedy else dist.sample()
    return choices.tolist(), dist.log_prob(choices).cpu().numpy(), value.cpu().numpy()


def gae(rewards, values, bootstrap, boundaries, gamma=.995, lam=.95):
    """[time, slot]. bootstrap is zero for terminal, V(final_obs) for truncation."""
    advantage = np.empty_like(values)
    tail = np.zeros_like(values[0])
    for i in reversed(range(len(values))):
        delta = rewards[i] + gamma*bootstrap[i] - values[i]
        tail = delta + gamma*lam*(~boundaries[i])*tail
        advantage[i] = tail
    return advantage, advantage + values


def shaped_reward(s, nxt, outcome):
    """A0 starter objective. CLI --sparse uses only the engine outcome."""
    a, b = s["context"], nxt["context"]
    progress = (.45 if b["act"] > a["act"] else
                .08 if b["floor"] > a["floor"] else 0.)
    hp = (nxt["player"]["hp"] - s["player"]["hp"])/100
    return 2.*outcome + progress + hp


def update(model, optimizer, data, cfg, device):
    observations, picks, old_logp, old_v, advantages, returns = data
    adv = (advantages - advantages.mean())/(advantages.std()+1e-8)
    weights = torch.ones(len(observations),device=device)
    heads = {}
    if model.hierarchical:
        roles = np.asarray([o[2] for o in observations])
        choices = np.asarray([o[1]>1 for o in observations])
        for i, name in enumerate(ROLES):
            mask = roles==i
            n=int(mask.sum())
            heads[name]=dict(steps=n, choices=int((mask & choices).sum()),
                             mean_return=float(returns[mask].mean()) if n else None)
            if n:
                weights[torch.as_tensor(mask,device=device)] = min(3., math.sqrt(len(roles)/n))
            if n>=8:
                a=advantages[mask]
                adv[mask]=(a-a.mean())/(a.std()+1e-8)
        weights /= weights.mean()
    actions, prev, targets, advantages = [
        torch.as_tensor(x,device=device) for x in (picks, old_logp, returns, adv)]
    stats = []
    model.train()
    for epoch in range(cfg.epochs):
        order = torch.randperm(len(observations))
        for idx in order.split(cfg.minibatch):
            ids = idx.to(device)
            batch = collate([observations[i] for i in idx.tolist()],device)
            logits, v = model(*batch)
            dist = Categorical(logits=logits)
            lp = dist.log_prob(actions[ids])
            diff = lp-prev[ids]
            ratio = diff.exp()
            clipped = torch.clamp(ratio,1-cfg.clip,1+cfg.clip)
            w = weights[ids]
            pg = -(w*torch.minimum(ratio*advantages[ids],clipped*advantages[ids])).mean()
            vf = .5*(w*(v-targets[ids]).square()).mean()
            entropy = (w*dist.entropy()).mean()
            kl = (ratio-1-diff).mean()
            if not torch.isfinite(kl):
                raise FloatingPointError("Non-finite PPO update")
            if cfg.target_kl and kl.item()>cfg.target_kl and stats:
                break
            loss = pg + cfg.vf_coef*vf - cfg.ent_coef*entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
            stats.append([x.detach().item() for x in (pg,vf,entropy,kl,norm)])
        else:
            continue
        break
    means = np.mean(stats,axis=0)
    result = dict(zip(("policy_loss","value_loss","entropy","approx_kl","grad_norm"),
                      map(float,means)))
    result.update(optimizer_steps=len(stats), mean_value=float(old_v.mean()))
    if heads:
        result["experts"]=heads
    return result
