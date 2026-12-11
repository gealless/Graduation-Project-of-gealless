"""Masked PPO candidate selection and a matched receding-horizon optimizer."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from src.queue_control import QueueControl


class RoutingPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(10,32),nn.Tanh(),nn.Linear(32,1))
        self.critic = nn.Sequential(nn.Linear(10,32),nn.Tanh(),nn.Linear(32,1))

    def distribution(self, features):
        return Categorical(logits=self.actor(features).squeeze(-1))

    def update(self, decisions, records, trace):
        by_task = records.set_index('task_id')
        by_minute = trace.set_index(['site','time_s'])
        samples = []
        for identity, features, index, old in decisions:
            if len(features)<2:
                continue
            task = by_task.loc[identity]
            minute = int(task.start_s//60)*60
            state = by_minute.loc[(int(task.site),minute)]
            reward = (2.*float(task.status=='on_time')-1.
                      -4.*state.shortfall_kw-8.*max(0.,state.temperature_c-27.)
                      -.25*state.grid_kw-2.*task.kwh)
            samples.append((features,index,old,reward))
        if not samples:
            return 0
        features = nn.utils.rnn.pad_sequence([s[0] for s in samples],batch_first=True)
        mask = torch.arange(features.shape[1])[None,:]<torch.tensor([len(s[0]) for s in samples])[:,None]
        actions = torch.tensor([s[1] for s in samples])
        old = torch.tensor([s[2] for s in samples])
        returns = torch.tensor([s[3] for s in samples],dtype=torch.float32)
        with torch.no_grad():
            value = self.critic(features).squeeze(-1).masked_fill(~mask,0).sum(1)/mask.sum(1)
            advantage = returns-value
            advantage = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-6)
        optimizer = torch.optim.Adam(self.parameters(),lr=.003)
        for _ in range(4):
            logits = self.actor(features).squeeze(-1).masked_fill(~mask,-torch.inf)
            dist = Categorical(logits=logits)
            ratio = (dist.log_prob(actions)-old).exp()
            value = self.critic(features).squeeze(-1).masked_fill(~mask,0).sum(1)/mask.sum(1)
            loss = (-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
                    +.5*(value-returns).square().mean()-.01*dist.entropy().mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return len(samples)


class PolicyControl(QueueControl):
    """The LP and PPO receive the same causally screened candidate set."""
    def __init__(self,*args,policy=None,training=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.policy,self.training = policy,training
        self.decisions = []

    def select_candidate(self,task,now,ordered,view):
        if not self.joint or now>=self.control_end:
            return ordered[0]
        feasible,features,energies = [],[],[]
        for candidate in ordered:
            if not self.allow_start(task,now,candidate,view):
                continue
            score,site,parts,slots,duration = candidate
            feasible.append(candidate)
            energies.append(self.last_projected_energy)
            features.append([site/2,parts-1,slots/2,duration/120,float(score[0]),float(task.batch),
                             (self.temperature[site]-24)/3,self.soc[site]/2,
                             min(1.,len(view[2])/4),self.last_projected_energy/15])
        if not feasible:
            return None
        if self.method=='mpc':
            index = min(range(len(feasible)),key=lambda i:(feasible[i][0][0],energies[i],feasible[i][0]))
        elif self.method=='ppo':
            inputs = torch.tensor(features,dtype=torch.float32)
            # Both policies first honor the same estimated deadline class.
            allowed = [i for i,candidate in enumerate(feasible)
                       if candidate[0][0]==feasible[0][0][0]]
            inputs = inputs[allowed]
            with torch.no_grad():
                distribution = self.policy.distribution(inputs)
                action = distribution.sample() if self.training else distribution.logits.argmax()
            index = allowed[int(action)]
            if self.training:
                self.decisions.append((task.task_id,inputs,int(action),float(distribution.log_prob(action))))
        else:
            index = 0
        self.candidates.append(dict(task_id=task.task_id,time_s=now,action='execute',site=feasible[index][1],
            feasible=True,reason=self.method,blocking_task='',solve_s=0.,solver_status=0,projected_gap_kw=0.))
        return feasible[index]
