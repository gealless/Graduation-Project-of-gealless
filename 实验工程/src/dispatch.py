import heapq
import hashlib
import json
import os
import subprocess
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Categorical

def joined_arrivals(root):
    request_path=root/'data/raw/gentd.csv'
    batch_path=root/'data/derived/ali_join_pilot_5000.csv'
    requests=pd.read_csv(request_path)
    batches=pd.read_csv(batch_path)
    timestamps=pd.to_datetime(requests.gmt_create,errors='coerce')
    infer=requests.loc[timestamps.notna() & requests.predict_status.eq('SUCCEED')
                       & requests.exec_time_seconds.gt(0)].copy()
    infer['arrival']=(timestamps.loc[infer.index]-timestamps.loc[infer.index].min()).dt.total_seconds()
    eligible=batches[batches.total_requested_gpu.gt(0)&batches.total_requested_gpu.le(2)
                     & batches.observed_runtime_s.between(20,900)].sort_values(
                         ['job_submit_s','task_start_s','job_name','task_name'])
    selected=eligible.drop_duplicates('job_name')
    events={day:[] for day in range(23)}
    for row in infer.itertuples():
        day=int(row.arrival//86400)
        if day in events:
            events[day].append((row.arrival,row.exec_time_seconds,1,
                                max(1,int(row.num_images_per_prompt)),False,f'infer:{row.Index}'))
    for row in selected.itertuples():
        arrival=row.job_submit_s-selected.job_submit_s.min()
        day=int(arrival//86400)
        if day in events:
            events[day].append((arrival,row.observed_runtime_s,int(np.ceil(row.total_requested_gpu)),
                                1,True,f'batch:{row.job_name}'))
    audit={'sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (request_path,batch_path)},
           'split_days':{'train':[0,14],'validation':[14,18],'test':[18,23]},
           'source_rows':{'inference':len(requests),'batch':len(batches)},
           'inference_success_with_duration':len(infer),'batch_eligible_rows':len(eligible),
           'batch_unique_eligible_jobs':len(selected),
           'counts_by_day':{day:{'batch':sum(e[4] for e in rows),
                                 'inference':sum(not e[4] for e in rows)} for day,rows in events.items()},
           'scenario':{'gpu_per_site':4,'sites':3,'batch_deadline_s':600,'inference_deadline_s':90,
                       'price_per_kwh':[.15,.21,.18],'carbon_kg_per_kwh':[.24,.12,.30]}}
    return events,audit


def run(root, output, seed, profile='smoke'):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if profile=='arrival-pilot':
        events,audit=joined_arrivals(root)
    else:
        requests=pd.read_csv(root/'data/raw/gentd.csv').sort_values('gmt_create')
        requests=requests[requests.exec_time_seconds.gt(0)]
        ali=pd.read_csv(root/'data/raw/ali_subset.csv')
        ali=ali[(ali.num_gpu>0)&(ali.num_gpu<=2)&ali.duration.between(20,900)].sort_values('submit_time')
    policy=nn.Sequential(nn.Linear(13,32),nn.Tanh(),nn.Linear(32,7))
    optimizer=torch.optim.Adam(policy.parameters(),lr=.002)
    costs=np.array([.15,.21,.18])
    carbon=np.array([.24,.12,.30])
    def smoke_tasks(block):
        r=requests.iloc[block*160:(block+1)*160]
        b=ali.iloc[block*24:(block+1)*24]
        seconds=(pd.to_datetime(r.gmt_create)-pd.to_datetime(r.gmt_create.iloc[0])).dt.total_seconds()
        end=max(seconds.max(),1)
        tasks=[(float(t),d,1,max(1,int(n or 1)),False) for t,d,n in zip(seconds,r.exec_time_seconds,r.num_images_per_prompt.fillna(1))]
        span=max(1,b.submit_time.max()-b.submit_time.min())
        tasks += [(float(t-b.submit_time.min())/span*end,d,int(np.ceil(g)),1,True) for t,d,g in zip(b.submit_time,b.duration,b.num_gpu)]
        return [(*task,f'smoke:{block}:{index}') for index,task in enumerate(tasks)]

    def episode(block,model,learn=False,active=None):
        tasks=events[block] if profile=='arrival-pilot' else smoke_tasks(block)
        if active is None:
            active=[[],[],[]]
        logs=[]
        rollout=[]
        for arrival,duration,gpus,images,batch,task_id in sorted(tasks,key=lambda task:(task[0],task[-1])):
            free=[]
            for queue in active:
                while queue and queue[0][0]<=arrival:
                    heapq.heappop(queue)
                free.append(4-sum(n for _,n in queue))
            estimate=180 if batch else 35
            deadline=600 if batch else 90
            obs=torch.tensor([*np.array(free)/4,*costs,*carbon,estimate/180,gpus/4,min(images,8)/8,int(batch)],dtype=torch.float32)
            valid=torch.tensor([free[s]>=gpus*k and (k==1 or (not batch and images>=2 and images%2==0)) for s in range(3) for k in (1,2)]+[True])
            if model=='ppo':
                dist=Categorical(logits=policy(obs).masked_fill(~valid,-torch.inf))
                action=dist.sample() if learn else dist.probs.argmax()
                index=int(action)
            else:
                choices=[i for i in range(6) if valid[i] and (model!='no_split' or i%2==0)]
                index=min(choices,key=lambda i:(costs[i//2]+carbon[i//2])*(estimate/(1+.55*(i%2))+2*(i%2))) if choices else 6
            site,kwh,late,finish=-1,0.,False,None
            if index<6:
                site,k=index//2,index%2+1
                elapsed=duration/(1+.55*(k-1))+2*(k-1)
                finish=arrival+elapsed
                heapq.heappush(active[site],(finish,gpus*k))
                kwh=(.24*gpus*k+.08)*elapsed/3600
                late=elapsed>deadline
            reward=-float(index==6)-float(late)-10*kwh*(costs[site]+carbon[site]) if site>=0 else -1.
            if learn:
                rollout.append((obs,valid,index,dist.log_prob(action).detach(),reward))
            logs.append(dict(method=model,block=block,task_id=task_id,arrival_s=arrival,finish_s=finish,site=site,split=(index%2+1 if site>=0 else 0),batch=batch,
                rejected=index==6,late=late,kwh=kwh,cost=(kwh*costs[site] if site>=0 else 0),carbon_kg=(kwh*carbon[site] if site>=0 else 0)))
        if rollout:
            obs,mask,actions,old,rewards=zip(*rollout)
            returns=[]
            value=0.
            for reward in reversed(rewards):
                value=reward+.95*value
                returns.append(value)
            adv=torch.tensor(returns[::-1])
            adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
            for _ in range(4):
                dist=Categorical(logits=policy(torch.stack(obs)).masked_fill(~torch.stack(mask),-torch.inf))
                ratio=(dist.log_prob(torch.tensor(actions))-torch.stack(old)).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()-.01*dist.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return logs
    started=perf_counter()
    active=[[],[],[]] if profile=='arrival-pilot' else None
    for i in range(14 if profile=='arrival-pilot' else 12):
        episode(i,'ppo',True,active)
    methods=('no_split','greedy','ppo')
    if profile=='arrival-pilot':
        audit['training_seconds']=perf_counter()-started
        try:
            import psutil
            audit['peak_working_set_bytes']=getattr(psutil.Process().memory_info(),'peak_wset',None)
        except ImportError:
            audit['peak_working_set_bytes']=None
        if audit['peak_working_set_bytes'] is None and os.name=='nt':
            result=subprocess.run(
                ['powershell.exe','-NoProfile','-NonInteractive','-Command',
                 f'(Get-Process -Id {os.getpid()}).PeakWorkingSet64'],
                capture_output=True,text=True,check=False)
            if result.returncode==0 and result.stdout.strip().isdigit():
                audit['peak_working_set_bytes']=int(result.stdout.strip())
        for name,days in [('validation',range(14,18)),('test',range(18,23))]:
            rows=[]
            for method in methods:
                active=[[],[],[]]
                for day in days:
                    rows.extend(episode(day,method,active=active))
            frame=pd.DataFrame(rows)
            keys=['block','task_id','arrival_s']
            reference=frame[frame.method.eq(methods[0])][keys].reset_index(drop=True)
            assert not reference.task_id.duplicated().any()
            assert not (frame.rejected & frame.late).any()
            for method in methods[1:]:
                assert frame[frame.method.eq(method)][keys].reset_index(drop=True).equals(reference)
            frame.to_csv(output/('dispatch.csv' if name=='test' else 'dispatch_validation.csv'),index=False)
        (output/'arrival_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    else:
        rows=[row for i in (12,13,14) for method in methods for row in episode(i,method)]
        pd.DataFrame(rows).to_csv(output/'dispatch.csv',index=False)
    torch.save(policy.state_dict(),output/'dispatch.pt')
