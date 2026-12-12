"""Frozen cross-trace development comparison for Chapter 5."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from queue_control_pilot import experiment, summarize
from src.dispatch import joined_arrivals
from src.flexibility import DAY, Task, fit_estimates
from src.policy_control import PolicyControl, RoutingPolicy

SEEDS = (11,21,31,41,51)
WINDOWS = ((6,2,23,30),(7,20,24,60))
ALLOWANCE_KW = .10
SERVICE_TOLERANCE = .02


def workload(input_path, batch_path, window_specs=WINDOWS):
    infer = pd.read_csv(input_path)
    batch = pd.read_csv(batch_path)
    eligible = batch[batch.total_requested_gpu.gt(0)&batch.total_requested_gpu.le(2)
                     &batch.observed_runtime_s.between(20,900)]
    selected = eligible.sort_values(['job_submit_s','task_start_s','job_name','task_name']).drop_duplicates('job_name')
    anchor = selected.job_submit_s.min()
    windows = {}
    for day,hour,batch_day,response in window_specs:
        duration = (response+240)*60
        start = day*DAY+hour*3600
        batch_start = anchor+batch_day*DAY+hour*3600
        rows = infer[infer.Timestamp.between(start,start+duration,inclusive='left')&
                     infer['Response tokens'].gt(0)]
        requests = [Task(row['Timestamp']-start,
                         max(1.,2+row['Request tokens']/500+row['Response tokens']/25),
                         1,1,False,f'burst:{index}') for index,row in rows.iterrows()]
        rows = selected[selected.job_submit_s.between(batch_start,batch_start+duration,inclusive='left')]
        jobs = [Task(row.job_submit_s-batch_start,row.observed_runtime_s,
                     int(np.ceil(row.total_requested_gpu)),1,True,f'batch:{row.job_name}')
                for row in rows.itertuples()]
        windows[f'd{day}_r{response}'] = (response,[*requests,*jobs])
    return windows


def run_case(tasks,estimates,method,response,scenario='warm',**options):
    result = experiment(tasks,estimates,0,method,scenario,controller_type=PolicyControl,
                        controller_options=dict(no_export=True,candidate_allowance_kw=ALLOWANCE_KW,**options),
                        response=response)
    assert result[2].grid_kw.min()>=-1e-8
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--burst',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    burst = args.burst or next((root/'upstream/PPO0509').rglob('BurstGPT_1.csv'))
    batch = root/'data/derived/ali_join_pilot_5000.csv'
    output = args.output or root/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-heldout-control')
    output.mkdir(parents=True,exist_ok=False)
    events,audit = joined_arrivals(root)
    estimates = fit_estimates([Task(*row) for day in range(14) for row in events[day]])
    test = workload(burst,batch)
    training = []
    for day in (3,8):
        candidates = [Task(*row) for row in events[day]]
        starts = range(day*DAY,(day+1)*DAY-40*60+1,300)
        start = max(starts,key=lambda t:sum(t<=job.submit<t+1800 for job in candidates))
        training.append([Task(job.submit-start,job.observed_s,job.gpus,job.images,job.batch,job.task_id)
                         for job in candidates if start<=job.submit<start+1800])
    manifest = dict(windows=WINDOWS,test_arrivals={k:len(v[1]) for k,v in test.items()},seeds=SEEDS,
        training_days=[3,8],training_episode_arrivals=list(map(len,training)),
        inference_runtime='2 s + input tokens/500 + output tokens/25; simulation proxy',
        inference_gpu_slots=1,burst_sha256=hashlib.sha256(burst.read_bytes()).hexdigest(),
        batch_sha256=hashlib.sha256(batch.read_bytes()).hexdigest(),training_source=audit,
        no_export=True,candidate_response_allowance_kw=ALLOWANCE_KW,service_tolerance=SERVICE_TOLERANCE,
        service_rule='Both class on-time rates at most two percentage points below local for the same window',
        recovery_minutes=240,followup_minutes=30,
        source_sha256={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__).resolve(),root/'src/policy_control.py',root/'src/queue_control.py',
                         root/'src/flexibility.py',root/'queue_control_pilot.py']})
    (output/'protocol.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    torch.set_num_threads(2)
    models = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        policy = RoutingPolicy()
        updates = []
        for tasks in training:
            records,_,trace,control = experiment(tasks,estimates,0,'ppo','warm',
                controller_type=PolicyControl,controller_options=dict(policy=policy,training=True,no_export=True,
                candidate_allowance_kw=ALLOWANCE_KW),response=30,recovery=30)
            updates.append(policy.update(control.decisions,records,trace))
        assert sum(updates)>0
        torch.save(policy.state_dict(),output/f'ppo_{seed}.pt')
        models[seed] = policy.eval()
        print(f'trained {seed}: {updates}',flush=True)
    rows = []
    for window,(response,tasks) in test.items():
        reference = {task.task_id:task.submit for task in tasks}
        methods = [(name,None) for name in ('local','joint','mpc')]+[('ppo',seed) for seed in SEEDS]
        for method,seed in methods:
            records,obligations,trace,controller = run_case(
                tasks,estimates,method,response,policy=models.get(seed))
            assert records.set_index('task_id').submit_s.to_dict()==reference
            folder = output/f'{window}_{method}{"" if seed is None else f"_{seed}"}'
            folder.mkdir()
            records.to_csv(folder/'tasks.csv',index=False)
            trace.to_csv(folder/'control.csv',index=False)
            obligations.to_csv(folder/'obligations.csv',index=False)
            pd.DataFrame(controller.candidates).to_csv(folder/'candidates.csv',index=False)
            rows.append(dict(window=window,response_minutes=response,method=method,seed=seed,
                             export_kwh=-trace.grid_kw.clip(upper=0).sum()/60,
                             **summarize(records,trace,controller)))
            pd.DataFrame(rows).to_csv(output/'summary.csv',index=False)
            print(folder.name,flush=True)
    result = pd.DataFrame(rows)
    for kind in ('inference','batch'):
        result[f'{kind}_rate'] = result[f'{kind}_on_time']/result[f'{kind}_arrivals']
    reference = result[result.method.eq('local')].set_index('window')
    for key in ('inference_rate','batch_rate','response_shortfall_kwh','recovery_peak_kw','energy_kwh'):
        result[f'delta_{key}'] = result[key]-result.window.map(reference[key])
    result['service_pass'] = ((result.delta_inference_rate>=-SERVICE_TOLERANCE-1e-12)&
                              (result.delta_batch_rate>=-SERVICE_TOLERANCE-1e-12))
    result.to_csv(output/'paired.csv',index=False)
    print(output)


if __name__=='__main__':
    main()
