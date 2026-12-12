"""Run paired development replays on three public-trace-driven stations."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.dispatch import joined_arrivals
from src.flexibility import CARBON, PRICE, DAY, Task, fit_estimates, power_and_accounting, replay
from src.queue_control import ETA, SOC_MIN, TEMP_LIMIT, TEMP_TARGET, QueueControl

METHODS = ('fixed_reserve','local','joint','no_recovery')
INITIAL = {'nominal':(24.,1.2,0.),'warm':(26.5,1.2,2.),'low_soc':(24.,.5,0.)}


def windows(events):
    tasks = sorted((Task(*row) for day in range(14,18) for row in events[day]),
                   key=lambda task:task.submit)
    times = np.array([task.submit for task in tasks])
    starts = np.arange(14*DAY,18*DAY-300*60+1,300)
    counts = np.searchsorted(times,starts+1800)-np.searchsorted(times,starts)
    batch_times = np.array([task.submit for task in tasks if task.batch])
    batch_counts = np.searchsorted(batch_times,starts+1800)-np.searchsorted(batch_times,starts)
    eligible = sorted((int(count),int(start)) for count,start,batch in zip(counts,starts,batch_counts)
                      if batch>0 and count>batch)
    _,dense = eligible[-1]
    ordinary = [row for row in eligible if abs(row[1]-dense)>=300*60]
    return tasks,{'ordinary':ordinary[(len(ordinary)-1)//2][1],'congested':dense}


def experiment(tasks, estimates, start, method, scenario, force=False, *,
               controller_type=QueueControl, controller_options=None, response=30, recovery=240,
               retry_committed=False, followup=30):
    end = start+(response+recovery+followup)*60
    capacity = (2,2,2)
    temperature,soc,mismatch = INITIAL[scenario]
    groups,classes = estimates
    def duration_estimate(task,parts):
        duration = groups.get(task.group,classes[task.batch])[1]
        return duration if parts==1 else duration/1.55+2
    control = controller_type(start,end,method,capacity,temperature,soc,mismatch,force,
                              response_minutes=response,recovery_minutes=recovery,
                              estimate_duration=duration_estimate,**(controller_options or {}))
    records,obligations = replay(tasks,estimates,start,end,True,True,1800,.55,2,
        capacity,inference_reserve=int(method=='fixed_reserve'),
        admission_check=method=='local',controller=control,retry_committed=retry_committed)
    records,power = power_and_accounting(records,start,end,capacity)
    trace = pd.DataFrame(control.logs)
    assert np.allclose(trace.sort_values(['site','time_s']).it_kw,power.it_kw,atol=1e-8,rtol=0)
    assert np.allclose(trace.grid_kw,trace.it_kw+trace.cooling_kw+trace.charge_kw-trace.discharge_kw)
    assert not ((trace.charge_kw>1e-8)&(trace.discharge_kw>1e-8)).any()
    for _,group in trace.groupby('site'):
        expected = soc+((ETA*group.charge_kw-group.discharge_kw/ETA)/60).cumsum()
        assert np.allclose(expected,group.soc_kwh,atol=1e-8,rtol=0)
    return records,obligations,trace,control


def summarize(records,trace,control):
    active = trace[trace.time_s.lt(control.control_end)]
    recovery = active[~active.responding]
    system = recovery.groupby('time_s').grid_kw.sum()
    accepted = records.accept_s.notna()
    terminal_temperature,terminal_soc = control.terminal
    finishes = records.finish_s.fillna(np.inf)
    unfinished = accepted & finishes.gt(control.control_end)
    candidate_times = [item['solve_s'] for item in control.candidates if item['solve_s']>0]
    result = dict(arrivals=len(records),accepted=int(accepted.sum()),
        on_time=int(records.status.eq('on_time').sum()),rejected=int((~accepted).sum()),
        accepted_violations=int((accepted&~records.status.eq('on_time')).sum()),
        unfinished_at_recovery_end=int(unfinished.sum()),
        unfinished_at_observation_end=int((accepted&finishes.gt(control.end)).sum()),
        response_shortfall_kwh=active.loc[active.responding,'shortfall_kw'].sum()/60,
        recovery_peak_kw=system.max(),recovery_site_peak_kw=recovery.grid_kw.max(),
        max_temperature_c=trace.temperature_c.max(),min_soc_kwh=trace.soc_kwh.min(),
        thermal_overlimit_site_minutes=int(trace.temperature_c.gt(TEMP_LIMIT+1e-7).sum()),
        soc_underlimit_site_minutes=int(trace.soc_kwh.lt(SOC_MIN-1e-7).sum()),
        terminal_temperature_c=max(terminal_temperature),terminal_min_soc_kwh=min(terminal_soc),
        terminal_energy_debt_kwh=np.maximum(0,control.target_soc-terminal_soc).sum(),
        terminal_thermal_excess_c=np.maximum(0,terminal_temperature-TEMP_TARGET).max(),
        energy_kwh=trace.grid_kw.sum()/60,
        cost=(trace.grid_kw*trace.site.map(dict(enumerate(PRICE)))).sum()/60,
        carbon_kg=(trace.grid_kw*trace.site.map(dict(enumerate(CARBON)))).sum()/60,
        solve_p95_s=trace.solve_s.quantile(.95),candidate_p95_s=np.quantile(candidate_times,.95)
        if candidate_times else np.nan,timeout_steps=int(trace.solver_status.eq(1).sum()),
        fallback_steps=int(trace.source.eq('fallback').sum()),
        blocked_candidates=sum(not row['feasible'] for row in control.candidates),
        tail_energy_kwh=trace.loc[trace.time_s.ge(control.control_end),'grid_kw'].sum()/60)
    for batch,label in [(False,'inference'),(True,'batch')]:
        rows=records[records.batch.eq(batch)]
        result[f'{label}_arrivals']=len(rows)
        result[f'{label}_on_time']=int(rows.status.eq('on_time').sum())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    output=args.output or root/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f-queue-control')
    output.mkdir(parents=True,exist_ok=False)
    events,audit=joined_arrivals(args.data_root)
    estimates=fit_estimates([Task(*row) for day in range(14) for row in events[day]])
    tasks,starts=windows(events)
    manifest=dict(source=audit,windows=starts,initial=INITIAL,methods=METHODS,
        selection='300-second start grid, median and maximum first-30-minute counts among mixed windows',
        arrival_minutes=270,response_minutes=30,recovery_minutes=240,followup_minutes=30,
        capacity=[2,2,2],response_cap_kw=.85,recovery_cap_kw=1.9,
        joint_first_minute_headroom_gpu_slots=1,
        scope='Public-trace-driven simulation, development days only',
        sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in
                [Path(__file__),root/'src/queue_control.py',root/'src/flexibility.py',root/'src/dispatch.py']})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    rows=[]
    for label,start in starts.items():
        workload=[t for t in tasks if start<=t.submit<start+270*60]
        expected={t.task_id:t.submit for t in workload}
        cases=[(method,scenario,False) for scenario in INITIAL for method in METHODS]
        if label=='congested':
            cases.extend([('joint_nominal','warm',False),('joint','warm',True)])
        for method,scenario,force in cases:
            began=perf_counter()
            records,obligations,trace,control=experiment(workload,estimates,start,method,scenario,force)
            assert records.set_index('task_id').submit_s.to_dict()==expected
            case=output/f'{label}_{scenario}_{method}{"_timeout" if force else ""}'
            case.mkdir()
            records.to_csv(case/'tasks.csv',index=False)
            obligations.to_csv(case/'obligations.csv',index=False)
            trace.to_csv(case/'control.csv',index=False)
            pd.DataFrame(control.candidates,columns=['task_id','time_s','action','site','feasible',
                'reason','blocking_task','solve_s','solver_status','projected_gap_kw']).to_csv(
                    case/'candidates.csv',index=False)
            pd.DataFrame(control.plans).to_csv(case/'planning.csv',index=False)
            rows.append(dict(window=label,scenario=scenario,method=method,forced_timeout=force,
                seconds=perf_counter()-began,**summarize(records,trace,control)))
            pd.DataFrame(rows).to_csv(output/'summary.csv',index=False)
            print(case.name,flush=True)
    summary=pd.DataFrame(rows)
    keys=['window','scenario']
    metrics=['on_time','rejected','accepted_violations','response_shortfall_kwh','recovery_peak_kw',
             'thermal_overlimit_site_minutes','terminal_energy_debt_kwh','energy_kwh','cost','carbon_kg']
    reference=summary[summary.method.eq('local')].set_index(keys)[metrics].add_suffix('_local')
    paired=summary.join(reference,on=keys,validate='many_to_one')
    for metric in metrics:
        paired['delta_'+metric]=paired[metric]-paired[metric+'_local']
    paired.to_csv(output/'paired.csv',index=False)
    print(output)


if __name__=='__main__':
    main()
