"""Capacity sweep on the existing validation days, with paired flexibility switches."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.dispatch import joined_arrivals
from src.flexibility import Task, MODES, fit_estimates, replay, power_and_accounting, summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--reserve-study',action='store_true')
    parser.add_argument('--admission-study',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    suffix='admission' if args.admission_study else ('reserve' if args.reserve_study else 'congestion')
    output=root/'runs'/(datetime.now().strftime('%Y%m%d-%H%M%S-')+suffix)
    output.mkdir(parents=True)
    events,audit=joined_arrivals(args.data_root)
    estimates=fit_estimates([Task(*row) for day in range(14) for row in events[day]])
    tasks=[Task(*row) for day in range(14,18) for row in events[day]]
    start,end=14*86400,18*86400+3600
    expected={t.task_id:t.submit for t in tasks}
    tables=[]
    for slots in (2,3,4):
        capacity=(slots,)*3
        cases=([(mode,True,False,reserve) for mode,reserve in
                [('queue',0),('reserve_1',1),('reserve_2',2)]] if args.reserve_study else
               [(mode,delay,split,0) for mode,(delay,split) in MODES.items()])
        if args.admission_study:
            cases=[('queue',True,False,0),('reserve_1',True,False,1),
                   ('calendar_0',True,False,0),('calendar_1',True,False,1)]
        for mode,delay,split,reserve in cases:
            records,work=replay(tasks,estimates,start,end,delay,split,1800,.55,2,
                                capacity,reserve,mode.startswith('calendar'))
            assert records.set_index('task_id').submit_s.to_dict()==expected
            records,power=power_and_accounting(records,start,end,capacity)
            case=output/f'{slots}_{mode}'
            case.mkdir()
            records.to_csv(case/'tasks.csv',index=False)
            power.to_csv(case/'site_power.csv',index=False)
            work.to_csv(case/'obligations.csv',index=False)
            table=summaries(records,power)
            extra=records.groupby(['block','batch'],as_index=False).agg(
                reserve_blocked_tasks=('reserve_blocked_events',lambda x:int(x.gt(0).sum())),
                admission_rejected=('admission_rejected','sum'),
                accepted=('accept_s',lambda x:int(x.notna().sum())))
            tables.append(table.merge(extra,on=['block','batch']).assign(
                gpu_per_site=slots,mode=mode,reserve=reserve))
    daily=pd.concat(tables,ignore_index=True)
    daily.to_csv(output/'congestion_daily.csv',index=False)
    summary=daily.groupby(['gpu_per_site','mode','batch'],as_index=False).agg(
        arrivals=('arrivals','sum'),on_time=('on_time','sum'),rejected=('rejected','sum'),
        expired=('expired','sum'),late=('late','sum'),kwh=('kwh','sum'),
        reserve_blocked_tasks=('reserve_blocked_tasks','sum'),
        admission_rejected=('admission_rejected','sum'),accepted=('accepted','sum'))
    summary['on_time_pct']=summary.on_time/summary.arrivals*100
    summary['accepted_violation_pct']=100*(summary.expired+summary.late)/summary.accepted.replace(0,float('nan'))
    summary.to_csv(output/'congestion_summary.csv',index=False)
    manifest=dict(profile=suffix+'-validation',days=[14,18],training_days=[0,14],
        scope='Previously designated validation days; not a new independent test set',
        observation_end_s=end,batch_sla_s=1800,inference_sla_s=90,gain=.55,overhead_s=2,
        capacity_per_site=[2,3,4],arrivals_per_case=len(tasks),cases=len(tables),
        reserve_slots=[0,1,2] if args.reserve_study else [0],source=audit,
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path(__file__),root/'src/flexibility.py',root/'src/dispatch.py']})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
