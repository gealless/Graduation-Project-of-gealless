"""Paired replay of immediate rejection and next-minute batch readmission."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from heldout_control import ALLOWANCE_KW, SERVICE_TOLERANCE, workload
from queue_control_pilot import experiment, summarize
from src.dispatch import joined_arrivals
from src.flexibility import Task, fit_estimates
from src.policy_control import PolicyControl


def main():
    root = Path(__file__).resolve().parent
    burst = next((root/'upstream/PPO0509').rglob('BurstGPT_1.csv'))
    batch = root/'data/derived/ali_join_pilot_5000.csv'
    windows = workload(burst,batch)
    events,audit = joined_arrivals(root)
    estimates = fit_estimates([Task(*row) for day in range(14) for row in events[day]])
    output = root/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f-deferred-control')
    output.mkdir(parents=True)
    protocol = dict(source=audit, inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (burst,batch)},windows={k:[v[0],len(v[1])] for k,v in windows.items()},
        source_sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in (
            'deferred_control_pilot.py','heldout_control.py','queue_control_pilot.py',
            'src/flexibility.py','src/queue_control.py','src/policy_control.py')},
        recovery_minutes=240,followup_minutes=30,allowance_kw=ALLOWANCE_KW,
        no_export=True,service_tolerance=SERVICE_TOLERANCE,
        retry='Retry batch admission on minute ticks after committed_minute rejection')
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    rows, pairs = [], []
    for window,(response,tasks) in windows.items():
        reference, baseline = None,None
        for label,method,retry in [('local','local',False),('immediate','mpc',False),
                                   ('deferred','mpc',True)]:
            records,obligations,trace,control = experiment(
                tasks,estimates,0,method,'warm',controller_type=PolicyControl,
                controller_options=dict(no_export=True,candidate_allowance_kw=ALLOWANCE_KW),
                response=response,retry_committed=retry)
            assert records.set_index('task_id').submit_s.to_dict()=={t.task_id:t.submit for t in tasks}
            assert trace.grid_kw.min()>=-1e-8
            assert records.finish_s.isna().all() or (records.dropna(subset=['finish_s']).finish_s
                >=records.dropna(subset=['finish_s']).start_s).all()
            folder = output/f'{window}_{label}'
            folder.mkdir()
            records.to_csv(folder/'tasks.csv',index=False)
            trace.to_csv(folder/'control.csv',index=False)
            obligations.to_csv(folder/'obligations.csv',index=False)
            pd.DataFrame(control.candidates).to_csv(folder/'candidates.csv',index=False)
            stats = summarize(records,trace,control)
            if label=='local':
                reference = stats
            if label=='immediate':
                baseline = records
            if retry:
                before = baseline[baseline.batch][['task_id','status']].rename(columns={'status':'immediate'})
                pairs.append(before.merge(records[['task_id','status','first_deferred_s','accept_s',
                    'start_s','finish_s','deadline_s']],on='task_id',validate='one_to_one').assign(window=window))
            stats['service_pass'] = all(
                stats[k+'_on_time']>=reference[k+'_on_time']-SERVICE_TOLERANCE*stats[k+'_arrivals']-1e-9
                for k in ('batch','inference'))
            rows.append(dict(window=window,method=label,**stats))
            print(window,label,stats['on_time'],stats['response_shortfall_kwh'],flush=True)
    pd.DataFrame(rows).to_csv(output/'summary.csv',index=False)
    pd.concat(pairs,ignore_index=True).to_csv(output/'batch_pairs.csv',index=False)
    print(output,flush=True)


if __name__=='__main__':
    main()
