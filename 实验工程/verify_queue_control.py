"""Audit paired queue-control outputs from their minute and task logs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from queue_control_pilot import INITIAL, METHODS
from src.flexibility import power_and_accounting
from src.queue_control import ETA, SOC_MAX, SOC_MIN, TEMP_LIMIT


def verify(root):
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    summary = pd.read_csv(root/'summary.csv')
    paired = pd.read_csv(root/'paired.csv')
    assert len(summary)==len(paired)==2*len(INITIAL)*len(METHODS)+2
    expected_methods = set(METHODS)
    controls = summary[summary.method.isin(METHODS)&~summary.forced_timeout]
    assert all(set(group.method)==expected_methods and len(group)==len(expected_methods)
               for _,group in controls.groupby(['window','scenario']))
    issues, references = [], {}
    for row in summary.itertuples():
        start = manifest['windows'][row.window]
        finish = start+60*(manifest['arrival_minutes']+manifest['followup_minutes'])
        case = root/f'{row.window}_{row.scenario}_{row.method}{"_timeout" if row.forced_timeout else ""}'
        tasks = pd.read_csv(case/'tasks.csv')
        logs = pd.read_csv(case/'control.csv')
        arrivals = tasks[['task_id','submit_s']].sort_values('task_id').reset_index(drop=True)
        reference = references.setdefault(row.window,arrivals)
        assert arrivals.equals(reference) and arrivals.task_id.is_unique
        assert len(tasks)==row.arrivals
        assert int(tasks.accept_s.notna().sum())+row.rejected==row.arrivals
        assert int(tasks.status.eq('on_time').sum())==row.on_time
        assert int((tasks.accept_s.notna()&~tasks.status.eq('on_time')).sum())==row.accepted_violations
        assert len(logs)==900 and not logs.duplicated(['site','time_s']).any()
        assert np.allclose(logs.grid_kw,logs.it_kw+logs.cooling_kw+logs.charge_kw-logs.discharge_kw)
        assert not ((logs.charge_kw>1e-8)&(logs.discharge_kw>1e-8)).any()
        for _,trace in logs.groupby('site'):
            expected = INITIAL[row.scenario][1]+((ETA*trace.charge_kw-trace.discharge_kw/ETA)/60).cumsum()
            assert np.allclose(trace.soc_kwh,expected,atol=1e-8,rtol=0)
        _,power = power_and_accounting(tasks,start,finish,tuple(manifest['capacity']))
        assert np.allclose(logs.sort_values(['site','time_s']).it_kw,power.it_kw,atol=1e-8,rtol=0)
        violation = (logs.temperature_c.gt(TEMP_LIMIT+1e-7)
                     | ~logs.soc_kwh.between(SOC_MIN-1e-7,SOC_MAX+1e-7))
        issues.append(logs[violation|logs.shortfall_kw.gt(1e-7)|logs.solver_status.ne(0)]
                      .assign(case=case.name))
    fault = summary[summary.forced_timeout]
    assert len(fault)==1 and fault.iloc[0].timeout_steps>=1
    pd.concat(issues,ignore_index=True).to_csv(root/'failure_cases.csv',index=False)
    result = {'cases':len(summary),'stations_minutes':int(len(summary)*900),
              'arrivals_by_window':{window:len(table) for window,table in references.items()},
              'forced_timeout_confirmed':True,'failure_log_rows':sum(len(x) for x in issues)}
    (root/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    verify(parser.parse_args().run)
