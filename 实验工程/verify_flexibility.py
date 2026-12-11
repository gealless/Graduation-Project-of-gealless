"""Audit a completed flexibility run without altering its raw results."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def verify(run):
    config=json.loads((run/'flexibility_config.json').read_text(encoding='utf-8'))
    reference=None
    minutes=0
    folders=sorted(run.glob('*/tasks.csv'))
    assert len(folders)==24, 'Expected 24 planned cases'
    for path in folders:
        tasks=pd.read_csv(path)
        power=pd.read_csv(path.parent/'site_power.csv')
        work=pd.read_csv(path.parent/'obligations.csv')
        keys=tasks[['task_id','submit_s']].sort_values('task_id').reset_index(drop=True)
        assert not keys.task_id.duplicated().any()
        if reference is None:
            reference=keys
        assert keys.equals(reference), 'Different arrival stream'
        assert tasks.status.isin(['on_time','late','rejected','expired','running','waiting']).all()
        completed=tasks.finish_s.notna()
        assert (tasks.loc[completed,'finish_s']>=tasks.loc[completed,'start_s']).all()
        assert (tasks.loc[tasks.status.eq('on_time'),'finish_s']<=
                tasks.loc[tasks.status.eq('on_time'),'deadline_s']).all()
        assert not power.duplicated(['site','minute_start_s']).any()
        assert len(power)==21780
        assert np.allclose(power.it_kw,power.idle_kw+power.gpu_increment_kw+power.task_aux_kw)
        assert np.isclose((power.it_kw-power.idle_kw).sum()/60,tasks.kwh.sum())
        assert np.allclose(power.it_kwh,power.it_kw/60)
        assert work.task_id.isin(tasks.task_id).all()
        assert (work.time_s%900==0).all()
        assert (work.remaining_gpu_s>0).all()
        assert np.allclose(work.remaining_gpu_s,work.gpu_slots*work.remaining_service_est_s)
        minutes+=len(power)
    effects=pd.read_csv(run/'flexibility_effects.csv')
    assert len(effects)==320 and effects.on_time_rate_reference.notna().all()
    return {'cases':len(folders),'arrivals_per_case':len(reference),
            'station_minutes':minutes,'paired_effect_rows':len(effects),
            'diagnostic_days':config['diagnostics_days'],'passed':True,
            'daily_sha256':hashlib.sha256((run/'flexibility_daily.csv').read_bytes()).hexdigest()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.run),indent=2))
