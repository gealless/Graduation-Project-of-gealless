"""Compare open-loop and rolling discrete task execution under a fixed mismatch."""
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
from src.discrete_control import simulate


def main():
    output=Path(__file__).resolve().parent/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-closed-loop')
    output.mkdir(parents=True)
    jobs=[dict(id='candidate',slots=2,duration=23,release=0,deadline=30),
          dict(id='existing',slots=1,duration=30,release=0,deadline=90)]
    summary=[]
    for mismatch in (0.,2.):
        for method,rolling,restore in [('open_loop',False,True),('rolling',True,True),
                                       ('rolling_no_recovery',True,False)]:
            rows,starts,completed=simulate(jobs,rolling,restore,mismatch)
            trace=pd.DataFrame(rows)
            trace.to_csv(output/f'{method}_{mismatch:.0f}.csv',index=False)
            good=trace[trace.status.eq('ok')]
            summary.append(dict(method=method,ambient_mismatch_c=mismatch,
                completed=completed,tasks=len(jobs),executed_minutes=len(good),
                failures=int(trace.status.ne('ok').sum()),max_temperature_c=good.temperature_c.max(),
                terminal_temperature_c=good.temperature_c.iloc[-1],terminal_soc_kwh=good.soc_kwh.iloc[-1],
                response_shortfall_kwh=good.loc[good.minute.lt(30),'shortfall_kw'].sum()/60,
                recovery_peak_kw=good.loc[good.minute.ge(30),'grid_kw'].max(),
                energy_kwh=good.grid_kw.sum()/60,solve_p95_s=good.solve_s.quantile(.95),
                timeout_steps=int(trace.solver_status.eq(1).sum()),
                starts=json.dumps(starts)))
    pd.DataFrame(summary).to_csv(output/'closed_loop_summary.csv',index=False)
    (output/'config.json').write_text(json.dumps(dict(jobs=jobs,horizon_minutes=120,
        response_minutes=30,initial_temperature_c=24,initial_soc_kwh=1.2,
        disturbance='Ambient +2 C at minutes 30鈥?9; controller forecast remains 29 C',
        evidence='Synthetic mechanism experiment; not independent validation'),indent=2),encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
