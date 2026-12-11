import argparse
from pathlib import Path
import numpy as np
import pandas as pd

parser=argparse.ArgumentParser()
parser.add_argument('run',type=Path)
folder=parser.parse_args().run
forecast=pd.read_csv(folder/'forecast.csv')
cal=forecast.method.ne('persistence')
forecast['absolute_error']=(forecast.actual_w-forecast.median_w).abs()
forecast['square_error']=forecast.absolute_error**2
forecast['coverage']=((forecast.actual_w>=forecast.lo_w)&(forecast.actual_w<=forecast.hi_w)).where(cal)
forecast['width_w']=(forecast.hi_w-forecast.lo_w).where(cal)
forecast['interval_score']=forecast.width_w+20*((forecast.lo_w-forecast.actual_w).clip(lower=0)+(forecast.actual_w-forecast.hi_w).clip(lower=0))
forecast['pinball']=sum(np.maximum(q*(forecast.actual_w-forecast[column]),(q-1)*(forecast.actual_w-forecast[column])) for q,column in zip((.05,.5,.95),('lo_w','median_w','hi_w'))).where(forecast.method.eq('quantile'))/3
summary=forecast.groupby(['method','seconds']).agg(n=('actual_w','size'),mae_w=('absolute_error','mean'),rmse_w=('square_error',lambda v:np.sqrt(v.mean())),coverage=('coverage','mean'),width_w=('width_w','mean'),interval_score=('interval_score','mean'),pinball=('pinball','mean'))
summary.to_csv(folder/'forecast_summary.csv')
dispatch=pd.read_csv(folder/'dispatch.csv')
dispatch['on_time']=~(dispatch.rejected|dispatch.late)
dispatch.groupby('method').agg(tasks=('block','size'),on_time=('on_time','sum'),rejected=('rejected','sum'),late=('late','sum'),kwh=('kwh','sum'),cost=('cost','sum'),carbon_kg=('carbon_kg','sum')).to_csv(folder/'dispatch_summary.csv')
control=pd.read_csv(folder/'control.csv')
ok=control[control.status=='ok'].copy()
ok['shortfall_kwh']=ok.shortfall_kw/60
ok['response_shortfall_kwh']=ok.shortfall_kwh.where(ok.minute<30,0)
ok['recovery_peak_kw']=ok.grid_kw.where(ok.minute>=30)
ok.groupby(['scenario','method']).agg(response_shortfall_kwh=('response_shortfall_kwh','sum'),recovery_peak_kw=('recovery_peak_kw','max'),max_temperature_c=('temperature_c','max'),final_soc_kwh=('soc_kwh','last'),solve_s=('solve_s','first')).to_csv(folder/'control_summary.csv')
control.loc[control.status.ne('ok'),['scenario','method','status','solve_s']].to_csv(folder/'control_failures.csv',index=False)

# Check the accounting invariants before accepting the summaries.
counts=dispatch.groupby(['method','block']).size().unstack()
assert counts.eq(counts.iloc[0]).all().all(), 'different task counts across methods'
assert (forecast.lo_w<=forecast.median_w).all() and (forecast.median_w<=forecast.hi_w).all()
assert (ok.soc_kwh>=.4-1e-7).all() and (ok.temperature_c<=27+1e-7).all()
