from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import linprog

def plan(load,limit,initial,restore,penalize_peak=False):
    # Fixed discharge mode in response and charge mode in recovery.
    # Thermal model and parameters are synthetic for the integration check.
    n=len(load)
    dt=1/60
    a,b,e,c=np.eye(4*n).reshape(4,n,4*n)
    peak=c[0]
    heat=np.tril(.98**np.maximum(0,np.arange(n)[:,None]-np.arange(n)[None,:]))
    work=np.tril(np.ones((n,n)))
    direction=np.where(np.arange(n)<30,-1.,1.)
    efficiency=np.where(direction<0,-1/.94,.94)
    soc=work@(b*efficiency[:,None])*dt
    temp_base=.98**np.arange(1,n+1)*initial[0]+heat@(.02*29+.05*load)
    temp=heat@(-.12*a)
    grid=a+b*direction[:,None]-e
    A=[grid,temp,soc,-soc]
    rhs=[limit-load,27-temp_base,np.full(n,2-initial[1]),np.full(n,initial[1]-.4)]
    if restore:
        A += [temp[-1:],-soc[-1:],(grid+e)[30:]-peak]
        rhs += [np.array([25.5-temp_base[-1]]),np.array([initial[1]-1.18]),-load[30:]]
    objective=np.concatenate([np.full(n,dt),np.full(n,.01),np.where(direction<0,25.,3.),np.zeros(n)])
    if penalize_peak:
        objective[3*n]=1.
    return linprog(objective,A_ub=np.vstack(A),b_ub=np.concatenate(rhs),
                   bounds=[(0,3)]*n+[(0,1.5)]*n+[(0,None)]*n+[(0,None)]+[(0,0)]*(n-1),
                   method='highs',options={'time_limit':5.})

def run(root, output, seed):
    rows=[]
    # The trace influences a bounded initial demand scenario, not calibrated facility power.
    source=output/'dispatch.csv'
    demand=2.
    if source.exists():
        trace=pd.read_csv(source)
        demand+=min(.4,float(trace.loc[trace.method=='ppo','kwh'].sum()))
    offsets={'nominal':(24.8,1.2),'low_soc':(24.8,.5),'warm':(26.2,1.2)}
    for scenario,initial in offsets.items():
        for name,restore,peak in [('without_terminal_recovery',False,False),
                                  ('restore_energy_only',True,False),
                                  ('restore_and_limit_peak',True,True)]:
            load=np.full(270,demand)
            cap=np.r_[np.full(30,1.5),np.full(240,3.5)]
            started=perf_counter()
            result=plan(load,cap,initial,restore,peak)
            elapsed=perf_counter()-started
            if not result.success:
                rows.append(dict(scenario=scenario,method=name,status=result.message,solve_s=elapsed))
                continue
            cooling,battery,slack,_=result.x.reshape(4,-1)
            temp,soc=initial
            for i,(cool,p_bat) in enumerate(zip(cooling,battery)):
                discharge=i<30
                temp=.98*temp+.02*29+.05*load[i]-.12*cool
                soc+=(-p_bat/.94 if discharge else .94*p_bat)/60
                grid=load[i]+cool+(-p_bat if discharge else p_bat)
                assert temp<=27+1e-7 and .4-1e-7<=soc<=2+1e-7
                rows.append(dict(scenario=scenario,method=name,status='ok',solve_s=elapsed,minute=i,
                    grid_kw=grid,cap_kw=cap[i],temperature_c=temp,soc_kwh=soc,
                    shortfall_kw=max(0,grid-cap[i]),cooling_kw=cool,battery_kw=(-p_bat if discharge else p_bat)))
    pd.DataFrame(rows).to_csv(output/'control.csv',index=False)
