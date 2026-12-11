"""Non-preemptive task starts and minute-by-minute thermal/battery control."""
from time import perf_counter
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint


def plan(now, horizon, temperature, soc, jobs, started, initial_soc, restore=True,
         ambient=29.):
    n=horizon-now
    choices=[(job['id'],start) for job in jobs if job['id'] not in started
             for start in range(max(now,job['release']),job['deadline']-job['duration']+1)]
    m=len(choices)
    size=m+6*n+1
    basis=np.eye(size)
    cool,charge,discharge,temp,energy,gap=basis[m:m+6*n].reshape(6,n,size)
    peak=basis[-1]
    load=np.zeros((n,size))
    fixed=np.full(n,.28)
    for job in jobs:
        for k in range(n):
            absolute=now+k
            if job['id'] in started:
                start=started[job['id']]
                if start<=absolute<start+job['duration']:
                    fixed[k]+=.17*job['slots']
            for index,(identity,start) in enumerate(choices):
                if identity==job['id'] and start<=absolute<start+job['duration']:
                    load[k,index]=.17*job['slots']
    matrix=[]; lower=[]; upper=[]
    def add(row,lo=-np.inf,hi=np.inf):
        matrix.append(row);lower.append(lo);upper.append(hi)
    for job in jobs:
        if job['id'] not in started:
            row=np.zeros(size)
            for index,(identity,_) in enumerate(choices):
                row[index]=identity==job['id']
            add(row,1,1)
    for k in range(n):
        add(load[k],hi=.34-(fixed[k]-.28))
        row=temp[k]-.05*load[k]+.12*cool[k]
        target=.02*ambient+.05*fixed[k]
        if k:
            row-=.98*temp[k-1]
        else:
            target+=.98*temperature
        add(row,target,target)
        row=energy[k]-.94*charge[k]/60+discharge[k]/(.94*60)
        if k:
            row-=energy[k-1]
        add(row,soc if k==0 else 0,soc if k==0 else 0)
        grid=load[k]+cool[k]+charge[k]-discharge[k]
        cap=.65 if now+k<30 else 1.5
        add(grid-gap[k],hi=cap-fixed[k])
        if now+k>=30:
            add(grid-peak,hi=-fixed[k])
    if restore:
        add(temp[-1],hi=25.5)
        add(energy[-1],lo=initial_soc)
    lo=np.zeros(size); hi=np.full(size,np.inf)
    hi[:m]=1
    hi[m:m+n]=1.2
    for k in range(n):
        hi[m+n+k]=0 if now+k<30 else .5
        hi[m+2*n+k]=.5 if now+k<30 else 0
    lo[m+3*n:m+4*n]=-np.inf; hi[m+3*n:m+4*n]=27
    lo[m+4*n:m+5*n]=.4; hi[m+4*n:m+5*n]=2
    cost=(load.sum(axis=0)+cool.sum(axis=0)+1.01*charge.sum(axis=0)-
          .99*discharge.sum(axis=0))/60+100*gap.sum(axis=0)/60
    cost+=.1*peak
    began=perf_counter()
    result=milp(cost,integrality=np.r_[np.ones(m),np.zeros(size-m)],
                bounds=Bounds(lo,hi),
                constraints=LinearConstraint(np.array(matrix),lower,upper),
                options={'time_limit':2.,'mip_rel_gap':1e-5})
    elapsed=perf_counter()-began
    # A timed-out solve is usable only if its incumbent satisfies all encoded constraints.
    valid=result.x is not None
    if valid:
        values=np.array(matrix)@result.x
        valid=(np.all(values>=np.array(lower)-1e-6) and
               np.all(values<=np.array(upper)+1e-6) and
               np.allclose(result.x[:m],np.round(result.x[:m]),atol=1e-6))
    if not valid:
        return None,{'solver_status':int(result.status),'solve_s':elapsed}
    chosen={identity:start for index,(identity,start) in enumerate(choices) if result.x[index]>.5}
    c,ch,dis,t,s,g=result.x[m:m+6*n].reshape(6,n)
    return dict(starts=chosen,cooling=c,charge=ch,discharge=dis,
                it=fixed+load@result.x),{'solver_status':int(result.status),'solve_s':elapsed}


def simulate(jobs, rolling=True, restore=True, disturbance=0., horizon=120):
    temperature,soc=24.,1.2
    started={};rows=[]
    cached=None
    for minute in range(horizon):
        if rolling or cached is None:
            cached,diagnostic=plan(minute,horizon,temperature,soc,jobs,started,1.2,restore)
            offset=0
        else:
            offset=minute
        if cached is None:
            rows.append(dict(minute=minute,status='no_feasible_incumbent',**diagnostic))
            break
        for identity,start in cached['starts'].items():
            if start==minute:
                started[identity]=start
        active=sum(job['slots'] for job in jobs if job['id'] in started and
                   started[job['id']]<=minute<started[job['id']]+job['duration'])
        it=.28+.17*active
        cool,ch,dis=(cached[key][offset] for key in ('cooling','charge','discharge'))
        ambient=29.+(disturbance if 30<=minute<60 else 0.)
        temperature=.98*temperature+.02*ambient+.05*it-.12*cool
        soc+=(.94*ch-dis/.94)/60
        grid=it+cool+ch-dis
        rows.append(dict(minute=minute,status='ok',temperature_c=temperature,soc_kwh=soc,
            grid_kw=grid,it_kw=it,cooling_kw=cool,charge_kw=ch,discharge_kw=dis,
            shortfall_kw=max(0,grid-(.65 if minute<30 else 1.5)),
            active_gpu=active,**diagnostic))
    completed=sum(job['id'] in started and started[job['id']]+job['duration']<=
                  min(job['deadline'],len(rows)) for job in jobs)
    return rows,started,completed
