"""Finite-horizon fluid-work feasibility witness for a synthetic station."""
import numpy as np
from scipy.optimize import linprog


def check(temperature, soc, obligations, candidate=(45.,30), n=120, response=30):
    """Work is GPU-minutes, deadlines are end-of-minute indices.

    Divisible work is a lower-level approximation. A feasible solution needs
    discrete task verification before it can be used as a scheduling guarantee.
    """
    if not 0<=response<=n or not .4<=soc<=2 or temperature>27:
        raise ValueError('Invalid initial state or horizon')
    eye=np.eye(6*n).reshape(6,n,6*n)
    work,cool,charge,discharge,temp,energy=eye
    equal=[]; rhs=[]
    for k in range(n):
        previous_t=temp[k-1] if k else np.zeros(6*n)
        previous_s=energy[k-1] if k else np.zeros(6*n)
        equal.append(temp[k]-.98*previous_t-.05*.17*work[k]+.12*cool[k])
        rhs.append(.02*29+.05*.28+(.98*temperature if k==0 else 0))
        equal.append(energy[k]-previous_s-.94*charge[k]/60+discharge[k]/(.94*60))
        rhs.append(soc if k==0 else 0)
    jobs=[*obligations,candidate]
    if any(amount<0 or deadline<1 or deadline>n for amount,deadline in jobs):
        raise ValueError('Invalid workload or deadline')
    upper=[.17*work+cool+charge-discharge]
    limits=[np.r_[np.full(response,.65),np.full(n-response,1.5)]-.28]
    for deadline in sorted({deadline for _,deadline in jobs}):
        required=sum(amount for amount,d in jobs if d<=deadline)
        upper.append(-work[:deadline].sum(axis=0,keepdims=True))
        limits.append(np.array([-required]))
    equal.append(work.sum(axis=0)); rhs.append(sum(amount for amount,_ in jobs))
    upper.extend([temp[-1:],-energy[-1:]])
    limits.extend([np.array([25.5]),np.array([-soc])])
    bounds=([(0,2)]*n+[(0,1.2)]*n+
            [(0,0) if k<response else (0,.5) for k in range(n)]+
            [(0,.5) if k<response else (0,0) for k in range(n)]+
            [(None,27)]*n+[(.4,2)]*n)
    objective=(.17*work.sum(axis=0)+cool.sum(axis=0)+
               1.01*charge.sum(axis=0)-.99*discharge.sum(axis=0))/60
    result=linprog(objective,A_ub=np.vstack(upper),b_ub=np.concatenate(limits),
                   A_eq=np.vstack(equal),b_eq=np.array(rhs),bounds=bounds,
                   method='highs',options={'time_limit':5})
    trace=None
    if result.success:
        w,c,ch,dis,t,s=result.x.reshape(6,n)
        trace=dict(minute=np.arange(n),gpu_work=w,it_kw=.28+.17*w,cooling_kw=c,
                   charge_kw=ch,discharge_kw=dis,temperature_c=t,soc_kwh=s,
                   grid_kw=.28+.17*w+c+ch-dis)
    return result,trace
