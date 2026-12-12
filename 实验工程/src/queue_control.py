"""Minute-scale control using causal, non-preemptive task calendar witnesses."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from src.flexibility import ACTIVE_INCREMENT_KW, AUX_KW, IDLE_GPU_KW, deadline_calendar

TEMP_LIMIT, TEMP_TARGET, SOC_MIN, SOC_MAX = 27., 25.5, .4, 2.
COOL_MAX, BAT_MAX, ETA = 1.2, .5, .94
AMBIENT = 29.


@lru_cache(maxsize=271)
def matrices(n):
    eye = sparse.eye(n, format='csr')
    previous = sparse.diags([1.], [-1], shape=(n,n), format='csr')
    zero = sparse.csr_matrix((n,n))
    col = sparse.csr_matrix((n,1))
    equal = sparse.bmat([
        [.12*eye,zero,zero,eye-.98*previous,zero,zero,col],
        [zero,-ETA/60*eye,eye/(60*ETA),zero,eye-previous,zero,col],
    ],format='csr')
    grid = sparse.hstack([eye,eye,-eye,zero,zero,-eye,col],format='csr')
    peak = sparse.hstack([eye,eye,-eye,zero,zero,zero,-np.ones((n,1))],format='csr')
    return equal,grid,peak


def solve(load, caps, responding, temperature, soc, ambient, margin, target_soc,
          restore=True, time_limit=.15, hard_cap=False, no_export=False):
    n = len(load)
    equal,grid,peak = matrices(n)
    recovery = ~responding
    upper = sparse.vstack([grid,peak[recovery]],format='csr')
    upper_rhs = np.r_[caps-load,-load[recovery]]
    if no_export:
        draw = sparse.hstack([sparse.eye(n),sparse.eye(n),-sparse.eye(n),
                              sparse.csr_matrix((n,3*n+1))],format='csr')
        upper = sparse.vstack([upper,-draw],format='csr')
        upper_rhs = np.r_[upper_rhs,load]
    temp_rhs = .02*(ambient+margin)+.05*load
    temp_rhs[0] += .98*temperature
    energy_rhs = np.zeros(n)
    energy_rhs[0] = soc
    rhs = np.r_[temp_rhs,energy_rhs]
    bounds = ([(0,COOL_MAX)]*n + [(0,0 if active else BAT_MAX) for active in responding]
              + [(0,BAT_MAX if active else 0) for active in responding]
              + [(None,TEMP_LIMIT)]*n + [(SOC_MIN,SOC_MAX)]*n
              + [(0,0 if hard_cap else None)]*n + [(0,None)])
    if restore:
        bounds[4*n-1] = (None,TEMP_TARGET)
        bounds[5*n-1] = (target_soc,SOC_MAX)
    cost = np.r_[np.ones(n),np.full(n,1.02),np.full(n,-.98),np.zeros(2*n),
                 np.where(responding,1000.,30.),30.]/60
    started = perf_counter()
    result = linprog(cost,A_ub=upper,b_ub=upper_rhs,A_eq=equal,b_eq=rhs,
                     bounds=bounds,method='highs',options={'time_limit':time_limit})
    elapsed = perf_counter()-started
    x = result.x
    valid = (x is not None and np.isfinite(x).all()
             and np.allclose(equal@x,rhs,atol=1e-7,rtol=0)
             and np.all(upper@x <= upper_rhs+1e-7)
             and all((lo is None or value>=lo-1e-7) and (hi is None or value<=hi+1e-7)
                     for value,(lo,hi) in zip(x,bounds)))
    if not valid:
        return None,int(result.status),elapsed
    return x[:6*n].reshape(6,n),int(result.status),elapsed


def add_occupancy(profile, clock, begin, end, slots):
    """Add the minute-mean kW of a task on the absolute simulation clock."""
    lo = max(0,int((begin-clock)//60))
    hi = min(len(profile),int(np.ceil((end-clock)/60)))
    if lo >= hi:
        return
    edges = clock+np.arange(lo,hi)*60
    covered = np.maximum(0.,np.minimum(end,edges+60)-np.maximum(begin,edges))
    profile[lo:hi] += covered/60*(ACTIVE_INCREMENT_KW*slots+AUX_KW)


def fallback(it, cap, temperature, soc, ambient, responding, target_soc):
    cooling = np.clip((.98*temperature+.02*ambient+.05*it-TEMP_LIMIT)/.12,0,COOL_MAX)
    if responding:
        discharge = max(0.,min(BAT_MAX,(soc-SOC_MIN)*60*ETA,it+cooling-cap))
        return cooling,0.,discharge
    charge = max(0.,min(BAT_MAX,(target_soc-soc)*60/ETA,cap-it-cooling))
    return cooling,charge,0.


class QueueControl:
    """Replan per site and feed the resulting feasibility back to the event queue."""

    def __init__(self,start,end,method,capacity,temperature,soc,mismatch=0.,
                 force_timeout=False,response_minutes=30,recovery_minutes=240,
                 estimate_duration=None,no_export=False,candidate_allowance_kw=0.,
                 full_response_headroom=False, battery_tracking=False):
        self.start, self.end = start,end
        self.control_end = start+(response_minutes+recovery_minutes)*60
        self.response_end = start+response_minutes*60
        self.capacity = capacity
        self.idle_kw = np.asarray(capacity)*IDLE_GPU_KW
        self.method = method
        self.joint = method in ('joint','no_recovery','joint_nominal','mpc','ppo')
        self.restore = method!='no_recovery'
        self.margin = 0. if method=='joint_nominal' else 2.
        self.temperature = np.full(len(capacity),temperature,dtype=float)
        self.soc = np.full(len(capacity),soc,dtype=float)
        self.target_soc = max(1.2,soc)
        self.mismatch = mismatch
        self.force_timeout = force_timeout
        self.estimate_duration = estimate_duration
        self.no_export = no_export
        self.candidate_allowance_kw = candidate_allowance_kw
        self.full_response_headroom = full_response_headroom
        self.battery_tracking = battery_tracking
        self.active = {}
        self.actual = self.idle_kw.copy()*0
        self.last = start
        self.actions = None
        self.logs, self.candidates, self.plans = [],[],[]
        self.terminal = None

    def _advance(self,now):
        for site,slots in self.active.values():
            self.actual[site] += (now-self.last)/60*(ACTIVE_INCREMENT_KW*slots+AUX_KW)
        self.last = now

    def launched(self,identity,site,slots,now):
        self._advance(now)
        self.active[identity] = (site,slots)

    def completed(self,identity,now):
        self._advance(now)
        del self.active[identity]

    def caps(self,clock,n):
        responding = clock+np.arange(n)*60 < self.response_end
        return np.where(responding,.85,1.9),responding

    def observe(self,now):
        self._advance(now)
        if self.actions is None:
            return
        clock = now-60
        cap,responds = self.caps(clock,1)
        ambient = AMBIENT+(self.mismatch if 600<=clock-self.start<2400 else 0.)
        for site,(cool,ch,dis,status,elapsed,source) in enumerate(self.actions):
            it = self.idle_kw[site]+self.actual[site]
            requested_dis = dis
            if self.battery_tracking and responds[0]:
                # Model an inverter tracking the metered demand during the minute.
                available = max(0.,(self.soc[site]-SOC_MIN)*60*ETA)
                dis = min(BAT_MAX,available,max(dis,it+cool+ch-cap[0]))
            if self.no_export:
                dis = min(dis,it+cool+ch)
            self.temperature[site] = .98*self.temperature[site]+.02*ambient+.05*it-.12*cool
            self.soc[site] += (ETA*ch-dis/ETA)/60
            grid = it+cool+ch-dis
            self.logs.append(dict(time_s=clock,site=site,ambient_c=ambient,
                it_kw=it,cooling_kw=cool,charge_kw=ch,discharge_kw=dis,grid_kw=grid,
                cap_kw=cap[0],responding=responds[0],shortfall_kw=max(0.,grid-cap[0]),
                temperature_c=self.temperature[site],soc_kwh=self.soc[site],
                clipped_discharge_kw=max(0.,requested_dis-dis),
                additional_tracking_kw=max(0.,dis-requested_dis),
                solve_s=elapsed,solver_status=status,source=source))
        self.actual.fill(0)
        if now==self.control_end:
            self.terminal = (self.temperature.copy(),self.soc.copy())

    def _project(self,now,live,waiting,n):
        clock = int(now//60)*60
        load = np.repeat(self.idle_kw[:,None],n,axis=1)
        load[:,0] += self.actual
        for _,site,slots,begin,end in [*live,*waiting]:
            add_occupancy(load[site],clock,begin,end,slots)
        return load

    def _calendar(self,now,view):
        busy,live,waiting = view
        starts = []
        feasible,blocking = deadline_calendar(self.capacity,0,busy,waiting,now,starts)
        return feasible,blocking,starts

    def _check(self,task,now,view,action,site=None):
        if now>=self.control_end:
            return True
        feasible,blocking,starts = self._calendar(now,view)
        status,elapsed,gap = -1,0.,None
        self.last_projected_energy = float('inf')
        reason = 'deadline_calendar'
        clock = int(now//60)*60
        n = (self.control_end-clock)//60
        if feasible:
            self._advance(now)
            load = self._project(now,view[1],starts,n)
            caps, responding = self.caps(clock,n)
            caps = caps + responding*self.candidate_allowance_kw
            projected_energy = 0.
            # Mid-minute launches must also fit the cooling and battery actions
            # already issued at the start of this minute.
            sites = range(len(self.capacity))
            gap = 0.
            for index in sites:
                if now>clock:
                    cool,ch,dis,*_ = self.actions[index]
                    if self.no_export:
                        dis = min(dis,load[index,0]+cool+ch)
                    projected_energy += (load[index,0]+cool+ch-dis)/60
                    predicted_temp = (.98*self.temperature[index]+.02*(AMBIENT+self.margin)
                                      +.05*load[index,0]-.12*cool)
                    predicted_soc = self.soc[index]+(ETA*ch-dis/ETA)/60
                    first_gap = load[index,0]+cool+ch-dis-caps[0]
                    if predicted_temp>TEMP_LIMIT+1e-7 or first_gap>1e-7:
                        feasible,reason = False,'committed_minute'
                        break
                    if n==1:
                        if self.restore and (predicted_temp>TEMP_TARGET+1e-7
                                             or predicted_soc<self.target_soc-1e-7):
                            feasible,reason = False,'terminal_state'
                        continue
                    offset = 1
                else:
                    predicted_temp,predicted_soc = self.temperature[index],self.soc[index]
                    offset = 0
                plan,status,seconds = solve(load[index,offset:],caps[offset:],responding[offset:],
                    predicted_temp,predicted_soc,AMBIENT,self.margin,self.target_soc,self.restore,
                    hard_cap=True,no_export=self.no_export)
                elapsed += seconds
                if plan is None:
                    feasible,reason = False,'solver_no_valid_plan'
                    break
                gap = max(gap,float(plan[-1].max()))
                projected_energy += (load[index,offset:]+plan[0]+plan[1]-plan[2]).sum()/60
                if gap>1e-7:
                    feasible,reason = False,'projected_power_shortfall'
                    break
            if feasible:
                reason = 'feasible'
            self.last_projected_energy = projected_energy if feasible else float('inf')
        self.candidates.append(dict(task_id=task.task_id,time_s=now,action=action,site=site,
            feasible=feasible,reason=reason,blocking_task=blocking,solve_s=elapsed,
            solver_status=status,projected_gap_kw=gap))
        return feasible

    def allow_admission(self,task,now,view):
        return self._check(task,now,view,'accept')

    def allow_start(self,task,now,candidate,view):
        if not self.joint or now>=self.control_end:
            return True
        _,site,parts,slots,_ = candidate
        # The actual runtime is held by the simulator. Candidate execution uses the same
        # causal P90 estimate as the deadline calendar and the same split parameters.
        duration = self.estimate_duration(task,parts)
        busy,live,waiting = view
        end = now+duration
        view = ([*busy,(site,slots,end)],[*live,(task.task_id,site,slots,now,end)],waiting)
        return self._check(task,now,view,'start',site)

    def act(self,now,view):
        feasible,_,starts = self._calendar(now,view)
        horizon = self.control_end if now<self.control_end else self.end
        n = (horizon-now)//60
        load = self._project(now,view[1],starts if feasible else [],n)
        caps, responding = self.caps(now,n)
        self.actions = []
        for site,profile in enumerate(load):
            if self.joint and now<self.control_end:
                # Budget one unscheduled one-GPU inference request during the
                # committed minute. Clip to the station's physical IT bound.
                max_it = self.idle_kw[site]+self.capacity[site]*(ACTIVE_INCREMENT_KW+AUX_KW)
                profile[0] = min(max_it,profile[0]+ACTIVE_INCREMENT_KW+AUX_KW)
                if self.full_response_headroom and responding[0]:
                    profile[0] = max_it
            injected = self.force_timeout and now==self.start+600 and site==0
            plan,status,elapsed = solve(profile,caps,responding,self.temperature[site],
                self.soc[site],AMBIENT,self.margin,self.target_soc,
                self.restore or now>=self.control_end,time_limit=0. if injected else .15,
                no_export=self.no_export)
            if plan is None:
                action = fallback(profile[0],caps[0],self.temperature[site],self.soc[site],
                                  AMBIENT+self.margin,responding[0],self.target_soc)
                source = 'fallback'
            else:
                action = plan[:3,0]
                source = 'validated_incumbent' if status!=0 else 'optimized'
            self.actions.append((*action,status,elapsed,source))
        if (now-self.start)%900==0:
            self.plans.append(dict(time_s=now,calendar_feasible=feasible,
                commitments=len(view[2]),planned_starts=len(starts) if feasible else 0))
