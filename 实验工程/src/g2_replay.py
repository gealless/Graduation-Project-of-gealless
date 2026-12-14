"""Execute validated plans on the workload event clock."""
import heapq
from time import perf_counter

import numpy as np

from src.flexibility import ACTIVE_INCREMENT_KW, AUX_KW, IDLE_GPU_KW
from src.g2_planner import Job, Plan, Start, State, capacity_ok, check, fixed_plan, joint_mpc, load_profile, options, repair
from src.queue_control import AMBIENT, BAT_MAX, ETA, SOC_MIN, fallback, solve


def response_profile(duration, cap, observation, recovery, segments=None):
    """Construct a minute schedule and the shared recovery deadline."""
    if segments is None:
        segments = [(0, duration)] if duration else []
    mask = np.zeros(observation, dtype=bool)
    stop = 0
    for start, end in segments:
        if not isinstance(start, int) or not isinstance(end, int) or not stop <= start < end <= observation:
            raise ValueError("response segments must be ordered, disjoint, and within observation")
        mask[start:end] = True
        stop = end
    return mask, np.where(mask, cap, 1.9), min(observation, stop+recovery) if stop else observation


def replay(tasks, estimates, method, duration=60, cap=.85, restore=True, tracking="lag",
           observation=390, recovery=240, capacity=(2,2,2), force_timeout=None, segments=None,
           initial_temp=24., initial_soc=1.2, ambient_error=0., margin=2.,
           deferral=True, repair_enabled=True, headroom=True):
    """Keep realized durations in the event engine and expose only forecasts to planners."""
    groups, classes = estimates
    end = observation * 60
    response_mask, command, terminal_minute = response_profile(duration, cap, observation, recovery, segments)
    by_id = {t.task_id: t for t in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("duplicate task ID")
    events = [(t.submit, 2, t.task_id) for t in tasks]
    events += [(k*60, 3, "") for k in range(observation+1)]
    heapq.heapify(events)
    running, waiting, records = {}, {}, {}
    capacity = tuple(capacity)
    temp, soc = np.full(len(capacity),initial_temp), np.full(len(capacity),initial_soc)
    idle = np.asarray(capacity)*IDLE_GPU_KW
    accrued = np.zeros(len(capacity))
    previous_error = np.zeros(len(capacity))
    minute_prediction = idle.copy()
    terminal = None
    plan = None
    actions = None
    last = 0.
    controls, decisions = [], []

    while events:
        now = events[0][0]
        if now > end:
            break
        elapsed = (now - last)/60
        for start in running.values():
            accrued[start.site] += elapsed*(start.slots*ACTIVE_INCREMENT_KW + AUX_KW)
        last = now
        arrivals, tick, completion = [], False, False
        while events and events[0][0] == now:
            _, kind, key = heapq.heappop(events)
            if kind == 0:
                completion = True
                del running[key]
                records[key]["finish_s"] = now
            elif kind == 1:
                waiting.pop(key, None)
            elif kind == 2:
                arrivals.append(by_id[key])
            elif kind == 3:
                tick = True

        clock = int(now//60)*60
        minute = clock//60
        if tick and actions is not None:
            load = idle + accrued
            previous_error = load - minute_prediction
            responding = bool(response_mask[minute-1])
            for site, (cool, charge, discharge) in enumerate(actions):
                if responding and tracking == "ideal":
                    discharge = max(discharge, load[site] + cool + charge - cap)
                discharge = min(discharge, BAT_MAX, max(0., (soc[site]-SOC_MIN)*60*ETA),
                                load[site]+cool+charge)
                grid = load[site]+cool+charge-discharge
                temp[site] = .98*temp[site]+.02*(AMBIENT+(ambient_error if 10 <= minute-1 < 40 else 0.))+.05*load[site]-.12*cool
                soc[site] += (ETA*charge-discharge/ETA)/60
                controls.append(dict(minute=minute-1,site=site,it_kw=load[site],cooling_kw=cool,
                                     charge_kw=charge,discharge_kw=discharge,grid_kw=grid,
                                     temperature_c=temp[site],soc_kwh=soc[site],responding=responding,cap_kw=float(command[minute-1])))
            accrued.fill(0.)
            if minute == terminal_minute:
                terminal = (temp.copy(), soc.copy())

        for task in sorted(arrivals,key=lambda t:(t.batch,t.task_id)):
            due = now + (1800 if task.batch else 90)
            records[task.task_id] = dict(task_id=task.task_id,batch=task.batch,arrival_s=now,deadline_s=due,
                                         accept_s=None,start_s=None,finish_s=None,site=None,slots=None)
            waiting[task.task_id] = task
            heapq.heappush(events,(due,1,task.task_id))

        if now == end:
            break

        if not (tick or arrivals or completion):
            continue
        start_clock = perf_counter()
        deadline = start_clock + 1.
        cutoff = terminal_minute if minute < terminal_minute else observation
        response = response_mask[minute:cutoff]
        caps = command[minute:cutoff]

        def estimate(task):
            return groups.get(task.group,classes[task.batch])[1]

        live = tuple(Start(s.key,s.site,s.slots,now,max(now+1, s.begin+estimate(by_id[s.key])))
                     for s in running.values())
        correction = previous_error if tracking == "lag" else np.zeros(len(capacity))
        state = State(now,capacity,temp.copy(),soc.copy(),live,accrued.copy(),
                      None if tick else actions,caps,response,margin=margin, restore=restore and bool(response_mask.any()) and minute<terminal_minute)
        # Facility forecast error affects the first uncommitted minute only.
        reserve = .05 if headroom and tick and response[0] else 0.
        state.settled_it += correction + reserve if tick else 0.
        jobs = [Job(key,task.gpus,estimate(task),records[key]["deadline_s"],
                    records[key]["accept_s"] is not None)
                for key,task in waiting.items() if task.batch]
        timing = dict(build_s=0.,solve_s=0.,check_s=0.,solver_status="",phase_begin=start_clock)
        prior = plan.starts if plan is not None else ()
        if tick:
            state.settled_it = np.maximum(state.settled_it, -idle)
        if force_timeout == minute:
            deadline = start_clock
        optimization = method in ("plan_repair","joint_mpc","g0_candidate")
        # Immediate inference gets first access and is checked against committed controls.
        immediate = [t for t in arrivals if not t.batch]
        inference_starts = []
        inference_witness = None
        for task in sorted(immediate,key=lambda t:t.task_id):
            job = Job(task.task_id,task.gpus,estimate(task),records[task.task_id]["deadline_s"],True)
            for site in range(len(capacity)):
                start = Start(job.key,site,job.slots,now,now+job.duration)
                if not capacity_ok((*state.running,start),capacity):
                    continue
                if optimization:
                    if start.end > job.deadline + 1e-7:
                        continue
                    required = [j for j in jobs if j.required]
                    cached = [s for s in prior if s.key in {j.key for j in required}]
                    witness = fixed_plan(state,[*required,job],[*cached,start],deadline)
                    if witness is None:
                        continue
                    inference_witness = Plan(tuple(cached), witness.actions, witness.objective)
                inference_starts.append(start)
                state.running = (*state.running,start)
                break
            if not any(s.key == task.task_id for s in inference_starts):
                waiting.pop(task.task_id,None)

        if not deferral:
            jobs = [j for j in jobs if j.required or records[j.key]["arrival_s"] == now]
        backup = inference_witness
        if method == "joint_mpc" and backup is None and prior and perf_counter() < deadline - .30:
            required = [j for j in jobs if j.required]
            required_ids = {j.key for j in required}
            backup = fixed_plan(state,required,
                                [s for s in prior if s.key in required_ids and s.begin >= now],
                                min(deadline - .25, perf_counter() + .12))
        if method == "joint_mpc":
            timing["phase_begin"] = perf_counter()
            plan = joint_mpc(state,jobs,deadline,timing)
        elif method == "plan_repair":
            t = perf_counter()
            plan = repair(state,jobs,prior,deadline, reuse=repair_enabled)
            timing["solve_s"] += perf_counter()-t
        elif method == "g0_candidate":
            # Use the G0 EDF calendar and permit its original candidate allowance.
            from src.flexibility import deadline_calendar
            calendar = []
            busy = [(s.site,s.slots,s.end) for s in state.running]
            valid,_ = deadline_calendar(capacity,0,busy,[(j.key,j.slots,j.duration,j.deadline)
                                                         for j in jobs],now,calendar)
            proposed = [Start(key,site,slots,start,stop) for key,site,slots,start,stop in calendar]
            state.caps = caps + .10*response
            plan = fixed_plan(state,jobs,proposed,deadline) if valid else None
            state.caps = caps
        else:
            proposed = []
            for job in sorted(jobs,key=lambda j:(j.deadline,j.key)):
                for candidate in options(job,state):
                    if method == "fixed_reserve" and job.slots >= capacity[candidate.site]:
                        continue
                    if capacity_ok((*state.running,*proposed,candidate),capacity):
                        proposed.append(candidate)
                        break
            # Local scheduling is independent of facility feasibility.
            plan = Plan(tuple(proposed),None,())

        if optimization and (plan is None or perf_counter() >= deadline):
            plan = backup
        if optimization and plan is None:
            required_ids = {j.key for j in jobs if j.required}
            retained = tuple(s for s in prior if s.begin >= now and s.key in required_ids)
            known = [j for j in jobs if j.required]
            if perf_counter() < deadline:
                plan = fixed_plan(state,known,retained,deadline)

        starts = list(inference_starts)
        if plan is not None:
            for s in plan.starts:
                if not deferral and s.begin > now and records[s.key]["accept_s"] is None:
                    continue
                if records[s.key]["accept_s"] is None:
                    records[s.key]["accept_s"] = now
                if s.begin == now:
                    starts.append(s)

        if tick:
            estimated_load = load_profile(state,tuple(plan.starts) if plan else ())
            minute_prediction = estimated_load[:,0] - state.settled_it
            if plan is not None and plan.actions is not None:
                actions = plan.actions[:,:,0].copy()
            else:
                actions = np.empty((len(capacity),3))
                for site, profile in enumerate(estimated_load):
                    p = None
                    if not optimization and perf_counter() < deadline:
                        t = perf_counter()
                        p,_,s = solve(profile,caps,response,temp[site],soc[site],AMBIENT,state.margin,
                                      1.2,state.restore,time_limit=min(.15,max(0.,deadline-t)),no_export=True)
                        timing["solve_s"] += s
                    actions[site] = p[:3,0] if p is not None else fallback(
                        profile[0],caps[0],temp[site],soc[site],AMBIENT+state.margin,response[0],1.2)
        if not capacity_ok((*live,*starts),capacity):
            raise AssertionError("attempted execution exceeds capacity")
        for s in starts:
            task = waiting.pop(s.key)
            running[s.key] = s
            record = records[s.key]
            if record["accept_s"] is None:
                record["accept_s"] = now
            record.update(start_s=now,site=s.site,slots=s.slots)
            heapq.heappush(events,(now+task.observed_s,0,s.key))
        if plan is not None:
            plan.starts = tuple(s for s in plan.starts if s.begin > now and records[s.key]["accept_s"] is not None)
        decisions.append(dict(time_s=now,elapsed_s=perf_counter()-start_clock,
                              build_s=timing["build_s"],solve_s=timing["solve_s"],check_s=timing["check_s"],
                              solver_status=timing["solver_status"],fallback=plan is None,
                              plan_validated=optimization and plan is not None,
                              starts=[(s.key,s.site,float(s.begin),float(s.end),s.slots) for s in starts],
                              plan=[] if plan is None else [(s.key,s.site,float(s.begin),float(s.end),s.slots) for s in plan.starts],
                              actions=actions.tolist() if tick else None))
    return list(records.values()), controls, decisions, terminal
