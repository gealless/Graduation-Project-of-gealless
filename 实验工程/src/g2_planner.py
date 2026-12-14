"""Finite-window scheduling and facility control for the G2 replay."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from src.queue_control import AMBIENT, BAT_MAX, COOL_MAX, ETA, SOC_MAX, SOC_MIN, TEMP_LIMIT, TEMP_TARGET, solve
from src.flexibility import ACTIVE_INCREMENT_KW, AUX_KW, IDLE_GPU_KW

TOL = 1e-7


@dataclass(frozen=True)
class Job:
    key: str
    slots: int
    duration: float
    deadline: float
    required: bool = False


@dataclass(frozen=True)
class Start:
    key: str
    site: int
    slots: int
    begin: float
    end: float


@dataclass
class Plan:
    starts: tuple
    actions: np.ndarray
    objective: tuple


@dataclass
class State:
    now: float
    capacity: tuple
    temperature: np.ndarray
    soc: np.ndarray
    running: tuple
    settled_it: np.ndarray
    committed: object
    caps: np.ndarray
    response: np.ndarray
    margin: float = 2.
    restore: bool = True

    @property
    def clock(self):
        return int(self.now // 60) * 60


def options(job, state):
    times = [state.now, *range(state.clock + 60, int(job.deadline) + 1, 60)]
    return [Start(job.key, site, job.slots, t, t + job.duration)
            for t in times if t + job.duration <= job.deadline + TOL
            for site, cap in enumerate(state.capacity) if job.slots <= cap]


def power(start, clock, n):
    mins = clock + 60 * np.arange(n)
    overlap = np.maximum(0., np.minimum(start.end, mins + 60) - np.maximum(start.begin, mins))
    return overlap * (start.slots * ACTIVE_INCREMENT_KW + AUX_KW) / 60


def capacity_ok(starts, capacity):
    for site, limit in enumerate(capacity):
        changes = {}
        for s in starts:
            if s.site == site:
                changes[s.begin] = changes.get(s.begin, 0) + s.slots
                changes[s.end] = changes.get(s.end, 0) - s.slots
        used = 0
        for time in sorted(changes):
            used += changes[time]
            if used > limit:
                return False
    return True


def load_profile(state, starts):
    load = np.repeat((np.asarray(state.capacity) * IDLE_GPU_KW)[:, None], len(state.caps), axis=1)
    load[:, 0] += state.settled_it
    for start in (*state.running, *starts):
        load[start.site] += power(start, state.clock, len(state.caps))
    return load


def check(state, jobs, plan):
    """Independently propagate the chosen controls and verify the schedule."""
    known = {job.key: job for job in jobs}
    selected = {start.key for start in plan.starts}
    if len(selected) != len(plan.starts) or not selected <= known.keys():
        return False
    if any(job.required and job.key not in selected for job in jobs):
        return False
    for start in plan.starts:
        job = known[start.key]
        if not (0 <= start.site < len(state.capacity) and start.slots == job.slots
                and start.begin >= state.now and start.end <= job.deadline + TOL
                and abs(start.end - start.begin - job.duration) <= TOL):
            return False
    if not capacity_ok((*state.running, *plan.starts), state.capacity):
        return False
    if plan.actions.shape != (len(state.capacity), 3, len(state.caps)) or not np.isfinite(plan.actions).all():
        return False
    cool, charge, discharge = plan.actions.transpose(1, 0, 2)
    if state.committed is not None and not np.allclose(plan.actions[:, :, 0], state.committed, atol=TOL, rtol=0):
        return False
    if (min(cool.min(), charge.min(), discharge.min()) < -TOL or cool.max() > COOL_MAX + TOL
            or charge.max() > BAT_MAX + TOL or discharge.max() > BAT_MAX + TOL
            or np.any(charge[:, state.response] > TOL) or np.any(discharge[:, ~state.response] > TOL)):
        return False
    load = load_profile(state, plan.starts)
    grid = load + cool + charge - discharge
    if np.any(grid < -TOL) or np.any(grid > state.caps + TOL):
        return False
    t, soc = state.temperature.copy(), state.soc.copy()
    for k in range(len(state.caps)):
        t = .98*t + .02*(AMBIENT + state.margin) + .05*load[:, k] - .12*cool[:, k]
        soc += (ETA * charge[:, k] - discharge[:, k] / ETA) / 60
        if np.any(t > TEMP_LIMIT + TOL) or np.any(soc < SOC_MIN - TOL) or np.any(soc > SOC_MAX + TOL):
            return False
    return not state.restore or (np.all(t <= TEMP_TARGET + TOL) and np.all(soc >= 1.2 - TOL))


def score(state, actions, load, starts):
    cool, charge, discharge = actions.transpose(1, 0, 2)
    grid = load + cool + charge - discharge
    peak = grid[:, ~state.response].max(axis=1).sum() if (~state.response).any() else 0.
    return (-len(starts), (grid.sum() + .02*charge.sum() + .02*discharge.sum())/60 + .5*peak)


def fixed_plan(state, jobs, starts, deadline):
    if not capacity_ok((*state.running, *starts), state.capacity):
        return None
    load = load_profile(state, starts)
    actions = np.empty((len(state.capacity), 3, len(state.caps)))
    for site, profile in enumerate(load):
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return None
        temperature, soc = state.temperature[site], state.soc[site]
        offset = int(state.committed is not None)
        if offset:
            cool, charge, discharge = actions[site, :, 0] = state.committed[site]
            temperature = .98*temperature + .02*(AMBIENT+state.margin) + .05*profile[0] - .12*cool
            soc += (ETA*charge-discharge/ETA)/60
            grid = profile[0] + cool + charge - discharge
            if (temperature > TEMP_LIMIT+TOL or not SOC_MIN-TOL <= soc <= SOC_MAX+TOL
                    or not -TOL <= grid <= state.caps[0]+TOL):
                return None
        if offset < len(profile):
            p, _, _ = solve(profile[offset:], state.caps[offset:], state.response[offset:],
                            temperature, soc, AMBIENT, state.margin, 1.2, state.restore,
                            time_limit=min(.15, remaining), hard_cap=True, no_export=True)
            if p is None:
                return None
            actions[site, :, offset:] = p[:3]
    result = Plan(tuple(starts), actions, score(state, actions, load, starts))
    return result if check(state, jobs, result) else None


def repair(state, jobs, prior, deadline, *, reuse=True):
    ordered = sorted(jobs, key=lambda j: (not j.required, j.deadline, j.key))
    cached = {s.key: s for s in prior} if reuse else {}
    best = fixed_plan(state, [j for j in ordered if j.required],
                      [cached[j.key] for j in ordered if j.required and j.key in cached], deadline)
    for attempt in range(3):
        starts = []
        for job in ordered:
            candidates = options(job, state)
            old = cached.get(job.key)
            if attempt == 0 and old in candidates:
                candidates.remove(old)
                candidates.insert(0, old)
            if attempt == 2:
                candidates.sort(key=lambda s: (-s.begin, s.site))
            for start in candidates:
                if capacity_ok((*state.running, *starts, start), state.capacity):
                    starts.append(start)
                    break
        result = fixed_plan(state, ordered, starts, deadline)
        if result is not None and (best is None or result.objective < best.objective):
            best = result
        if (best is not None and -best.objective[0] == len(ordered)) or perf_counter() >= deadline:
            break
    return best


def joint_mpc(state, jobs, deadline, timing):
    if not jobs:
        started = perf_counter()
        result = fixed_plan(state, (), (), deadline - .05)
        timing["solve_s"] += perf_counter() - started
        timing["solver_status"] = "facility_lp" if result else "facility_no_plan"
        return result
    choices = []
    for job in jobs:
        if perf_counter() >= deadline - .15:
            timing["build_s"] += perf_counter() - timing["phase_begin"]
            timing["solver_status"] = "build_budget"
            return None
        choices.extend(options(job, state))
    n, sites, m = len(state.caps), len(state.capacity), len(choices)
    size = m + sites*(5*n + 1)
    lb, ub, cost = np.zeros(size), np.full(size, np.inf), np.zeros(size)
    ub[:m] = 1
    cost[:m] = -(sites * (len(state.caps)*2 + 2) + 1)
    rows, cols, values, lower, upper = [], [], [], [], []

    def add(items, lo=-np.inf, hi=np.inf):
        row = len(lower)
        for col, value in items:
            if value:
                rows.append(row)
                cols.append(col)
                values.append(value)
        lower.append(lo)
        upper.append(hi)

    grouped = {}
    for i, start in enumerate(choices):
        grouped.setdefault(start.key, []).append((i, 1.))
    for job in jobs:
        add(grouped.get(job.key, ()), int(job.required), 1)

    base = load_profile(state, ())
    controls = []
    for site in range(sites):
        if perf_counter() >= deadline - .15:
            timing["build_s"] += perf_counter() - timing["phase_begin"]
            timing["solver_status"] = "build_budget"
            return None
        shift = m + site*(5*n+1)
        c, ch, dis, temp, soc = np.arange(shift, shift+5*n).reshape(5, n)
        peak = shift+5*n
        controls.append([c, ch, dis])
        ub[c], ub[ch], ub[dis] = COOL_MAX, np.where(state.response, 0, BAT_MAX), np.where(state.response, BAT_MAX, 0)
        lb[temp], ub[temp], lb[soc], ub[soc] = -np.inf, TEMP_LIMIT, SOC_MIN, SOC_MAX
        cost[c], cost[ch], cost[dis], cost[peak] = 1/60, 1.02/60, -.98/60, .5
        if state.restore:
            ub[temp[-1]], lb[soc[-1]] = TEMP_TARGET, 1.2
        if state.committed is not None:
            for i, value in zip((c[0], ch[0], dis[0]), state.committed[site]):
                if not lb[i]-TOL <= value <= ub[i]+TOL:
                    return None
                lb[i] = ub[i] = value

        local = [(i, s) for i, s in enumerate(choices) if s.site == site]
        live = [s for s in state.running if s.site == site]
        # Sweep half-open occupancy intervals. At tied timestamps completions free slots first.
        edges = {}
        for i, s in local:
            edges.setdefault(s.begin, []).append((i, s.slots))
            edges.setdefault(s.end, []).append((i, -s.slots))
        for s in live:
            edges.setdefault(s.begin, []).append((-1, s.slots))
            edges.setdefault(s.end, []).append((-1, -s.slots))
        active, occupied = {}, 0
        for time in sorted(edges):
            for i, delta in edges[time]:
                if i == -1:
                    occupied += delta
                elif delta > 0:
                    active[i] = delta
                else:
                    active.pop(i)
            add(active.items(), hi=state.capacity[site]-occupied)

        load_terms = [[] for _ in range(n)]
        for i, s in local:
            kw = power(s, state.clock, n)
            cost[i] += kw.sum()/60
            for k in np.flatnonzero(kw):
                load_terms[k].append((i, kw[k]))
        for k in range(n):
            terms = load_terms[k]
            thermal = [(temp[k],1), (c[k],.12), *((i,-.05*w) for i,w in terms)]
            rhs = .02*(AMBIENT+state.margin)+.05*base[site,k]
            storage = [(soc[k],1), (ch[k],-ETA/60), (dis[k],1/(60*ETA))]
            energy = state.soc[site]
            if k:
                thermal.append((temp[k-1],-.98))
                storage.append((soc[k-1],-1))
                energy = 0.
            else:
                rhs += .98*state.temperature[site]
            add(thermal,rhs,rhs)
            add(storage,energy,energy)
            grid = [*terms,(c[k],1),(ch[k],1),(dis[k],-1)]
            add(grid,-base[site,k],state.caps[k]-base[site,k])
            if not state.response[k]:
                add([*grid,(peak,-1)],hi=-base[site,k])

    matrix = sparse.coo_matrix((values,(rows,cols)), shape=(len(lower),size)).tocsc()
    started = perf_counter()
    timing["build_s"] += started - timing["phase_begin"]
    remaining = deadline - started - .15
    if remaining <= 0:
        timing["solver_status"] = "build_budget"
        return None
    result = milp(cost, integrality=np.r_[np.ones(m), np.zeros(size-m)],
                  bounds=Bounds(lb,ub), constraints=LinearConstraint(matrix,lower,upper),
                  options={"time_limit": remaining, "mip_rel_gap": 0.})
    timing["solve_s"] += perf_counter()-started
    timing["solver_status"] = str(result.status)
    x = result.x
    if x is None or not np.allclose(x[:m], np.rint(x[:m]), atol=TOL, rtol=0):
        return None
    started = perf_counter()
    starts = tuple(s for s, value in zip(choices,x) if value > .5)
    actions = x[np.asarray(controls)]
    plan = Plan(starts, actions, score(state, actions, load_profile(state, starts), starts))
    valid = check(state, jobs, plan)
    timing["check_s"] += perf_counter()-started
    return plan if valid else None
