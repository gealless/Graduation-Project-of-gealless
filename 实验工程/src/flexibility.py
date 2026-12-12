"""Paired mechanism replay and the scheduling-to-control input tables."""

import hashlib
import heapq
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.dispatch import joined_arrivals


DAY = 86400
FIRST_DAY, LAST_DAY = 18, 23
CAPACITY = (4, 4, 4)
PRICE = np.array([.15, .21, .18])
CARBON = np.array([.24, .12, .30])
IDLE_GPU_KW, ACTIVE_INCREMENT_KW, AUX_KW = .07, .17, .08
MODES = {'neither': (False, False), 'delay_only': (True, False),
         'split_only': (False, True), 'both': (True, True)}


def deadline_calendar(capacity, reserve, busy, jobs, now, schedule=None):
    """Find an EDF, non-preemptive witness using estimated release times.

    busy contains (site, slots, estimated_release). jobs contains
    (id, slots, estimated_duration, deadline). Failure is failure of this
    constructive schedule, not a proof of global infeasibility.
    """
    planned=list(busy)
    for identity,slots,duration,deadline in sorted(jobs,key=lambda job:(job[3],job[0])):
        candidates=[]
        for site,total in enumerate(capacity):
            if slots>total-reserve:
                continue
            times=sorted({now,*[finish for s,_,finish in planned if s==site and finish>=now]})
            for start in times:
                occupied=sum(g for s,g,finish in planned if s==site and finish>start)
                if occupied+slots<=total-reserve and start+duration<=deadline:
                    candidates.append((start+duration,site,start))
                    break
        if not candidates:
            return False,identity
        finish,site,start=min(candidates)
        planned.append((site,slots,finish))
        if schedule is not None:
            schedule.append((identity,site,slots,start,finish))
    return True,''


@dataclass(frozen=True)
class Task:
    submit: float
    observed_s: float
    gpus: int
    images: int
    batch: bool
    task_id: str

    @property
    def group(self):
        return self.batch, self.gpus if self.batch else self.images


def fit_estimates(tasks):
    groups, classes = {}, {}
    for task in tasks:
        groups.setdefault(task.group, []).append(task.observed_s)
        classes.setdefault(task.batch, []).append(task.observed_s)
    return ({key: tuple(np.quantile(values,[.5,.9])) for key, values in groups.items()},
            {key: tuple(np.quantile(values,[.5,.9])) for key, values in classes.items()})


def replay(tasks, estimates, start, end, delay, split, batch_sla, gain, overhead,
           capacity=CAPACITY, inference_reserve=0, admission_check=False, controller=None,
           retry_committed=False):
    if inference_reserve < 0 or inference_reserve > min(capacity):
        raise ValueError('Reserve must be between zero and per-site capacity')
    groups, classes = estimates
    tasks = {t.task_id: t for t in tasks}
    queue = []
    for t in tasks.values():
        heapq.heappush(queue, (t.submit, 2, t.task_id))
    for timestamp in range(start, end+1, 900):
        heapq.heappush(queue, (timestamp, 3, ''))
    if controller is not None:
        for timestamp in range(start, end+1, 60):
            heapq.heappush(queue, (timestamp, 4, ''))
    available = list(capacity)
    pending, running, records, snapshots = {}, {}, {}, []
    deferred = {}

    def estimate(t):
        return groups.get(t.group, classes[t.batch])

    def choose(t, now):
        candidates = []
        can_split = split and not t.batch and t.images >= 2 and t.images % 2 == 0
        for site, free in enumerate(available):
            for parts in ((1, 2) if can_split else (1,)):
                gpu = t.gpus * parts
                if gpu > free:
                    continue
                if t.batch and free-gpu < inference_reserve:
                    continue
                predicted, risk = estimate(t)
                if parts == 2:
                    predicted = predicted/(1+gain)+overhead
                    risk = risk/(1+gain)+overhead
                projected_finish = now + risk
                energy = (gpu*ACTIVE_INCREMENT_KW+AUX_KW)*predicted/3600
                score = (projected_finish > records[t.task_id]['deadline_s'],
                         energy*(PRICE[site]+CARBON[site]), projected_finish, site, parts)
                candidates.append((score, site, parts, gpu, predicted))
        ordered = sorted(candidates)
        if controller is not None and ordered and hasattr(controller,'select_candidate'):
            return controller.select_candidate(t,now,ordered,view(now,exclude=t.task_id))
        for candidate in ordered:
            if controller is None or controller.allow_start(t, now, candidate, view(now, exclude=t.task_id)):
                return candidate
        return None

    def view(now, exclude=None):
        busy, live = [], []
        for identity,(site,gpu) in running.items():
            row=records[identity]
            duration=estimate(tasks[identity])[1]
            if row['parts']==2:
                duration=duration/(1+gain)+overhead
            release=max(now+1,row['start_s']+duration)
            busy.append((site,gpu,release))
            live.append((identity,site,gpu,now,release))
        waiting=[(job.task_id,job.gpus,estimate(job)[1],records[job.task_id]['deadline_s'])
                 for job in pending.values() if job.task_id!=exclude]
        return busy,live,waiting

    def admission(t,now):
        busy,live,waiting=view(now)
        candidate=(t.task_id,t.gpus,estimate(t)[1],records[t.task_id]['deadline_s'])
        if controller is not None and controller.joint:
            return controller.allow_admission(t,now,(busy,live,[*waiting,candidate]))
        return deadline_calendar(capacity,inference_reserve,busy,[*waiting,candidate],now)[0]

    def launch(t, now, candidate):
        _, site, parts, gpu, predicted = candidate
        duration = t.observed_s if parts == 1 else t.observed_s/(1+gain)+overhead
        available[site] -= gpu
        running[t.task_id] = (site, gpu)
        row = records[t.task_id]
        if row['accept_s'] is None:
            row['accept_s'] = now
        row.update(start_s=now, site=site, parts=parts, gpu_slots=gpu,
                   estimated_service_s=predicted, status='running',
                   split_overhead_s=overhead if parts == 2 else 0.)
        heapq.heappush(queue, (now+duration, 0, t.task_id))
        if controller is not None:
            controller.launched(t.task_id,site,gpu,now)

    while queue and queue[0][0] <= end:
        now = queue[0][0]
        arrivals, snapshot, tick = [], False, False
        while queue and queue[0][0] == now:
            _, event, task_id = heapq.heappop(queue)
            if event == 0:
                site, gpu = running.pop(task_id)
                available[site] += gpu
                row = records[task_id]
                row.update(finish_s=now, status='on_time' if now <= row['deadline_s'] else 'late')
                if controller is not None:
                    controller.completed(task_id,now)
            elif event == 1:
                if task_id in pending:
                    del pending[task_id]
                    records[task_id]['status'] = 'expired'
                if task_id in deferred:
                    del deferred[task_id]
                    records[task_id].update(status='rejected', admission_rejected=True)
            elif event == 2:
                arrivals.append(tasks[task_id])
            elif event == 3:
                snapshot = True
            else:
                tick = True

        if tick:
            controller.observe(now)

        # Immediate inference gets first access at a tied timestamp.
        for t in sorted(arrivals, key=lambda t: (t.batch, t.task_id)):
            deadline = now + (batch_sla if t.batch else 90)
            records[t.task_id] = dict(task_id=t.task_id, block=int(now//DAY), batch=t.batch,
                submit_s=now, accept_s=None, start_s=None, finish_s=None, deadline_s=deadline,
                site=None, parts=None, gpu_slots=None, requested_gpu_slots=t.gpus,
                images=t.images, estimated_service_s=None, split_overhead_s=0.,
                reserve_blocked_events=0, admission_rejected=False, status='rejected')
            if t.batch and delay:
                if (admission_check or (controller is not None and controller.joint)) and not admission(t,now):
                    if (retry_committed and controller is not None and controller.joint
                            and controller.candidates[-1]['reason']=='committed_minute'):
                        deferred[t.task_id] = t
                        records[t.task_id].update(status='deferred', first_deferred_s=now)
                        heapq.heappush(queue,(deadline,1,t.task_id))
                        continue
                    records[t.task_id]['admission_rejected']=True
                    continue
                records[t.task_id].update(accept_s=now, status='waiting')
                pending[t.task_id] = t
                heapq.heappush(queue, (deadline, 1, t.task_id))
            else:
                candidate = choose(t, now)
                if candidate is not None:
                    launch(t, now, candidate)

        if tick and now<end:
            for t in sorted(deferred.values(),key=lambda t:(records[t.task_id]['deadline_s'],t.task_id)):
                row = records[t.task_id]
                if now+estimate(t)[1]<=row['deadline_s'] and admission(t,now):
                    row.update(accept_s=now,status='waiting')
                    pending[t.task_id] = t
                    del deferred[t.task_id]

        for t in sorted(pending.values(), key=lambda t: (records[t.task_id]['deadline_s'], t.task_id)):
            candidate = choose(t, now)
            if candidate is not None:
                launch(t, now, candidate)
                del pending[t.task_id]
            elif any(free>=t.gpus and free-t.gpus<inference_reserve for free in available):
                records[t.task_id]['reserve_blocked_events'] += 1

        if tick and now<end:
            controller.act(now,view(now))

        if snapshot:
            for task_id in sorted(pending.keys() | running.keys()):
                t, row = tasks[task_id], records[task_id]
                active = task_id in running
                gpu = row['gpu_slots'] if active else t.gpus
                remaining = (max(0., row['estimated_service_s']-(now-row['start_s']))
                             if active else estimate(t)[0])
                if active and remaining == 0:
                    tail = estimate(t)[1]
                    if row['parts']==2:
                        tail = tail/(1+gain)+overhead
                    remaining = max(1.,tail-(now-row['start_s']))
                snapshots.append(dict(time_s=now, task_id=task_id, state=row['status'],
                    site=row['site'], eligible_site_mask=(1 << row['site']) if active else sum(
                        1 << site for site,slots in enumerate(capacity) if slots>=t.gpus),
                    deadline_s=row['deadline_s'], overdue=now>=row['deadline_s'],
                    batch=t.batch, gpu_slots=gpu, remaining_service_est_s=remaining,
                    remaining_gpu_s=gpu*remaining))
    return pd.DataFrame(records.values()), pd.DataFrame(snapshots, columns=[
        'time_s','task_id','state','site','eligible_site_mask','deadline_s','overdue',
        'batch','gpu_slots','remaining_service_est_s','remaining_gpu_s'])


def power_and_accounting(tasks, start, end, capacity=CAPACITY):
    """Integrate task occupancy exactly, including fractional seconds across minutes."""
    minutes = (end-start)//60
    shape = (len(capacity), minutes, 2)
    energy = np.zeros(shape)
    by_class = {False: np.zeros(shape), True: np.zeros(shape)}
    tasks = tasks.copy()
    stop = tasks.finish_s.fillna(end)
    elapsed = (stop-tasks.start_s).fillna(0.)
    gpu = tasks.gpu_slots.fillna(0)
    tasks['kwh'] = elapsed*(gpu*ACTIVE_INCREMENT_KW+AUX_KW)/3600
    tasks['cost'] = tasks.kwh*tasks.site.map(dict(enumerate(PRICE))).fillna(0)
    tasks['carbon_kg'] = tasks.kwh*tasks.site.map(dict(enumerate(CARBON))).fillna(0)
    tasks['wait_s'] = tasks.start_s-tasks.submit_s
    for row in tasks.dropna(subset=['start_s']).itertuples():
        left = row.start_s
        right = row.finish_s if pd.notna(row.finish_s) else end
        site = int(row.site)
        for minute in range(int((left-start)//60), min(minutes, int(np.ceil((right-start)/60)))):
            base = start+minute*60
            duration = max(0., min(right,base+60)-max(left,base))
            components = duration*np.array([row.gpu_slots*ACTIVE_INCREMENT_KW,AUX_KW])/3600
            energy[site,minute] += components
            by_class[row.batch][site,minute] += components
    assert np.isclose(energy.sum(), tasks.kwh.sum(), rtol=1e-10, atol=1e-10)
    assert np.all(energy[:,:,0]*60 <= np.array(capacity)[:,None]*ACTIVE_INCREMENT_KW+1e-10)
    frame = pd.DataFrame(dict(site=np.repeat(np.arange(len(capacity)),minutes),
        minute_start_s=np.tile(np.arange(start,end,60),len(capacity)),
        idle_kw=np.repeat(np.array(capacity)*IDLE_GPU_KW,minutes),
        gpu_increment_kw=energy[:,:,0].ravel()*60, task_aux_kw=energy[:,:,1].ravel()*60,
        inference_increment_kw=by_class[False].sum(axis=2).ravel()*60,
        batch_increment_kw=by_class[True].sum(axis=2).ravel()*60))
    frame['it_kw'] = frame.idle_kw+frame.gpu_increment_kw+frame.task_aux_kw
    frame['it_kwh'] = frame.it_kw/60
    frame['cost'] = frame.it_kwh*frame.site.map(dict(enumerate(PRICE)))
    frame['carbon_kg'] = frame.it_kwh*frame.site.map(dict(enumerate(CARBON)))
    return tasks, frame


def summaries(tasks, power):
    power = power.copy()
    power['block'] = np.minimum(power.minute_start_s//DAY,LAST_DAY-1)
    system = power.groupby(['block','minute_start_s'],as_index=False).sum(numeric_only=True)
    rows = []
    for (block,batch), group in tasks.groupby(['block','batch']):
        trace = system[system.block.eq(block)]
        increment = 'batch_increment_kw' if batch else 'inference_increment_kw'
        row = dict(block=block, batch=batch, arrivals=len(group),
                   on_time_rate=group.status.eq('on_time').mean(), wait_p95_s=group.wait_s.quantile(.95),
                   peak_increment_kw=trace[increment].max(), peak_system_it_kw=trace.it_kw.max(),
                   kwh=group.kwh.sum(), cost=group.cost.sum(), carbon_kg=group.carbon_kg.sum())
        row.update({status:int(group.status.eq(status).sum()) for status in
                    ['on_time','rejected','late','expired','running','waiting']})
        assert sum(row[key] for key in ['on_time','rejected','late','expired','running','waiting'])==len(group)
        rows.append(row)
    return pd.DataFrame(rows)


def run(root, output, seed):
    events, audit = joined_arrivals(root)
    training = [Task(*row) for day in range(14) for row in events[day]]
    tasks = [Task(*row) for day in range(FIRST_DAY,LAST_DAY) for row in events[day]]
    estimates = fit_estimates(training)
    start, end = FIRST_DAY*DAY, LAST_DAY*DAY+3600
    config = dict(seed=seed, deterministic=True, diagnostics_days=[FIRST_DAY,LAST_DAY],
        observation_end_s=end, gpu_capacity=CAPACITY, price=PRICE.tolist(), carbon=CARBON.tolist(),
        idle_gpu_kw=IDLE_GPU_KW, active_increment_kw=ACTIVE_INCREMENT_KW, task_aux_kw=AUX_KW,
        batch_sla_s=[600,1800], inference_sla_s=90, gains=[.30,.55,.80], overhead_s=[0,2,8],
        runtime_quantiles=[.5,.9],
        runtime_estimate_groups=[[*key,value] for key,value in estimates[0].items()],
        fallback_estimates_s=[[key,value] for key,value in estimates[1].items()],
        source_audit=audit, source_sha256={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [root/'run.py',root/'src/dispatch.py',root/'src/flexibility.py']})
    (output/'flexibility_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    cases = [(sla,mode,.55,2) for sla in (1800,600) for mode in MODES]
    cases += [(1800,mode,gain,overhead) for mode in ('split_only','both')
              for gain in (.30,.55,.80) for overhead in (0,2,8) if (gain,overhead)!=(.55,2)]
    tables = []
    expected = {t.task_id:t.submit for t in tasks}
    for sla,mode,gain,overhead in cases:
        records, obligations = replay(tasks,estimates,start,end,*MODES[mode],sla,gain,overhead)
        assert records.set_index('task_id').submit_s.to_dict()==expected
        records,power = power_and_accounting(records,start,end)
        case = f'{sla}_{mode}_{gain:.2f}_{overhead}'
        folder = output/case
        folder.mkdir()
        records.to_csv(folder/'tasks.csv',index=False)
        power.to_csv(folder/'site_power.csv',index=False)
        obligations.to_csv(folder/'obligations.csv',index=False)
        table = summaries(records,power)
        tables.append(table.assign(batch_sla_s=sla,mode=mode,gain=gain,overhead_s=overhead))
    table = pd.concat(tables,ignore_index=True)
    table.to_csv(output/'flexibility_daily.csv',index=False)
    keys = ['block','batch','batch_sla_s']
    baseline = table[table['mode'].eq('neither')].set_index(keys)
    metrics = ['on_time_rate','wait_p95_s','peak_increment_kw','peak_system_it_kw','kwh','cost','carbon_kg']
    paired = table.join(baseline[metrics].add_suffix('_baseline'),on=keys)
    for metric in metrics:
        paired[f'delta_{metric}'] = paired[metric]-paired[f'{metric}_baseline']
    paired.to_csv(output/'flexibility_paired.csv',index=False)
    effects = []
    for mode, reference, effect in [('delay_only','neither','delay_without_split'),
                                    ('split_only','neither','split_without_delay'),
                                    ('both','delay_only','split_with_delay'),
                                    ('both','split_only','delay_with_split')]:
        join_keys = keys+(['gain','overhead_s'] if reference=='split_only' else [])
        reference_table = table[table['mode'].eq(reference)].set_index(join_keys)
        comparison = table[table['mode'].eq(mode)].join(
            reference_table[metrics].add_suffix('_reference'), on=join_keys,
            validate='many_to_one')
        for metric in metrics:
            comparison[f'delta_{metric}'] = comparison[metric]-comparison[f'{metric}_reference']
        effects.append(comparison.assign(effect=effect,reference=reference))
    pd.concat(effects,ignore_index=True).to_csv(output/'flexibility_effects.csv',index=False)
