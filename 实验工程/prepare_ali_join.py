"""Join a bounded Alibaba task sample to the documented job and workload tables."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
TABLES = {
    'task': ('job_name', 'task_name', 'inst_num', 'status', 'start_time',
             'end_time', 'plan_cpu', 'plan_mem', 'plan_gpu', 'gpu_type'),
    'job': ('job_name', 'inst_id', 'user', 'status', 'start_time', 'end_time'),
    'group_tag': ('inst_id', 'user', 'gpu_type_spec', 'group', 'workload'),
}


def archive_path(table):
    return RAW / f'pai_{table}_table.tar.gz'


def rows(table):
    member_name = f'pai_{table}_table.csv'
    with tarfile.open(archive_path(table), mode='r|gz') as archive:
        member = archive.next()
        if member is None or member.name != member_name or not member.isfile():
            raise ValueError(f'Unexpected member in {archive_path(table)}')
        with archive.extractfile(member) as source:
            for row in csv.DictReader((line.decode('utf-8') for line in source), TABLES[table]):
                if None in row or None in row.values():
                    raise ValueError(f'Unexpected columns in {member_name}')
                yield row


def number(value):
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def sample_tasks(limit):
    tasks = []
    keys = set()
    for row in rows('task'):
        if row['status'] != 'Terminated':
            continue
        start, end, instances, gpu = (number(row[key]) for key in (
            'start_time', 'end_time', 'inst_num', 'plan_gpu'))
        if None in (start, end, instances, gpu):
            continue
        if instances < 1 or not instances.is_integer() or not 20 <= end - start <= 900:
            continue
        if not 0 < gpu <= 200:
            continue
        key = row['job_name'], row['task_name'], start
        if key in keys:
            continue
        keys.add(key)
        tasks.append(dict(job_name=row['job_name'], task_name=row['task_name'],
                          task_start_s=start, observed_runtime_s=end - start,
                          instances=int(instances), gpu_per_instance=gpu / 100,
                          total_requested_gpu=instances * gpu / 100,
                          gpu_type=row['gpu_type'],
                          planned_cpu_percent=number(row['plan_cpu']),
                          planned_host_memory_gb=number(row['plan_mem'])))
        if len(tasks) >= limit:
            break
    return tasks


def collect_unique(table, key, wanted, fields):
    values, conflicts = {}, set()
    for row in rows(table):
        identity = row[key]
        if identity in wanted:
            item = tuple(row[field] for field in fields)
            if identity in values and values[identity] != item:
                conflicts.add(identity)
            values[identity] = item
    for identity in conflicts:
        del values[identity]
    return values, len(conflicts)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=5000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')

    tasks = sample_tasks(args.limit)
    jobs, ambiguous_jobs = collect_unique('job', 'job_name', {t['job_name'] for t in tasks},
                                          ('inst_id', 'start_time', 'status'))
    tags, ambiguous_tags = collect_unique('group_tag', 'inst_id', {j[0] for j in jobs.values()},
                                         ('workload',))
    joined = []
    audit = dict(sampled_task_rows=len(tasks), matched_job_rows=0, invalid_job_time_rows=0,
                 matched_tag_rows=0, nonempty_workload_rows=0, ambiguous_jobs=ambiguous_jobs,
                 ambiguous_tags=ambiguous_tags)
    for task in tasks:
        job = jobs.get(task['job_name'])
        if job is None:
            continue
        audit['matched_job_rows'] += 1
        inst_id, job_start, job_status = job
        submit = number(job_start)
        if submit is None or submit > task['task_start_s']:
            audit['invalid_job_time_rows'] += 1
            continue
        tag = tags.get(inst_id)
        audit['matched_tag_rows'] += int(tag is not None)
        label = tag[0].strip() if tag else ''
        audit['nonempty_workload_rows'] += int(bool(label))
        joined.append(dict(**task, job_submit_s=submit, job_status=job_status,
                           observed_wait_to_task_start_s=task['task_start_s'] - submit,
                           source_workload=label, workload_label_status='present' if label else 'unknown'))
    if not joined:
        raise ValueError('No valid task rows linked to job submission records')
    joined.sort(key=lambda t: (t['job_submit_s'], t['job_name'], t['task_name'], t['task_start_s']))

    output = ROOT / 'data' / 'derived' / f'ali_join_pilot_{args.limit}.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(joined[0]))
        writer.writeheader()
        writer.writerows(joined)
    temp.replace(output)
    audit.update(output=str(output.relative_to(ROOT)), output_rows=len(joined),
                 unique_jobs=len({t['job_name'] for t in joined}),
                 filtered_task_sample=True, source_workload_is_not_training_label=True,
                 sources={archive_path(table).name: sha256(archive_path(table)) for table in TABLES},
                 output_sha256=sha256(output))
    report = ROOT / 'reports' / f'ali_join_pilot_{args.limit}.json'
    report.write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
