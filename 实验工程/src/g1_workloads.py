"""Prepare time-isolated workload inputs without running any controller."""
import csv
from collections import Counter, defaultdict
import hashlib
import math
import tarfile

import pandas as pd

from prepare_ali_join import TABLES, number, sha256

DAY = 86400
ARRIVAL = 270 * 60
HOURS = (0, 6, 12, 17)
SALT = "20261213"
TASK_FIELDS = ("task_id", "source_day", "arrival_s", "workload_class", "gpu_slots",
               "requested_gpu", "images", "runtime_s", "runtime_provenance", "deadline_s")


def rank(kind, identity):
    return hashlib.sha256(f"{SALT}:{kind}:{identity}".encode()).hexdigest()


def archive_rows(raw, table):
    member = f"pai_{table}_table.csv"
    with tarfile.open(raw / f"pai_{table}_table.tar.gz", "r|gz") as archive:
        entry = archive.next()
        if entry is None or entry.name != member or not entry.isfile():
            raise ValueError(f"unexpected archive member: {member}")
        with archive.extractfile(entry) as contents:
            for row in csv.DictReader((line.decode("utf-8") for line in contents), TABLES[table]):
                if None in row or None in row.values():
                    raise ValueError(f"wrong columns in {member}")
                yield row


def batch_days(raw, excluded):
    audit = Counter()
    jobs, conflicts = {}, set()
    for row in archive_rows(raw, "job"):
        audit["job_rows"] += 1
        submit = number(row["start_time"])
        if submit is None:
            audit["invalid_submit"] += 1
            continue
        shanghai = submit + 8 * 3600
        if 13 <= shanghai // DAY <= 73:
            identity = row["job_name"]
            if identity in excluded and shanghai // DAY >= 44:
                audit["g0_overlap_excluded"] += 1
            elif identity in jobs and jobs[identity] != shanghai:
                conflicts.add(identity)
            else:
                jobs[identity] = shanghai
    audit["ambiguous_jobs"] = len(conflicts)
    for identity in conflicts:
        jobs.pop(identity, None)

    first = {}
    for row in archive_rows(raw, "task"):
        audit["task_rows"] += 1
        identity = row["job_name"]
        if identity not in jobs:
            audit["job_outside_pool_or_unmatched"] += 1
            continue
        if row["status"] != "Terminated":
            audit["not_terminated"] += 1
            continue
        start, end, instances, gpu = (number(row[key]) for key in (
            "start_time", "end_time", "inst_num", "plan_gpu"
        ))
        submit = jobs[identity]
        if None in (start, end, instances, gpu) or not (
            20 <= end - start <= 900 and instances >= 1 and instances.is_integer()
            and 0 < gpu * instances <= 200 and start + 8 * 3600 >= submit
        ):
            audit["invalid_or_outside_runtime_gpu_scope"] += 1
            continue
        request = instances * gpu / 100
        candidate = (start, row["task_name"], end - start, request)
        if identity not in first or candidate < first[identity]:
            first[identity] = candidate
        audit["eligible_task_rows"] += 1

    days = defaultdict(list)
    for identity, (_, _, runtime, request) in first.items():
        day, second = divmod(jobs[identity], DAY)
        days[int(day)].append(task(f"ali:{identity}", int(day), second, "batch",
                                   request, 1, runtime, "observed_task_runtime"))
    audit["retained_jobs"] = len(first)
    return days, dict(audit)


def task(identity, day, second, kind, requested, images, runtime, provenance):
    return dict(zip(TASK_FIELDS, (identity, day, second, kind, math.ceil(requested),
                                  requested, images, runtime, provenance,
                                  second + (1800 if kind == "batch" else 90))))


def burst_days(path):
    days = defaultdict(list)
    all_arrivals, audit = Counter(), Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            audit["rows"] += 1
            day, second = divmod(int(row["Timestamp"]), DAY)
            if not 10 <= day <= 59:
                audit["outside_g1_days"] += 1
                continue
            all_arrivals[day] += 1
            prompt, output = int(row["Request tokens"]), int(row["Response tokens"])
            if output <= 0 or prompt < 0:
                audit["excluded_token_record"] += 1
                continue
            days[day].append(task(f"burst:{i}", day, second, "inference", 1, 1,
                                  2 + prompt / 500 + output / 25, "token_proxy"))
            audit["eligible"] += 1
    return days, dict(audit), dict(all_arrivals)


def gentd_splits(path):
    data = pd.read_csv(path)
    stamps = pd.to_datetime(data.gmt_create, errors="coerce")
    complete = list(pd.date_range(stamps.min().normalize() + pd.Timedelta(days=1),
                                  stamps.max().normalize() - pd.Timedelta(days=1), freq="d"))
    if len(complete) < 19:
        raise ValueError("GenTD26 has too few interior calendar dates")
    split = {day: "test" if day in complete[-4:] else "train" if day in complete[:14]
             else "validation" for day in complete}
    counts = Counter()
    eligible = defaultdict(list)
    first_day = complete[0]
    for row in data.itertuples():
        timestamp = stamps.loc[row.Index]
        date = timestamp.normalize()
        use = split.get(date)
        counts[(use or "outside_complete_days", row.predict_status)] += 1
        if use and row.predict_status == "SUCCEED" and math.isfinite(row.exec_time_seconds) and row.exec_time_seconds > 0:
            images = max(1, int(row.num_images_per_prompt)) if pd.notna(row.num_images_per_prompt) else 1
            arrival = (timestamp - first_day).total_seconds()
            work = task(f"gentd:{row.Index}", (date - first_day).days, arrival, "inference",
                        1, images, row.exec_time_seconds, "source_exec_time")
            eligible[use].append(work)
    audit = [{"split": use, "status": status, "arrivals": count}
             for (use, status), count in sorted(counts.items())]
    return dict(eligible), {day.date().isoformat(): use for day, use in split.items()}, audit


def candidate_windows(days, source, day_range):
    audit, selected = [], []
    for day in day_range:
        options = []
        for hour in HOURS:
            window_start = hour * 3600
            window = [row for row in days.get(day, ())
                      if window_start <= row["arrival_s"] < window_start + ARRIVAL]
            ordered = sorted(window, key=lambda row: (rank("task", row["task_id"]), row["task_id"]))
            retained = ordered[:len(ordered) // 8]
            first_30 = sum(row["arrival_s"] < window_start + 1800 for row in retained)
            info = {"source": source, "source_day": day, "start_hour": hour,
                    "eligible_before_sampling": len(window), "retained": len(retained),
                    "first_30": first_30, "qualified": len(retained) >= 50 and first_30 > 0}
            audit.append(info)
            if info["qualified"]:
                options.append((info, retained))
        if options:
            info, retained = min(options, key=lambda item: rank("window",
                                                                 f"{source}:{day}:{item[0]['start_hour']}"))
            selected.append((info, retained))
    selected.sort(key=lambda item: rank("day", f"{source}:{item[0]['source_day']}"))
    return selected, audit


def pair_events(left, right, prefix):
    pairs = []
    for (infer_info, infer), (batch_info, batch) in zip(left, right):
        identity = f"{prefix}-b{infer_info['source_day']:02d}-a{batch_info['source_day']:02d}"
        metadata = {"event_id": identity, "inference": infer_info, "batch": batch_info,
                    "first_30": infer_info["first_30"] + batch_info["first_30"],
                    "arrivals": len(infer) + len(batch)}
        normalized = []
        for info, rows in ((infer_info, infer), (batch_info, batch)):
            for row in rows:
                start = info["start_hour"] * 3600
                normalized.append({**row, "arrival_s": row["arrival_s"] - start,
                                   "deadline_s": row["deadline_s"] - start})
        pairs.append((metadata, sorted(normalized, key=lambda row: (row["arrival_s"], row["task_id"]))))
    return pairs


def stratify(pairs):
    if len(pairs) < 16:
        raise ValueError(f"not enough independent qualifying events: {len(pairs)}")
    ordered = sorted(pairs, key=lambda pair: (pair[0]["first_30"], pair[0]["arrivals"], pair[0]["event_id"]))
    selected, boundaries = [], []
    for index in range(4):
        lo, hi = index * len(ordered) // 4, (index + 1) * len(ordered) // 4
        stratum = ordered[lo:hi]
        boundaries.append({"stratum": index + 1, "candidates": len(stratum),
                           "first_30_min": stratum[0][0]["first_30"],
                           "first_30_max": stratum[-1][0]["first_30"]})
        for i in range(4):
            metadata, rows = stratum[(2 * i + 1) * len(stratum) // 8]
            selected.append(({**metadata, "stratum": index + 1, "stratum_sample": i + 1}, rows))
    return selected, boundaries


def mit_quality(path):
    data = pd.read_csv(path, usecols=["timestamp", "gpu_index", "power_draw_W", "utilization_gpu_pct"])
    valid = data[data.timestamp.notna() & data.gpu_index.notna()
                 & data.power_draw_W.between(0, 1e5) & data.utilization_gpu_pct.between(0, 100)]
    for gpu, samples in valid.groupby("gpu_index", sort=True):
        seconds = sorted({math.floor(x) for x in samples.timestamp if math.isfinite(x)})
        if not seconds:
            continue
        cuts = [i for i in range(1, len(seconds)) if seconds[i] - seconds[i-1] != 1]
        spans = [end - start for start, end in zip([0] + cuts, cuts + [len(seconds)])]
        if max(spans) >= 160:
            return {"gpu_index": int(gpu), "first_epoch_s": seconds[0], "last_epoch_s": seconds[-1],
                    "longest_segment_s": max(spans), "valid_seconds": len(seconds),
                    "windows": sum(max(0, (length - 32) // 4) for length in spans)}
    return None


def mit_split(raw, candidates, old_ids):
    passed, excluded = {}, []
    for item in candidates:
        path = raw / "mit" / item["file"]
        identity = item["file"].split("-")[0]
        if not path.is_file() or path.stat().st_size != item["expected_bytes"]:
            raise ValueError(f"missing or incomplete MIT file: {path.name}")
        quality = mit_quality(path)
        if quality is None:
            excluded.append({"job_id": identity, "file": path.name, "reason": "no_contiguous_160_s_gpu"})
        elif identity not in passed:
            passed[identity] = {**item, **quality, "job_id": identity, "sha256": sha256(path),
                                "g0_pilot": identity in old_ids}
    counts = (40, 8, 12, 20) if len(passed) >= 80 else (32, 8, 8, 16)
    if len(passed) < sum(counts):
        raise ValueError(f"only {len(passed)} qualifying MIT jobs")
    ordered = sorted(passed.values(), key=lambda row: (not row["g0_pilot"], rank("mit", row["job_id"])))
    partition = []
    start = 0
    for split, count in zip(("train", "validation", "calibration", "test"), counts):
        partition.extend({**row, "split": split} for row in ordered[start:start + count])
        start += count
    return partition, excluded, len(passed)
