"""Check the frozen G1 package and optionally verify all reconstructed source-data hashes."""
import argparse
import csv
from collections import Counter
import json
import math
from pathlib import Path

from prepare_ali_join import sha256
from prepare_g1 import REPORT
from src.g1_protocol import protocol, read_json, scenario_matrix
from src.g1_workloads import ARRIVAL, HOURS, TASK_FIELDS

KEY_FILES = ("manifest.json", "source-lock.json", "mit-candidates.json",
             "mit-split.json", "audit.json", "cases.json")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_tasks(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ()) == TASK_FIELDS, f"task schema: {path}")
        rows = list(reader)
    identifiers = {row["task_id"] for row in rows}
    require(len(rows) == len(identifiers), f"repeated task identifier: {path}")
    for row in rows:
        kind = row["workload_class"]
        demand, start, duration = map(float, (row["requested_gpu"], row["arrival_s"], row["runtime_s"]))
        require(kind in ("inference", "batch"), f"unexpected class: {row}")
        require(all(map(math.isfinite, (demand, start, duration))) and duration > 0 and start >= 0,
                f"invalid workload numeric fields: {row}")
        require(0 < demand <= 2 and int(row["gpu_slots"]) == math.ceil(demand), f"GPU rounding: {row}")
        require(float(row["deadline_s"]) == start + (90 if kind == "inference" else 1800), f"duration or SLA: {row}")
    return rows, identifiers


def smoke_development(package):
    from queue_control_pilot import experiment
    from src.flexibility import Task, fit_estimates

    def load(event):
        rows, _ = read_tasks(package / event["file"])
        return [Task(float(row["arrival_s"]), float(row["runtime_s"]), int(row["gpu_slots"]),
                     int(row["images"]), row["workload_class"] == "batch", row["task_id"])
                for row in rows]

    events = sorted(read_json(package / "manifest.json")["development"],
                    key=lambda row: (row["arrivals"], row["event_id"]))
    require(len(events) >= 2, "development smoke requires two distinct events")
    selected = events[0]
    training = [task for event in events[1:] for task in load(event)]
    tasks = load(selected)
    records, _, trace, _ = experiment(tasks, fit_estimates(training), 0, "local", "nominal",
                                      response=30, recovery=240, followup=120,
                                      controller_options={"no_export": True})
    require(len(records) == len(tasks) and len(trace) == 3 * 390, "development smoke coverage")
    return {"event_id": selected["event_id"], "training_events": len(events) - 1,
            "tasks": len(records), "site_minutes": len(trace), "passed": True}


def verify(package, *, full=False, raw=None, reference=None):
    manifest = read_json(package / "manifest.json")
    formal, development = manifest["formal"], manifest["development"]
    require(manifest["protocol"] == json.loads(json.dumps(protocol())), "unexpected protocol")
    require(Counter(row["stratum"] for row in formal) == {i: 4 for i in range(1, 5)}, "formal strata")
    for category, span in (("inference", (range(20, 60), range(10, 20))),
                           ("batch", (range(44, 74), range(13, 44)))):
        used = set()
        for events, scope in zip((formal, development), span):
            for event in events:
                info = event[category]
                day = info["source_day"]
                require(day in scope and day not in used, f"reused or out-of-range source day: {category} {day}")
                require(info["start_hour"] in HOURS and info["retained"] == info["eligible_before_sampling"] // 8
                        and info["retained"] >= 50 and info["first_30"] > 0, f"invalid source window: {event}")
                used.add(day)
    for event in formal + development:
        counts = [event[k]["retained"] for k in ("inference", "batch")]
        first = [event[k]["first_30"] for k in ("inference", "batch")]
        require(event["arrivals"] == sum(counts) and event["first_30"] == sum(first), f"event counts: {event}")
    require(len({event["event_id"] for event in formal + development}) == len(formal) + len(development),
            "repeated event ID")

    cases = read_json(package / "cases.json")
    require(cases == scenario_matrix(formal), "case matrix differs")
    counts = Counter(row["kind"] for row in cases)
    require(counts == {"reference": 16, "primary": 240, "ablation": 240, "stress": 24}
            and counts == manifest["case_counts"], "case counts")
    require(len({row["case_id"] for row in cases}) == len(cases), "repeated case ID")
    require(manifest["weather_rows"] == 2016, "UK aligned row count")
    audit = read_json(package / "audit.json")
    coverage = audit["uk_coverage"]
    require(len(coverage) == 3 and {s["carbon_region"] for s in coverage} == {2, 3, 13}, "UK sites")
    require(all((s["price_hours"], s["weather_hours"], s["carbon_half_hours"]) == (672, 672, 1344)
                for s in coverage), "UK coverage")

    mit = read_json(package / "mit-split.json")
    roles = Counter(row["split"] for row in mit)
    expected = dict(zip(("train", "validation", "calibration", "test"),
                        (40, 8, 12, 20) if len(mit) == 80 else (32, 8, 8, 16)))
    require(roles == expected == manifest["mit_roles"] and len({row["job_id"] for row in mit}) == len(mit),
            "unexpected count or repeated job in MIT splits")
    for row in mit:
        require((not row["g0_pilot"] or row["split"] == "train")
                and row["longest_segment_s"] >= 160 and row["windows"] > 0, "MIT quality or pilot leakage")
    if full:
        seen, dispatch_ids = set(), set()
        for components in manifest["dispatch"].values():
            for item in components.values():
                path = package / item["file"]
                rows, ids = read_tasks(path)
                require(len(rows) == item["rows"] and sha256(path) == item["sha256"]
                        and not dispatch_ids.intersection(ids), f"dispatch mismatch or overlap: {path}")
                dispatch_ids.update(ids)
        for event in formal + development:
            path = package / event["file"]
            rows, ids = read_tasks(path)
            require(sha256(path) == event["sha256"] and not seen.intersection(ids),
                    f"event has repeated tasks or invalid hash: {path}")
            seen.update(ids)
            if event in formal:
                require(not dispatch_ids.intersection(ids), f"formal event reused a development task: {path}")
            for row in rows:
                kind = row["workload_class"]
                require(float(row["arrival_s"]) < ARRIVAL and int(row["source_day"]) == event[kind]["source_day"],
                        f"event window boundary or source day: {path}")
            require(Counter(row["workload_class"] for row in rows) ==
                    {kind: event[kind]["retained"] for kind in ("inference", "batch")}, f"event counts: {path}")
            first_counts = Counter(row["workload_class"] for row in rows if float(row["arrival_s"]) < 1800)
            require(first_counts == {kind: event[kind]["first_30"] for kind in ("inference", "batch")},
                    f"event first 30 minutes: {path}")
        require(sha256(package / "uk-hourly.csv") == manifest["weather_sha256"], "UK hourly output hash")
        lock = read_json(package / "run.json")
        require(all(sha256(package / file) == digest for file, digest in lock["derived_files"].items()),
                "derived file hashes")
    if raw is not None:
        lock = read_json(package / "source-lock.json")
        for name, source in lock.items():
            path = raw / name
            require(path.stat().st_size == source["bytes"] and sha256(path) == source["sha256"], f"source: {name}")
        for row in read_json(package / "mit-candidates.json"):
            path = raw / "mit" / row["file"]
            require(path.stat().st_size == row["expected_bytes"] and sha256(path) == row["sha256"],
                    f"MIT input: {path}")
    if reference is not None:
        for name in KEY_FILES:
            require(sha256(package / name) == sha256(reference / name), f"frozen product differs: {name}")
    return {"passed": True, "formal_events": len(formal), "development_events": len(development),
            "cases": dict(counts), "mit_jobs": dict(roles), "full": full, "raw_verified": raw is not None,
            "reference_matched": reference is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", nargs="?", type=Path, default=REPORT)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--smoke-development", action="store_true")
    args = parser.parse_args()
    result = verify(args.package, full=args.full, raw=args.data_dir, reference=args.reference)
    if args.smoke_development:
        result["development_smoke"] = smoke_development(args.package)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
