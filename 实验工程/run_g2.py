"""Run paired development experiments from the frozen G1 package."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from prepare_ali_join import sha256
from src.flexibility import Task, fit_estimates
from src.g2_replay import replay
from src.g1_protocol import METHODS, read_json, write_csv
from src.g1_sources import write_json
from verify_g1 import read_tasks


def load(package, event):
    path = package / event["file"]
    if sha256(path) != event["sha256"]:
        raise ValueError(f"event hash differs: {path}")
    rows, _ = read_tasks(path)
    return [Task(float(row["arrival_s"]), float(row["runtime_s"]), int(row["gpu_slots"]),
                 int(row["images"]), row["workload_class"] == "batch", row["task_id"]) for row in rows]


def summarize(rows, controls, decisions, terminal, duration, cap, *, terminal_minute=None, last_response=None):
    result = dict(arrivals=len(rows))
    for name in ("inference", "batch"):
        subset = [r for r in rows if r["batch"] == (name == "batch")]
        result[name+"_arrivals"] = len(subset)
        result[name+"_on_time"] = sum(r["finish_s"] is not None and r["finish_s"] <= r["deadline_s"] for r in subset)
    result["rejected"] = sum(r["accept_s"] is None for r in rows)
    result["accepted_violations"] = sum(r["accept_s"] is not None and
        (r["finish_s"] is None or r["finish_s"] > r["deadline_s"]) for r in rows)
    cutoff = 60*(terminal_minute if terminal_minute is not None else (duration+240 if duration else 390))
    recovery_start = duration if last_response is None else last_response
    result["due_recovery_violations"] = sum(r["accept_s"] is not None and r["accept_s"] <= cutoff
        and r["deadline_s"] <= cutoff and (r["finish_s"] is None or r["finish_s"] > r["deadline_s"])
        for r in rows)
    result["shortfall_wh"] = sum(max(0.,r["grid_kw"]-cap)*1000/60 for r in controls if r["responding"])
    result["max_response_gap_kw"] = max((max(0.,r["grid_kw"]-cap) for r in controls if r["responding"]), default=0.)
    result["recovery_peak_kw"] = max((sum(r["grid_kw"] for r in controls[i:i+3])
        for i in range(recovery_start*3,cutoff//60*3,3)),default=0.) if duration else 0.
    result["temperature_max_c"] = max(r["temperature_c"] for r in controls)
    result["soc_min_kwh"] = min(r["soc_kwh"] for r in controls)
    result["grid_min_kw"] = min(r["grid_kw"] for r in controls)
    result["terminal_temp_c"] = float(max(terminal[0]))
    result["terminal_soc_kwh"] = float(min(terminal[1]))
    result["energy_kwh"] = sum(r["grid_kw"] for r in controls)/60
    result["fallbacks"] = sum(d["fallback"] for d in decisions)
    elapsed = np.array([d["elapsed_s"] for d in decisions])
    result.update(p50_s=float(np.quantile(elapsed,.5)),p95_s=float(np.quantile(elapsed,.95)),
                  max_s=float(max(elapsed)),over_budget=int(sum(elapsed>1.)),
                  decisions=len(decisions), build_s=sum(d["build_s"] for d in decisions),
                  solve_s=sum(d["solve_s"] for d in decisions), check_s=sum(d["check_s"] for d in decisions),
                  solver_timeouts=sum(d["solver_status"]=="1" for d in decisions))
    return result


def run_case(spec):
    output, event, tasks, estimation, method,duration,restore,tracking = spec
    label = f"{event}-{method}-{duration}m" + ("" if restore else "-no-recovery")
    label += "" if tracking == "lag" else f"-{tracking}"
    path = output / label
    path.mkdir()
    rows, controls, decisions, terminal = replay(tasks, estimation, method, duration,
                                                  restore=restore, tracking=tracking)
    for filename, records in (("tasks.csv",rows),("control.csv",controls),("decisions.csv",decisions)):
        write_csv(path/filename,records,records[0])
    return dict(event=event,method=method,duration=duration,restore=restore,tracking=tracking,
                **summarize(rows,controls,decisions,terminal,duration,.85))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    manifest = read_json(args.package/"manifest.json")
    frozen = Path(__file__).resolve().parent/"reports/figures/g1-data-protocol/manifest.json"
    if sha256(args.package/"manifest.json") != sha256(frozen):
        raise ValueError("expected frozen G1 manifest")
    events = sorted(manifest["development"],key=lambda e:(e["arrivals"],e["event_id"]))
    datasets = {e["event_id"]:load(args.package,e) for e in events}
    args.output.mkdir(parents=True)
    specs = []
    for event in (events[:1] if args.smoke else events):
        eid = event["event_id"]
        estimates = fit_estimates([task for name,data in datasets.items() if name!=eid for task in data])
        def add(method,duration,restore=True,tracking="lag"):
            specs.append((args.output,eid,datasets[eid],estimates,method,duration,restore,tracking))
        add("local",0)
        for duration in ((60,) if args.smoke or event not in (events[0],events[-1]) else (30,60,120)):
            for method in (("plan_repair",) if args.smoke else METHODS):
                add(method,duration)
        if not args.smoke and event == events[0]:
            add("plan_repair",60,False)
            add("plan_repair",60,True,"ideal")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_case,specs):
            results.append(result)
            print(result["event"],result["method"],result["duration"],flush=True)
    references = {r["event"]:r for r in results if r["duration"]==0}
    for row in results:
        reference = references[row["event"]]
        service = all(row[k+"_on_time"] >= reference[k+"_on_time"]-.02*row[k+"_arrivals"]-1e-12
                      for k in ("inference","batch"))
        row["service_pass"] = service
        row["response_pass"] = bool(service and row["max_response_gap_kw"]<=1e-7 and
            row["grid_min_kw"]>=-1e-7 and row["temperature_max_c"]<=27+1e-7 and row["soc_min_kwh"]>=.4-1e-7
            and row["terminal_temp_c"]<=25.5+1e-7 and row["terminal_soc_kwh"]>=1.2-1e-7
            and row["due_recovery_violations"]==0) if row["duration"] else None
    write_csv(args.output/"summary.csv",results,results[0])
    write_json(args.output/"protocol.json",dict(git_sha=subprocess.check_output(["git","rev-parse","HEAD"],
        cwd=Path(__file__).resolve().parent,text=True).strip(),manifest_sha256=sha256(frozen),
        cap_kw=.85,cases=len(results),workers=args.workers,split="development",
        estimation="leave_one_development_event_out"))


if __name__=="__main__":
    main()
