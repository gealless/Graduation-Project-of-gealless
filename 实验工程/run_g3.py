"""Run the G1 case matrix with resumable, case-level G3 outputs."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess

from prepare_ali_join import sha256
from run_g2 import load, summarize
from src.flexibility import fit_estimates
from src.g2_replay import replay, response_profile
from src.g1_protocol import METHODS, read_json, write_csv
from src.g1_sources import write_json

FROZEN = Path(__file__).resolve().parent / "reports/figures/g1-data-protocol"


def stress_inputs(tasks, variant):
    settings = {}
    if variant == "consecutive":
        settings["segments"] = [(0, 60), (90, 150)]
    elif variant == "hot":
        settings.update(initial_temp=26.5, ambient_error=2.)
    elif variant == "low_soc":
        settings["initial_soc"] = .5
    elif variant == "timeout":
        settings["force_timeout"] = 10
    elif variant == "duration_error":
        tasks = [replace(task, observed_s=1.25*task.observed_s) for task in tasks]
    elif variant == "inference_burst":
        early = sorted((t for t in tasks if not t.batch and t.submit < 1800),
                       key=lambda t: (t.submit,t.task_id))
        tasks = [*tasks, *(replace(t,task_id=t.task_id+":burst") for t in early[3::4])]
    return tasks, settings


def case_run(spec):
    root, case, event, tasks, estimates, method, rates = spec
    path = root / (case["case_id"] + "-" + method)
    path.mkdir(exist_ok=True)
    done = path / "result.json"
    if done.exists():
        return read_json(done)
    kind, variant = case["kind"], case.get("variant")
    cap = case["cap_kw"] if case["cap_kw"] is not None else 1.9
    duration = case["response_minutes"]
    tasks, settings = stress_inputs(tasks, variant if kind in ("stress","stress_reference") else None)
    if kind == "stress_reference":
        settings.pop("segments", None)
        settings.pop("force_timeout", None)
    if kind == "ablation":
        settings.update({
            "no_plan_repair": {"repair_enabled": False},
            "no_thermal_margin": {"margin": 0.},
            "no_power_headroom": {"headroom": False},
            "no_deferral": {"deferral": False},
            "no_tracking": {"tracking": "none"},
        }[variant])
    rows, controls, decisions, terminal = replay(tasks,estimates,method,duration,cap,**settings)
    mask, _, cutoff = response_profile(duration,cap,390,240,settings.get("segments"))
    result = summarize(rows,controls,decisions,terminal,duration,cap,terminal_minute=cutoff,
                       last_response=max((i+1 for i, active in enumerate(mask) if active), default=0))
    start = datetime.fromisoformat(event["accounting_start_utc"])
    result["cost_gbp"] = 0.
    result["carbon_kg"] = 0.
    for row in controls:
        hour = (start + timedelta(minutes=row["minute"])).replace(minute=0).isoformat()
        price, carbon = rates[hour,row["site"]]
        result["cost_gbp"] += row["grid_kw"]*price/60
        result["carbon_kg"] += row["grid_kw"]*carbon/60
    for name, records in (("tasks",rows),("control",controls),("decisions",decisions)):
        write_csv(path/(name+".csv"),records,records[0])
    result.update(case_id=case["case_id"], event=event["event_id"], stratum=event.get("stratum"),
                  kind=kind, variant=variant, method=method, duration=duration, cap_kw=case["cap_kw"])
    write_json(done,result)
    return result


def finalize(root, results):
    refs = {(r["event"],r.get("variant")):r for r in results if r["kind"] in ("reference","stress_reference")}
    for row in results:
        if row["kind"] in ("reference","stress_reference"):
            row.update(service_pass=None,response_pass=None,sustained_reduction_kw_by_site=None)
            continue
        reference = refs[row["event"], row["variant"] if row["kind"]=="stress" else None]
        service = all(row[k+"_on_time"] >= reference[k+"_on_time"]-.02*row[k+"_arrivals"]-1e-12
                      for k in ("inference","batch"))
        row["service_pass"] = service
        row["response_pass"] = bool(service and row["max_response_gap_kw"]<=1e-7
            and row["grid_min_kw"]>=-1e-7 and row["temperature_max_c"]<=27+1e-7
            and row["soc_min_kwh"]>=.4-1e-7 and row["terminal_temp_c"]<=25.5+1e-7
            and row["terminal_soc_kwh"]>=1.2-1e-7 and row["due_recovery_violations"]==0)
        with (root/(reference["case_id"]+"-local")/"control.csv").open(newline="") as stream:
            mask,_,_ = response_profile(row["duration"],row["cap_kw"],390,240,
                [(0,60),(90,150)] if row["variant"]=="consecutive" else None)
            readings = [r for r in csv.DictReader(stream) if mask[int(r["minute"])]]
        row["sustained_reduction_kw_by_site"] = [
            min(float(r["grid_kw"])-row["cap_kw"] for r in readings if int(r["site"])==site)
            for site in range(3)]
    write_csv(root/"summary.csv",results,results[0])
    primary = {}
    for row in results:
        if row["kind"] == "primary":
            primary.setdefault((row["event"],row["method"],row["duration"]), []).append(row)
    frontier = []
    for (event,method,duration), rows in sorted(primary.items()):
        passing = [row for row in rows if row["response_pass"]]
        best = min(passing,key=lambda row:row["cap_kw"]) if passing else None
        frontier.append(dict(event=event,method=method,duration=duration,stratum=rows[0]["stratum"],
                             passing_caps_kw=sorted(row["cap_kw"] for row in passing),
                             best_cap_kw=best["cap_kw"] if best else None,
                             sustained_reduction_kw_by_site=best["sustained_reduction_kw_by_site"] if best else None))
    if frontier:
        write_csv(root/"frontier.csv",frontier,frontier[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--development",action="store_true")
    args = parser.parse_args()
    for name in ("manifest.json","cases.json"):
        if sha256(args.package/name) != sha256(FROZEN/name):
            raise ValueError(f"frozen input differs: {name}")
    manifest = read_json(FROZEN/"manifest.json")
    dev = {event["event_id"]:load(args.package,event) for event in manifest["development"]}
    if sha256(args.package/"uk-hourly.csv") != manifest["weather_sha256"]:
        raise ValueError("frozen external accounting data differ")
    rates = {}
    with (args.package/"uk-hourly.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            index = ("london","manchester","edinburgh").index(row["site"])
            rates[row["timestamp_utc"],index] = tuple(float(row[k]) for k in ("price_gbp_per_kwh","carbon_kg_per_kwh"))
    args.output.mkdir(parents=True,exist_ok=True)
    protocol = dict(development=args.development,git_sha=subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=FROZEN,text=True).strip(),
        source={name:sha256(args.package/name) for name in ("manifest.json","cases.json","uk-hourly.csv")},
        code={name:sha256(Path(__file__).resolve().parent/name) for name in
              ("run_g3.py","src/g2_replay.py","src/g2_planner.py","run_g2.py")})
    lock = args.output/"protocol.json"
    if lock.exists() and read_json(lock)!=protocol:
        raise ValueError("cannot resume with changed inputs or code")
    write_json(lock,protocol)
    specs = []
    cases = read_json(FROZEN/"cases.json")
    events = {event["event_id"]:event for event in manifest["formal"]}
    if args.development:
        event = dict(min(manifest["development"],key=lambda x:x["arrivals"]),
                     accounting_start_utc="2024-01-01T12:00:00+00:00")
        key = event["event_id"]
        events = {key:event}
        cases = [dict(case_id=key+"-reference",event_id=key,kind="reference",response_minutes=0,cap_kw=None),
                 dict(case_id=key+"-primary",event_id=key,kind="primary",response_minutes=60,cap_kw=.85),
                 dict(case_id=key+"-consecutive",event_id=key,kind="stress",variant="consecutive",response_minutes=60,cap_kw=.85)]
    dataset = {key:dev[key] if key in dev else load(args.package,event) for key,event in events.items()}
    estimates = {key:fit_estimates([task for k, rows in dev.items() if k!=key for task in rows]) for key in events}
    stress_refs = []
    for case in cases:
        key = case["event_id"]
        if case["kind"]=="stress":
            stress_refs.append(dict(case_id=case["case_id"]+"-reference",event_id=key,
                kind="stress_reference",variant=case["variant"],response_minutes=0,cap_kw=None))
    cases = [*cases,*stress_refs]
    cases.sort(key=lambda x: (x["kind"] not in ("reference","stress_reference"),x["case_id"]))
    for case in cases:
        key = case["event_id"]
        kind = case["kind"]
        methods = ("local",) if kind in ("reference","stress_reference") else (
            ("joint_mpc","plan_repair") if args.development else METHODS if kind=="primary" else ("plan_repair",))
        specs.extend((args.output,case,events[key],dataset[key],estimates[key],method,rates) for method in methods)
    print(f"cases: {len(specs)}",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(case_run,spec) for spec in specs]
        for count, future in enumerate(as_completed(futures),1):
            future.result()
            if args.development or count % 20 == 0 or count == len(specs):
                print(f"{count}/{len(specs)}",flush=True)
        finalize(args.output,[f.result() for f in futures])


if __name__ == "__main__":
    main()
