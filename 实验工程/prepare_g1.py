"""Build the frozen G1 data package from official sources and verify its identity."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from importlib.metadata import version
import json
import platform
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

import prepare_ali_join as pilot
from src.g1_protocol import aligned_weather, protocol, read_json, scenario_matrix, write_csv
from src.g1_sources import (ALI, BURST_ARCHIVE, BURST_HASH, BURST_RAW, GENTD, START, burst_csv,
                            exogenous_urls, fetch, fetch_external, write_json)
from src.g1_workloads import (DAY, TASK_FIELDS, batch_days, burst_days, candidate_windows,
                              gentd_splits, mit_split, pair_events, stratify)

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports/figures/g1-data-protocol"
BASELINE = ROOT / "reports/figures/g0-baseline/inputs.json"
G0 = "b552d630a32546471a6a28da794c4268498994bd"


def fetch_burst(raw):
    path = raw / "BurstGPT_1.csv"
    try:
        fetch(BURST_ARCHIVE, path, digest=BURST_HASH, size=50853373, transform=burst_csv)
    except RuntimeError:
        fetch(BURST_RAW, path, digest=BURST_HASH, size=50853373)
    return path


def prepare_pilot(raw, digest):
    path = raw / "ali_join_pilot_5000.csv"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            script = Path(tmp) / "prepare_ali_join.py"
            script.write_bytes((ROOT / script.name).read_bytes())
            source = Path(tmp) / "data/raw"
            source.mkdir(parents=True)
            for table in pilot.TABLES:
                name = f"pai_{table}_table.tar.gz"
                (source / name).hardlink_to(raw / name)
            subprocess.run([sys.executable, "-B", str(script)], check=True)
            generated = Path(tmp) / "data/derived" / path.name
            if pilot.sha256(generated) != digest:
                raise ValueError("rebuilt G0 Alibaba exclusion data hash differs")
            generated.replace(path)
    if pilot.sha256(path) != digest:
        raise ValueError("G0 Alibaba exclusion data hash differs")


def sources(raw, inventory, bootstrap):
    g0 = read_json(BASELINE)
    original = g0["inputs"]
    lock = {} if bootstrap else read_json(inventory / "source-lock.json")
    files = {
        "gentd.csv": (GENTD, "data/raw/gentd.csv"),
        **{f"pai_{kind}_table.tar.gz": (ALI + f"pai_{kind}_table.tar.gz",
                                      f"data/raw/pai_{kind}_table.tar.gz") for kind in pilot.TABLES}
    }
    for name, (url, key) in files.items():
        convert = (lambda payload: base64.b64decode(json.loads(payload)["content"])) if name == "gentd.csv" else None
        fetch(url, raw / name, digest=original[key]["sha256"], size=original[key]["bytes"], transform=convert)
    prepare_pilot(raw, original["data/derived/ali_join_pilot_5000.csv"]["sha256"])
    fetch_burst(raw)
    fetch_external(raw, lock)
    candidates = read_json((raw if bootstrap else inventory) / "mit-candidates.json")

    def get_mit(row):
        fetch(row["url"], raw / "mit" / row["file"], size=row["expected_bytes"], digest=row["sha256"])

    if not bootstrap:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(get_mit, candidates))

    catalog = {name: url for name, (url, _) in files.items()}
    catalog.update(dict(exogenous_urls()))
    catalog.update({"BurstGPT_1.csv": BURST_ARCHIVE,
                    "ali_join_pilot_5000.csv": "generated:prepare_ali_join.py --limit 5000"})
    records = {name: {"url": url, "bytes": (raw / name).stat().st_size,
                      "sha256": pilot.sha256(raw / name)} for name, url in catalog.items()}
    if not bootstrap and records != lock:
        raise ValueError("source files differ from the frozen lock")
    return candidates, records, {row["file"].split("-")[0] for row in g0["mit_forecast_inputs"]}


def write_event(out, meta, rows):
    path = out / "events" / f"{meta['event_id']}.csv"
    write_csv(path, rows, TASK_FIELDS)
    return {**meta, "file": path.relative_to(out).as_posix(), "sha256": pilot.sha256(path)}


def build(raw, out, inventory, bootstrap):
    candidates, lock, old_ids = sources(raw, inventory, bootstrap)
    mit, excluded, qualified = mit_split(raw, candidates, old_ids)
    prior_ids = set(pd.read_csv(raw / "ali_join_pilot_5000.csv", usecols=["job_name"]).job_name)
    batches, batch_audit = batch_days(raw, prior_ids)
    burst, burst_audit, all_burst_arrivals = burst_days(raw / "BurstGPT_1.csv")
    gentd, gentd_calendar, gentd_audit = gentd_splits(raw / "gentd.csv")

    pools, windows = {}, []
    for source, data, dev_days, test_days in (
        ("burst", burst, range(10, 20), range(20, 60)),
        ("ali", batches, range(13, 44), range(44, 74)),
    ):
        for split, day_range in (("development", dev_days), ("formal", test_days)):
            chosen, audit = candidate_windows(data, source, day_range)
            pools[source, split] = chosen
            windows.extend({"split": split, **item} for item in audit)

    paired = pair_events(pools["burst", "formal"], pools["ali", "formal"], "formal")
    selected, boundaries = stratify(paired)
    development = pair_events(pools["burst", "development"], pools["ali", "development"], "dev")
    if not development:
        raise ValueError("no development events can be formed")
    formal = [write_event(out, {**meta, "accounting_start_utc":
               (START + timedelta(days=i, hours=12)).isoformat()}, rows)
              for i, (meta, rows) in enumerate(selected)]
    dev = [write_event(out, meta, rows) for meta, rows in development]

    dispatch = {}
    for split, days in (("train", range(13, 27)), ("validation", range(27, 35)), ("test", range(35, 44))):
        batch = []
        start = days.start
        for day in days:
            offset = (day - start) * DAY
            batch.extend({**row, "arrival_s": row["arrival_s"] + offset,
                          "deadline_s": row["deadline_s"] + offset} for row in batches.get(day, ()))
        sources_by_class = {"gentd_inference": gentd[split], "alibaba_batch": batch}
        dispatch[split] = {}
        for kind, rows in sources_by_class.items():
            if not rows:
                raise ValueError(f"empty {split} {kind} split")
            if kind == "gentd_inference":
                offset = min(row["source_day"] for row in rows) * DAY
                rows = [{**row, "arrival_s": row["arrival_s"] - offset,
                         "deadline_s": row["deadline_s"] - offset} for row in rows]
            path = out / "dispatch" / f"{split}-{kind}.csv"
            write_csv(path, sorted(rows, key=lambda row: (row["arrival_s"], row["task_id"])), TASK_FIELDS)
            dispatch[split][kind] = {"file": path.relative_to(out).as_posix(), "rows": len(rows),
                                    "sha256": pilot.sha256(path), "source_days": sorted(
                                        {row["source_day"] for row in rows})}
    weather, coverage = aligned_weather(raw)
    weather_path = out / "uk-hourly.csv"
    write_csv(weather_path, weather, weather[0])
    cases = scenario_matrix(formal)
    manifest = {
        "protocol": protocol(), "g0_tag_commit": G0,
        "formal": formal, "development": dev, "strata": boundaries,
        "formal_candidate_pairs": len(paired), "case_counts": dict(Counter(row["kind"] for row in cases)),
        "mit_roles": dict(Counter(row["split"] for row in mit)), "mit_quality_pass_count": qualified,
        "dispatch": dispatch, "gentd_calendar": gentd_calendar,
        "weather_rows": len(weather), "weather_sha256": pilot.sha256(weather_path),
    }
    write_json(out / "source-lock.json", lock)
    write_json(out / "mit-candidates.json", candidates)
    write_json(out / "mit-split.json", mit)
    write_json(out / "audit.json", {"batch": batch_audit, "burst": burst_audit, "mit_excluded": excluded,
                                  "burst_daily_all_arrivals": all_burst_arrivals, "gentd": gentd_audit,
                                  "windows": windows, "uk_coverage": coverage})
    write_json(out / "manifest.json", manifest)
    write_json(out / "cases.json", cases)
    tracking = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "rule_version": "g1-v1", "python": platform.python_version(),
                "packages": {name: version(name) for name in ("pandas", "numpy", "scipy", "torch")},
                "inputs_lock_sha256": pilot.sha256(out / "source-lock.json"),
                "derived_files": {path.relative_to(out).as_posix(): pilot.sha256(path)
                                  for path in sorted(out.rglob("*")) if path.is_file()
                                  and not path.name.endswith(".part")
                                  and path.name not in {"run.json", "failure.json"}}}
    write_json(out / "run.json", tracking)
    print(json.dumps({"mit_roles": manifest["mit_roles"], "formal": len(formal), "development": len(dev),
                      "case_counts": manifest["case_counts"], "candidate_pairs": len(paired)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="local directory for raw inputs")
    parser.add_argument("--output", type=Path, required=True, help="new directory for generated package")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    args.output.mkdir(parents=True)
    try:
        build(args.data_dir.resolve(), args.output.resolve(), REPORT, False)
    except Exception as exc:
        write_json(args.output / "failure.json", {"error": type(exc).__name__, "detail": str(exc)})
        raise


if __name__ == "__main__":
    main()
