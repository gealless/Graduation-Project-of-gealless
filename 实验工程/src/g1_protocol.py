"""G1 physical scenario, UTC data validation, and reproducible case definitions."""
import csv
from datetime import datetime, timedelta
import itertools
import json
import math

from src.g1_sources import START, STATIONS


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with part.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


def time_utc(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.utcoffset() != timedelta(0):
        raise ValueError(f"expected explicit UTC timestamp: {value}")
    return dt


def exact_series(pairs, expected, label):
    values = {}
    for stamp, value in pairs:
        if stamp in values:
            raise ValueError(f"duplicate {label} timestamp: {stamp}")
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"missing or nonfinite {label} value: {stamp}")
        values[stamp] = float(value)
    if set(values) != set(expected):
        raise ValueError(f"{label} timestamp coverage mismatch")
    return values


def aligned_weather(raw):
    hours = [START + timedelta(hours=i) for i in range(672)]
    half = [START + timedelta(minutes=30 * i) for i in range(1344)]
    end = START + timedelta(days=28)
    source = read_json(raw / "price.json")["result"]["records"]
    prices = []
    for row in source:
        first, last = row["Delivery Period"].split(" - ")
        stamp = time_utc(f"{row['Date']}T{first}:00Z")
        if stamp.minute != 0 or (stamp + timedelta(hours=1)).strftime("%H:%M") != last:
            raise ValueError(f"invalid hourly delivery period: {row}")
        prices.append((stamp, row["Price"]))
    price = exact_series(prices, hours, "price")
    raw_weather = read_json(raw / "weather.json")
    if len(raw_weather) != len(STATIONS):
        raise ValueError("unexpected number of weather sites")
    coverage, aligned = [], []
    for (site, (region, lat, lon)), response in zip(STATIONS.items(), raw_weather):
        if (response["utc_offset_seconds"] != 0 or abs(response["latitude"] - lat) > .3
                or abs(response["longitude"] - lon) > .3):
            raise ValueError(f"wrong weather time zone or location for {site}")
        h = response["hourly"]
        ht = [time_utc(t + "Z") for t in h["time"]]
        temp = exact_series(zip(ht, h["temperature_2m"]), hours, f"{site} temperature")
        humidity = exact_series(zip(ht, h["relative_humidity_2m"]), hours, f"{site} humidity")
        if any(not 0 <= value <= 100 for value in humidity.values()):
            raise ValueError(f"invalid humidity for {site}")
        readings = []
        for week in range(4):
            doc = read_json(raw / f"carbon-{site}-{week + 1}.json")["data"]
            if doc["regionid"] != region:
                raise ValueError(f"wrong carbon region for {site}")
            lo = START + timedelta(weeks=week)
            hi = lo + timedelta(weeks=1)
            for row in doc["data"]:
                stamp = time_utc(row["from"])
                if lo <= stamp < hi:
                    if time_utc(row["to"]) != stamp + timedelta(minutes=30):
                        raise ValueError(f"invalid carbon interval: {stamp}")
                    readings.append((stamp, row["intensity"]["forecast"]))
        carbon = exact_series(readings, half, f"{site} carbon")
        coverage.append({"site": site, "carbon_region": region, "start_utc": START.isoformat(),
                         "end_exclusive_utc": end.isoformat(), "price_hours": len(price),
                         "weather_hours": len(temp), "carbon_half_hours": len(carbon),
                         "carbon_field": "intensity.forecast", "weather_utc_offset_seconds": 0})
        for stamp in hours:
            second = stamp + timedelta(minutes=30)
            aligned.append({"site": site, "timestamp_utc": stamp.isoformat(),
                            "price_gbp_per_mwh": price[stamp], "price_gbp_per_kwh": price[stamp] / 1000,
                            "carbon_first_g_per_kwh": carbon[stamp], "carbon_second_g_per_kwh": carbon[second],
                            "carbon_kg_per_kwh": (carbon[stamp] + carbon[second]) / 2000,
                            "temperature_c": temp[stamp], "relative_humidity_pct": humidity[stamp]})
    return aligned, coverage


DURATIONS = (30, 60, 120)
CAPS = (.65, .75, .85, .95, 1.05)
SEEDS = (11, 21, 31, 41, 51)
METHODS = ("fixed_reserve", "local", "g0_candidate", "joint_mpc", "plan_repair")
ABLATIONS = ("no_plan_repair", "no_thermal_margin", "no_power_headroom", "no_deferral", "no_tracking")
STRESS = {
    "hot": {"initial_temperature_c": 26.5, "ambient_error_c": 2, "minutes": [10, 40]},
    "low_soc": {"initial_soc_kwh": .5},
    "inference_burst": {"copy_every_nth_inference_arrival": 4, "within_minutes": [0, 30]},
    "duration_error": {"multiply_environment_runtime": 1.25},
    "consecutive": {"response_start_minutes": [0, 90], "response_minutes": 60,
                    "recovery_deadline_minutes": 390, "obligation_clock": "second_response_end"},
    "timeout": {"site": 0, "minute": 10, "solver_time_limit_s": 0},
}


def scenario_matrix(events):
    cases = []
    for event in events:
        event_id = event["event_id"]
        cases.append({"case_id": f"{event_id}-reference", "event_id": event_id,
                      "kind": "reference", "method": "local", "response_minutes": 0,
                      "cap_kw": None})
        for duration, cap in itertools.product(DURATIONS, CAPS):
            cases.append({"case_id": f"{event_id}-{duration}m-{cap:.2f}kw",
                          "event_id": event_id, "kind": "primary",
                          "response_minutes": duration, "cap_kw": cap})
        for duration, ablation in itertools.product(DURATIONS, ABLATIONS):
            cases.append({"case_id": f"{event_id}-{duration}m-{ablation}",
                          "event_id": event_id, "kind": "ablation", "variant": ablation,
                          "response_minutes": duration, "cap_kw": .85})
        if event["stratum_sample"] == 1:
            for stress in STRESS:
                cases.append({"case_id": f"{event_id}-stress-{stress}", "event_id": event_id,
                              "kind": "stress", "variant": stress,
                              "response_minutes": 60, "cap_kw": .85})
    return cases


def protocol():
    return {
        "version": "g1-v1",
        "primary_methods": METHODS, "ppo_seeds": SEEDS,
        "ppo_role": "candidate_selection_comparison",
        "capacity_gpu": [2, 2, 2], "arrival_minutes": 270, "observation_minutes": 390,
        "response_minutes": DURATIONS, "recovery_minutes": 240, "caps_kw_per_site": CAPS,
        "nonresponse_cap_kw_per_site": 1.9,
        "sla_s": {"inference": 90, "batch": 1800}, "max_rate_loss_by_class": .02,
        "initial": {"temperature_c": 24, "soc_kwh": 1.2, "ambient_c": 29},
        "equipment": {"temp_max_c": 27, "temp_recovery_c": 25.5, "soc_min_kwh": .4,
                      "soc_max_kwh": 2, "soc_recovery_min_kwh": 1.2,
                      "cooling_max_kw": 1.2, "battery_max_kw": .5, "battery_efficiency": .94,
                      "thermal_inertia": .98, "it_heat_per_kw": .05,
                      "cooling_per_kw": .12, "model_ambient_margin_c": 2,
                      "gpu_idle_kw": .07, "gpu_active_increment_kw": .17, "task_aux_kw": .08},
        "candidate_allowance_kw": .10,
        "routing": {"ongoing_task_migration": False, "batch_deferral": True,
                    "forecast_runtime_quantiles": [.5, .9], "split_speed_gain": .55,
                    "split_overhead_s": 2},
        "numerics": {"physical_abs_tol": 1e-7, "service_abs_tol": 1e-12,
                     "single_site_lp_time_limit_s": .15, "per_decision_budget_s": 1},
        "tracking": {"reference": "no_response_local_dispatch", "zero_export": True,
                     "measurement": "average_control_minute_per_site",
                     "simulated_tracking_variants": ["minute_mean", "one_minute_lag"],
                     "formal_primary_tracking": "one_minute_lag"},
        "pass_requires": ["both_service_rates", "all_response_caps", "no_export",
                          "temperature", "soc", "recovery_state", "due_admitted_tasks_on_time"],
        "reference_reduction": ("per-site minimum over response minutes of "
                                "reference power minus tested cap; negative values reported"),
        "stress": STRESS, "ablation_at_cap_kw": .85, "ablations": ABLATIONS,
        "uncertainty": {"unit": "independent_event", "bootstrap_repetitions": 10000,
                        "bootstrap_seed": 20261213, "resampling": "within_stratum",
                        "interval": .95, "stratum_weights": [.25] * 4},
        "external_accounting": {"utc_event_mapping": "2024-01-01 + event rank days, 12:00Z",
                                "use": "offline_only", "carbon_kind": "provider_estimate"},
    }
