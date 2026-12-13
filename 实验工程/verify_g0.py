"""Compare a G0 replay against its frozen protocol and archived results."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["window", "method"]
TIMING = {"solve_p95_s", "candidate_p95_s"}
PHYSICAL = {
    "response_shortfall_kwh", "recovery_peak_kw", "recovery_site_peak_kw",
    "max_temperature_c", "min_soc_kwh", "terminal_temperature_c",
    "terminal_min_soc_kwh", "terminal_energy_debt_kwh", "terminal_thermal_excess_c",
    "energy_kwh", "cost", "carbon_kg", "tail_energy_kwh",
}
ABS_TOL = 1e-7


def compare(reference, replay):
    expected_protocol = json.loads((reference / "protocol.json").read_text(encoding="utf-8"))
    actual_protocol = json.loads((replay / "protocol.json").read_text(encoding="utf-8"))
    source_hash_differences = {
        path: {"archive": digest, "replay": actual_protocol["source_sha256"].get(path)}
        for path, digest in expected_protocol["source_sha256"].items()
        if actual_protocol["source_sha256"].get(path) != digest
    }
    for protocol in (expected_protocol, actual_protocol):
        protocol.pop("source_sha256")
        protocol.setdefault("full_response_headroom", False)
        protocol.setdefault("battery_tracking", False)
    protocol_differences = sorted(
        key for key in expected_protocol.keys() | actual_protocol.keys()
        if expected_protocol.get(key) != actual_protocol.get(key)
    )
    expected = pd.read_csv(reference / "summary.csv").set_index(KEYS, verify_integrity=True)
    actual = pd.read_csv(replay / "summary.csv").set_index(KEYS, verify_integrity=True)
    if set(expected.index) != set(actual.index) or set(expected) != set(actual):
        raise ValueError("Replay and archive have different cases or summary columns")
    actual = actual.reindex(expected.index)
    differences = []
    for column in expected.columns.difference(TIMING):
        before, after = expected[column], actual[column]
        if column in PHYSICAL:
            matches = np.isclose(before, after, atol=ABS_TOL, rtol=0, equal_nan=True)
        else:
            matches = before.eq(after) | (before.isna() & after.isna())
        for window, method in before.index[~matches]:
            key = (window, method)
            differences.append({
                "window": window, "method": method, "field": column,
                "archive": str(before.loc[key]), "replay": str(after.loc[key]),
            })
    return {
        "study": reference.name, "run_id": replay.name, "cases": len(actual),
        "absolute_tolerance": ABS_TOL, "protocol_differences": protocol_differences,
        "summary_differences": differences,
        "source_hash_differences": source_hash_differences,
        "replay_timing_max_of_case_p95_s": {
            column: float(actual[column].max()) for column in sorted(TIMING)
        },
        "passed": not (protocol_differences or differences),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.replay)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
