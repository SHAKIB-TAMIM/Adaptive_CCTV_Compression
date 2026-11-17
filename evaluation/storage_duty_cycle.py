#!/usr/bin/env python3
"""
24-hour duty-cycle storage model (W3, task 2.13).

Computes GB/day for a camera under (a) uniform continuous encoding and
(b) the proposed risk-state spatio-temporal adaptation (per-state fps +
bitrate), given the fraction of the day spent in each state.

The per-state bitrates are INPUTS: plug in measured values (task 2.14) —
until then the defaults are placeholders marked as such in the output,
and no thesis/manuscript claim may cite them (claims_matrix rule 1).

Usage:
  python3 evaluation/storage_duty_cycle.py                # built-in scenarios
  python3 evaluation/storage_duty_cycle.py --scenario my.json --csv out.csv

Scenario JSON schema:
{
  "name": "quiet_corridor",
  "uniform": {"bitrate_kbps": 2000},
  "states": {
    "normal":   {"hours": 23.0, "fps": 3,  "bitrate_kbps": 150},
    "alert":    {"hours": 0.9,  "fps": 15, "bitrate_kbps": 600},
    "critical": {"hours": 0.1,  "fps": 30, "bitrate_kbps": 2000}
  },
  "measured": false
}
"""

import argparse
import csv
import json
import sys

GB = 1e9

BUILTIN_SCENARIOS = [
    {
        "name": "quiet_corridor (placeholder rates)",
        "uniform": {"bitrate_kbps": 2000},
        "states": {
            "normal":   {"hours": 23.0, "fps": 3,  "bitrate_kbps": 150},
            "alert":    {"hours": 0.9,  "fps": 15, "bitrate_kbps": 600},
            "critical": {"hours": 0.1,  "fps": 30, "bitrate_kbps": 2000},
        },
        "measured": False,
    },
    {
        "name": "busy_street (placeholder rates)",
        "uniform": {"bitrate_kbps": 2000},
        "states": {
            "normal":   {"hours": 18.0, "fps": 5,  "bitrate_kbps": 250},
            "alert":    {"hours": 5.0,  "fps": 15, "bitrate_kbps": 800},
            "critical": {"hours": 1.0,  "fps": 30, "bitrate_kbps": 2000},
        },
        "measured": False,
    },
]


def gb_per_day_uniform(bitrate_kbps, hours=24.0):
    return bitrate_kbps * 1000 / 8 * hours * 3600 / GB


def gb_per_day_adaptive(states):
    total = 0.0
    for cfg in states.values():
        total += cfg["bitrate_kbps"] * 1000 / 8 * cfg["hours"] * 3600 / GB
    return total


def evaluate(scn):
    hours = sum(s["hours"] for s in scn["states"].values())
    if abs(hours - 24.0) > 1e-6:
        raise ValueError(f"{scn['name']}: state hours sum to {hours}, expected 24")
    uni = gb_per_day_uniform(scn["uniform"]["bitrate_kbps"])
    ada = gb_per_day_adaptive(scn["states"])
    return {
        "scenario": scn["name"],
        "measured_rates": bool(scn.get("measured", False)),
        "uniform_gb_day": round(uni, 2),
        "adaptive_gb_day": round(ada, 2),
        "reduction_pct": round(100 * (1 - ada / uni), 1),
        "uniform_gb_month": round(uni * 30, 1),
        "adaptive_gb_month": round(ada * 30, 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", action="append", default=[],
                   help="path to a scenario JSON (repeatable); omit for built-ins")
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    scenarios = ([json.load(open(f)) for f in args.scenario]
                 if args.scenario else BUILTIN_SCENARIOS)
    rows = [evaluate(s) for s in scenarios]
    for r in rows:
        tag = "" if r["measured_rates"] else "  [PLACEHOLDER RATES — not citable]"
        print(f"{r['scenario']}: uniform {r['uniform_gb_day']} GB/day -> "
              f"adaptive {r['adaptive_gb_day']} GB/day "
              f"({r['reduction_pct']}% reduction){tag}")
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
