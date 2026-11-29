"""Compare independent per-request GPU measurements with a frozen CPU replay.

This checks latency only. It never marks a mapped allocator or scheduler study validated.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from .artifacts import require
from .reporting import quantile


def read_rows(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [r["request_id"] for r in rows]
    require(len(ids) == len(set(ids)), "Duplicate request IDs in validation")
    return {r["request_id"]: r for r in rows}


def compare_requests(predicted, observed):
    require(
        set(predicted) == set(observed), "Missing/extra validation requests; do not omit failures"
    )
    metrics, differences = {}, []
    incomplete = []
    for req_id in sorted(predicted):
        a, b = predicted[req_id], observed[req_id]
        if a["status"] != "completed" or b["status"] != "completed":
            incomplete.append(req_id)
    for metric in ("ttft_ms", "e2e_ms"):
        ps, os = [], []
        for req_id in sorted(predicted):
            a, b = predicted[req_id], observed[req_id]
            if not a.get(metric) or not b.get(metric):
                if req_id not in incomplete:
                    incomplete.append(req_id)
                continue
            p, o = float(a[metric]), float(b[metric])
            require(math.isfinite(p) and math.isfinite(o) and p >= 0 and o > 0, "Invalid latency")
            ps.append(p)
            os.append(o)
            differences.append(
                {
                    "request_id": req_id,
                    "metric": metric,
                    "predicted_ms": p,
                    "observed_ms": o,
                    "relative_error_percent": 100 * abs(p - o) / o,
                }
            )
        if not os:
            metrics[metric] = {
                "status": "INCOMPLETE",
                "WAPE_percent": None,
                "P95_relative_error_percent": None,
            }
            continue
        wape = 100 * sum(abs(a - b) for a, b in zip(ps, os)) / sum(os)
        p95 = 100 * abs(quantile(ps, 0.95) - quantile(os, 0.95)) / quantile(os, 0.95)
        metrics[metric] = {
            "status": "PASS" if wape <= 10 and p95 <= 15 else "FAIL",
            "WAPE_percent": wape,
            "P95_relative_error_percent": p95,
            "compared_requests": len(os),
        }
    status = (
        "INCOMPLETE"
        if incomplete or not predicted
        else ("PASS" if all(m["status"] == "PASS" for m in metrics.values()) else "FAIL")
    )
    return {
        "latency_gate_status": status,
        "metrics": metrics,
        "unfinished_or_missing_latencies": sorted(incomplete),
        "differences": differences,
        "limits_frozen": {"WAPE_percent": 10, "P95_relative_error_percent": 15},
        "memory_validation": "NOT_EVALUATED_BY_THIS_LATENCY_COMPARATOR",
        "mapped_allocator_validation": "NOT_ESTABLISHED",
        "scheduler_comparison_ready": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predicted", type=Path, required=True)
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_requests(read_rows(args.predicted), read_rows(args.observed))
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "differences"}, indent=2))
    if report["latency_gate_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
