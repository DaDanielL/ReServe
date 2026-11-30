"""Replay fresh post-burst arrivals at frozen restore thresholds."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from reserve_sim.artifacts import AcceptedArtifacts, canonical_hash
from reserve_sim.cli import DEFAULT_EVIDENCE
from reserve_sim.memory import MemoryLedger, block_count

from .joint_experiment import LAYOUTS, run_suite

PROBE_POLICIES = ("time-based", "drain", "space-based")
PROBE_IDS = {"short": "recovery-probe-short", "long": "recovery-probe-long"}


def choose_anchors(events, memory, last_prefill_ms, restore_fraction, short_blocks, long_blocks):
    """Select the first suitable no-probe observation at each reduced precision level."""
    anchors = {}
    for event in events:
        q = event["q"]
        if (
            event["event"] != "controller_observation"
            or q == 0
            or q in anchors
            or event["time_ms"] <= last_prefill_ms
            or event["oldest_queue_wait_ms"] != 0
            or event["need_blocks"] != event["mandatory_need_blocks"]
            or not event["next_restore_physically_feasible"]
        ):
            continue
        limit = math.floor(restore_fraction * memory.capacity(q - 1))
        available = limit - event["mandatory_need_blocks"]
        if short_blocks <= available < long_blocks:
            anchors[q] = {
                "name": f"probe-q{q}",
                "arrival_ms": event["time_ms"],
                "reference_q": q,
                "mandatory_blocks": event["mandatory_need_blocks"],
                "soft_restore_limit_blocks": limit,
                "space_for_prefill_blocks": available,
            }
    return list(anchors.values())


def probe_requests(trace):
    """Take the smallest and largest prompt/output pair from the held-out cohort."""
    unique = {}
    for req in trace["requests"]:
        shape = (req["prompt_tokens"], req["replay_new_tokens"])
        unique.setdefault(shape, req)
    if not unique or min(unique)[0] == max(unique)[0]:
        raise ValueError("The burst needs at least two prompt sizes for recovery probes.")
    return {"short": unique[min(unique)], "long": unique[max(unique)]}


def add_probes(trace, templates, arrival_ms):
    requests = list(trace["requests"])
    for size, source in templates.items():
        request = {
            **source,
            "request_id": PROBE_IDS[size],
            "arrival_ms": arrival_ms,
            "deadline_ms": arrival_ms + source["deadline_ms"] - source["arrival_ms"],
        }
        requests.append(request)
    return {**trace, "requests": requests}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_events(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def probe_row(row, anchor, run_folder):
    with (run_folder / "requests.csv").open(encoding="utf-8", newline="") as stream:
        by_id = {request["request_id"]: request for request in csv.DictReader(stream)}
    events = read_events(run_folder / "events.jsonl")
    deferrals = {
        rid
        for event in events
        for rid in event.get("forecast_deferred_ids", ())
        if rid in PROBE_IDS.values()
    }
    ready = row["final_episode_fp16_ready_ms"]
    result = {
        **row,
        "probe_arrival_ms": anchor["arrival_ms"],
        "reference_q_at_probe": anchor["reference_q"],
        "reference_space_for_prefill_blocks": anchor["space_for_prefill_blocks"],
        "probe_to_fp16_ready_ms": max(0, ready - anchor["arrival_ms"])
        if row["recovery_status"] == "stable"
        else None,
    }
    for size, rid in PROBE_IDS.items():
        request = by_id[rid]
        result[f"{size}_probe_wait_ms"] = request["queue_ms"]
        result[f"{size}_probe_ttft_ms"] = request["ttft_ms"]
        result[f"{size}_probe_on_time"] = request["slo_success"]
        result[f"{size}_probe_forecast_deferred"] = rid in deferrals
    return result


def run_recovery_study(artifacts, baseline, output):
    baseline = Path(baseline).resolve()
    manifest = read_json(baseline / "experiment.json")
    if manifest["artifacts"]["archive_sha256"] != artifacts.sha256:
        raise ValueError("Baseline and probe runs must use the same accepted calibration.")
    for name, expected in manifest["source_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Invalid baseline source path.")
        source = Path(__file__).with_name(name)
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Baseline code differs at {name}. Rerun the baseline.")
    calibration = manifest["length_calibration"]
    if canonical_hash(calibration) != manifest["length_calibration_sha256"]:
        raise ValueError("Baseline prediction calibration hash does not match.")
    layouts = manifest["layouts"]
    if not layouts or not set(layouts).issubset(LAYOUTS):
        raise ValueError("Invalid baseline layouts.")

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plans = {}
    for layout in layouts:
        reference = baseline / "burst" / layout / "time-based"
        trace = read_json(reference / "workload.json")
        if canonical_hash(trace) != manifest["workload_sha256"]["burst"]:
            raise ValueError("Reference burst differs from the frozen baseline.")
        summary = read_json(reference / "summary.json")
        if (
            summary["completed_requests"] != len(trace["requests"])
            or not summary["all_logged_budgets_ok"]
        ):
            raise ValueError("The reference must finish its burst within the declared budget.")

        templates = probe_requests(trace)
        operations = read_events(reference / "operations.jsonl")
        last_prefill = max(o["started_ms"] for o in operations if o["phase"] == "prefill")
        controller = read_json(reference / "manifest.json")["config"]["controller"]
        anchors = choose_anchors(
            read_events(reference / "events.jsonl"),
            MemoryLedger(artifacts.spec, layout),
            last_prefill,
            controller["restore_fraction"],
            block_count(templates["short"]["prompt_tokens"]),
            block_count(templates["long"]["prompt_tokens"]),
        )
        plans[layout] = (trace, templates, last_prefill, anchors)

    plan = {
        "reference": "time-based baseline burst without probes, independently for each layout",
        "selection": "first feasible observation at each reduced precision level after the base queue drains where the short prefill fits under the restore threshold and the long prefill exceeds it",
        "baseline_burst_sha256": manifest["workload_sha256"]["burst"],
        "calibration": artifacts.manifest(),
        "variants": PROBE_POLICIES,
        "layouts": {
            layout: {
                "reference_last_prefill_ms": last,
                "probe_templates": templates,
                "anchors": anchors,
            }
            for layout, (_, templates, last, anchors) in plans.items()
        },
    }
    rows = []
    with TemporaryDirectory(dir=output.parent, prefix=".reserve-probes-") as temp:
        staging = Path(temp) / "study"
        staging.mkdir()
        (staging / "probe_plan.json").write_text(
            json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for layout, (trace, templates, _, anchors) in plans.items():
            if not anchors:
                continue
            workloads = {a["name"]: add_probes(trace, templates, a["arrival_ms"]) for a in anchors}
            provenance = {
                **manifest["source"],
                "probe_plan_sha256": canonical_hash(plan),
                "recovery_study_source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
            }
            results = run_suite(
                artifacts,
                workloads,
                calibration,
                provenance,
                staging / layout,
                (layout,),
                PROBE_POLICIES,
            )
            by_name = {a["name"]: a for a in anchors}
            for row in results:
                folder = staging / layout / row["workload"] / layout / row["variant"]
                rows.append(probe_row(row, by_name[row["workload"]], folder))
        with (staging / "probe-comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            fields = list(rows[0]) if rows else ["workload", "layout", "variant"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--baseline", type=Path, required=True, help="Joint experiment output")
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args(argv)
    if not opts.evidence.expanduser().is_file():
        parser.error(f"Accepted T4 calibration ZIP missing at {opts.evidence}. Supply --evidence.")
    rows = run_recovery_study(
        AcceptedArtifacts(opts.evidence.expanduser()), opts.baseline, opts.output
    )
    print(f"{len(rows)} probe replays written to {opts.output / 'probe-comparison.csv'}")
    if any(row["stop_reason"] != "horizon" or not row["budget_ok"] for row in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
