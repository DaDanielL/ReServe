"""Matched admission comparisons in the FP16/AWQ precision simulator."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from reserve_sim.artifacts import AcceptedArtifacts, canonical_hash
from reserve_sim.cli import DEFAULT_EVIDENCE
from reserve_sim.engine import SimulationConfig
from reserve_sim.reporting import quantile, request_rows, save_run

from ..run import environment
from ..workload import burstgpt_trace
from .admission import SCHEDULER_POLICIES
from .experiment import VARIANTS
from .precision_adapter import ScheduledPrecisionReplay
from .space_metrics import summarize_space

LAYOUTS = ("page_remapped", "reference_coexistence")
VARIANT_NAMES = ("fixed_high", "fixed_low", *SCHEDULER_POLICIES, "pressure")
MODES = {"dynamic": "dynamic", "high": "static_fp16", "low": "static_awq"}
PROMPT_SHAPES = (256, 512, 1024)
OUTPUT_CAP = 128
LONG_TOKENS = 64
TRACE_WINDOWS = {
    "calibration_window_s": (28800, 30900),
    "evaluation_window_s": (126000, 126300),
    "model": "ChatGPT",
    "log_type": "Conversation log",
    "time_scale": 1.0,
}


def profiled_prompt(tokens):
    return min(PROMPT_SHAPES, key=lambda shape: abs(shape - tokens))


def build_workloads(path, replicas, budget_s, evaluation_window=None):
    """Freeze the same length cohorts under spaced and compressed arrivals."""
    if not 1 <= replicas <= 16 or not math.isfinite(budget_s) or budget_s <= 0:
        raise ValueError("Use 1–16 replicas and a finite positive budget in seconds.")
    settings = dict(TRACE_WINDOWS)
    if evaluation_window is not None:
        settings["evaluation_window_s"] = evaluation_window
    trace, history, _, provenance = burstgpt_trace(path, settings, budget_s)
    calibration = [(profiled_prompt(prompt), min(output, OUTPUT_CAP)) for prompt, output in history]
    offered = [(request, replica) for request in trace for replica in range(replicas)]
    horizon = max(120_000, (len(offered) - 1) * 1500 + 60_000)
    workloads = {}
    for load in ("steady", "burst"):
        requests = []
        for index, (source, replica) in enumerate(offered):
            # 1 original second maps to 1 simulated millisecond in the burst.
            arrival = 1500 * index if load == "steady" else source.arrival_s - trace[0].arrival_s
            requests.append(
                {
                    "request_id": f"{source.request_id}-{replica:02d}",
                    "arrival_ms": arrival,
                    "prompt_tokens": profiled_prompt(source.input_tokens),
                    "max_new_tokens": OUTPUT_CAP,
                    "replay_new_tokens": min(source.output_tokens, OUTPUT_CAP),
                    "deadline_ms": arrival + 1000 * budget_s,
                }
            )
        workloads[load] = {
            "schema_version": 1,
            "horizon_ms": horizon,
            "analysis": {"burst_end_ms": requests[-1]["arrival_ms"]} if load == "burst" else {},
            "requests": requests,
        }
    provenance.update(
        {
            "expected_burstgpt_revision": "d895a53bb7b8ec137d0d2fe203b335835a78c10a",
            "source_license": "CC BY 4.0",
            "distinct_evaluation_requests": len(trace),
            "replicas_per_source_request": replicas,
            "size_mapping": "nearest supported prefill shape; recorded ChatGPT output capped at 128",
            "deadline_budget_s": budget_s,
            "deadline_provenance": "declared experimental budget shared by all policies",
            "steady_gap_ms": 1500,
            "original_seconds_to_burst_ms": 1,
        }
    )
    return workloads, calibration, provenance


def comparison_row(sim, summary, workload_name, workload):
    episodes = summary["recovery_episodes"]
    last = episodes[-1] if episodes else {}
    if sim.config.mode != "dynamic":
        recovery = "fixed_precision"
    elif not episodes:
        recovery = "no_drop"
    elif last["stable_fp16_for_1s"]:
        recovery = "stable"
    else:
        recovery = "censored" if last["recovery_censored"] else "not_stable"
    realized = {r["request_id"]: r["replay_new_tokens"] for r in workload["requests"]}
    long_waits = [
        r["queue_ms"] if r["queue_ms"] is not None else sim.loop.now - r["arrival_ms"]
        for r in request_rows(sim)
        if realized[r["request_id"]] >= LONG_TOKENS
        and r["status"] not in ("unsupported", "not_arrived")
    ]
    deferred = {rid for e in sim.recorder.events for rid in e.get("forecast_deferred_ids", ())}
    return {
        "workload": workload_name,
        "layout": sim.config.scenario,
        "variant": sim.variant,
        "measurement_kind": summary["measurement_kind"],
        "stop_reason": summary["stop_reason"],
        "offered": summary["offered_requests"],
        "completed": summary["completed_requests"],
        "unsupported": summary["unsupported_requests"],
        "unfinished": summary["unfinished_requests"] + summary["not_yet_arrived_requests"],
        "on_time": summary["slo_successes"],
        "slo_attainment": summary["slo_attainment"],
        "goodput_rps_common_horizon": summary["slo_successes"] / (sim.horizon / 1000)
        if summary["slo_denominator_arrived_requests_with_declared_slo"]
        else None,
        "p95_ttft_ms_observed": summary["p95_ttft_ms_observed_first_tokens"],
        "p95_e2e_ms_completed": summary["p95_e2e_ms_completed_only"],
        "p95_long_admission_wait_lower_bound_ms": quantile(long_waits, 0.95),
        "generated_tokens": summary["generated_tokens"],
        "peak_live_blocks": summary["max_live_blocks"],
        "peak_q": max(e["q"] for e in sim.recorder.events),
        "final_q": summary["final_q"],
        "layer_commits": summary["transitions"],
        "quantized_token_fraction": summary["quantized_token_fraction"],
        "forecast_deferred_requests": len(deferred),
        "recovery_status": recovery,
        "final_episode_fp16_ready_ms": last.get("fp16_ready_ms"),
        "stable_post_burst_ms": last.get("post_burst_recovery_ms")
        if recovery == "stable"
        else None,
        "budget_ok": summary["all_logged_budgets_ok"],
        "live_kv_evictions": summary["live_kv_evictions"],
        **summary["space"],
    }


def mark_stable_recovery(episodes, events):
    """Use commit/copy event order to handle a drop starting at the readiness timestamp."""
    ready_indices = (
        i
        for i, event in enumerate(events)
        if event["event"] == "assignment_committed_old_backing_released" and event["q"] == 0
    )
    for episode in episodes:
        ready = episode["fp16_ready_ms"]
        if ready is None:
            continue
        index = next(ready_indices)
        drop = next(
            (
                e["time_ms"]
                for e in events[index + 1 :]
                if e["event"] == "destination_reserved_copy_started" and e["target_q"] > e["q"]
            ),
            math.inf,
        )
        if drop < ready + 1000:
            episode["stable_fp16_for_1s"] = False
            episode["stable_recovery_confirmed_ms"] = None
        next_work = episode["first_subsequent_fp16_work_ms"]
        if next_work is not None and next_work >= drop:
            episode["first_subsequent_fp16_work_ms"] = None


def run_suite(artifacts, workloads, calibration, provenance, output, layouts, variants):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=output.parent, prefix=".reserve-joint-") as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        for name, workload in workloads.items():
            for layout in layouts:
                for variant in variants:
                    config = SimulationConfig(scenario=layout, mode=MODES[VARIANTS[variant][0]])
                    print(f"Replaying {name} / {layout} / {variant}", flush=True)
                    sim = ScheduledPrecisionReplay(
                        artifacts, workload, config, variant, calibration
                    ).run()
                    folder = staging / name / layout / variant
                    report = save_run(sim, folder, workload)
                    report["measurement_kind"] = sim.measurement_kind
                    mark_stable_recovery(report["recovery_episodes"], sim.recorder.events)
                    report["space"] = summarize_space(
                        sim.memory,
                        sim.recorder.events,
                        workload.get("analysis", {}).get("burst_end_ms"),
                    )
                    (folder / "summary.json").write_text(
                        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                    )
                    rows.append(comparison_row(sim, report, name, workload))
        baseline = {
            (r["workload"], r["layout"]): r["stable_post_burst_ms"]
            for r in rows
            if r["variant"] == "time-based"
        }
        for row in rows:
            ref = baseline.get((row["workload"], row["layout"]))
            value = row["stable_post_burst_ms"]
            row["stable_recovery_delta_vs_time_ms"] = (
                None if ref is None or value is None else value - ref
            )
        with (staging / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            table = csv.DictWriter(stream, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)
        metadata = {
            "environment": environment(),
            "measurement_kind": rows[0]["measurement_kind"],
            "independent_gpu_request_validation": "PENDING",
            "source": provenance,
            "artifacts": artifacts.manifest(),
            "length_calibration": calibration,
            "length_calibration_sha256": canonical_hash(calibration),
            "workload_sha256": {name: canonical_hash(w) for name, w in workloads.items()},
            "source_sha256": {
                name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in (
                    "joint_experiment.py",
                    "precision_adapter.py",
                    "admission.py",
                    "space_metrics.py",
                )
            },
            "layouts": layouts,
            "variants": variants,
            "long_output_threshold_tokens": LONG_TOKENS,
        }
        (staging / "experiment.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--trace", type=Path, default=Path("data/burstgpt-scheduler-sample.csv"))
    parser.add_argument(
        "--evaluation-window-s",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        help="Hold out a different half-open window from a supplied full BurstGPT CSV.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", nargs="+", choices=LAYOUTS, default=LAYOUTS)
    parser.add_argument(
        "--load", nargs="+", choices=("steady", "burst"), default=("steady", "burst")
    )
    parser.add_argument("--variants", nargs="+", choices=VARIANT_NAMES, default=VARIANT_NAMES)
    parser.add_argument("--replicas", type=int, default=6)
    parser.add_argument("--budget-s", type=float, default=20)
    args = parser.parse_args(argv)
    if not args.evidence.expanduser().is_file():
        parser.error(f"Accepted T4 calibration ZIP missing at {args.evidence}. Supply --evidence.")
    if any(len(items) != len(set(items)) for items in (args.load, args.layout, args.variants)):
        parser.error("List each load, layout and variant once.")
    artifacts = AcceptedArtifacts(args.evidence.expanduser())
    workloads, calibration, provenance = build_workloads(
        args.trace, args.replicas, args.budget_s, args.evaluation_window_s
    )
    rows = run_suite(
        artifacts,
        {name: workloads[name] for name in args.load},
        calibration,
        provenance,
        args.output,
        args.layout,
        args.variants,
    )
    print(args.output / "comparison.csv")
    if any(r["stop_reason"] != "horizon" or not r["budget_ok"] for r in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
