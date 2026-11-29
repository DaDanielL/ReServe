"""Run all admission policies on one frozen trace and one observation window."""

import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ..metrics import summarize_replay
from ..workload import (
    burstgpt_trace,
    generate_trace,
    peak_window,
    steady_control,
    synthetic_calibration,
    trace_lines,
)
from .admission import (
    SCHEDULER_POLICIES,
    LengthPredictor,
    OnlineRequest,
    RecoveryAwareScheduler,
    canonical_policy,
)
from .replay import Replay, ReplayLayer, ReplaySettings, StepTiming

VARIANTS = {
    "fixed_high": ("high", "fifo"),
    "fixed_low": ("low", "fifo"),
    "pressure": ("dynamic", "fifo"),
    **{policy: ("dynamic", policy) for policy in SCHEDULER_POLICIES},
}


def prepare(config):
    workload = config["workload"]
    if workload.get("source", "synthetic") == "burstgpt":
        trace, calibration, window, meta = burstgpt_trace(
            Path(workload["path"]), workload["burstgpt"], config.get("deadline_budget_s", 0.0)
        )
        if config.get("deadline_rule") == "distserve-chat":
            # DistServe Table 1, OPT-13B chatbot streaming targets. The E2E conversion is ours.
            trained = LengthPredictor(calibration, config["replay"].get("quantile", 0.8))
            derived = []
            for r in trace:
                observed = OnlineRequest(r.request_id, r.arrival_s, 0.0, r.input_tokens)
                length = min(config["replay"]["max_new_tokens"], trained.remaining(observed))
                derived.append(replace(r, deadline_s=r.arrival_s + 0.25 + (length - 1) * 0.10))
            trace = derived
            meta["deadline_rule"] = (
                "distserve-chat: 0.25s + 0.10s per predicted token after the first, up to the public generation cap"
            )
        bursts = peak_window(trace, window, workload["burst_bin_s"], workload["burst_factor"])
    else:
        seed = config["calibration_seed"]
        if seed == config["seed"]:
            raise ValueError("use a calibration seed distinct from the replay seed")
        trace = generate_trace(config)
        calibration = synthetic_calibration(config, seed, config["calibration_size"])
        meta = {"source": "synthetic", "seed": config["seed"], "calibration_seed": seed}
        window, bursts = 0.0, []
        for phase in workload["phases"]:
            end = window + phase["duration_s"]
            if phase["name"] == "burst":
                bursts.append((window, end))
            window = end
    if config.get("steady_control"):
        trace, bursts = steady_control(trace, window), []
    return trace, calibration, window, bursts, meta


def run_experiment(config: dict, output: Path, environment: dict) -> dict:
    config = {**config, "policy": canonical_policy(config["policy"])}
    s = ReplaySettings(**config["replay"])
    timings = {m: StepTiming(**config["timing"][m]) for m in ("high", "low")}
    layers = None
    if "layer_profile" in config:
        profile = config["layer_profile"]
        if not profile.get("source") or not isinstance(profile.get("layers"), list):
            raise ValueError("a layer profile requires a source and an ordered list of layers")
        layers = [
            ReplayLayer(**{**row, "timing": StepTiming(**row["timing"])})
            for row in profile["layers"]
        ]
    trace, calibration, window, bursts, source = prepare(config)
    scale = config.get("prediction_scale", 1.0)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("prediction_scale must be finite and positive")
    estimates = ((p, min(s.max_new_tokens, max(1, round(n * scale)))) for p, n in calibration)
    predictor = LengthPredictor(estimates, s.quantile)
    policy = config["policy"]
    if policy == "compare":
        variants = VARIANTS
    elif policy == "compare-schedulers":
        variants = {name: VARIANTS[name] for name in SCHEDULER_POLICIES}
    else:
        variants = {policy: VARIANTS[policy]}
    horizon = window + s.followup_s
    raw = trace_lines(trace)
    cal = json.dumps(calibration, separators=(",", ":")) + "\n"
    metadata = {
        "measurement_kind": "cpu_timing_simulation",
        "space_based_policy": "next_restore_v1",
        "timing_source": config["timing"]["source"],
        "config": config,
        "environment": environment,
        "workload": source,
        "workload_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "calibration_sha256": hashlib.sha256(cal.encode()).hexdigest(),
        "calibration_requests": len(calibration),
        "arrival_window_s": window,
        "observation_window_s": horizon,
        "offline_bursts_s": bursts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".replay-") as tmp:
        staging = Path(tmp) / "run"
        staging.mkdir()
        (staging / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (staging / "workload.jsonl").write_text(raw)
        (staging / "calibration.json").write_text(cal)
        summaries = {}
        for name, (mode, admission) in variants.items():
            folder = staging / name
            folder.mkdir()
            scheduler = RecoveryAwareScheduler(predictor, s.lookahead, s.max_wait_s)
            with (folder / "events.jsonl").open("w") as events:

                def emit(event):
                    events.write(json.dumps(event, separators=(",", ":")) + "\n")

                result = Replay(
                    trace, horizon, s, timings, scheduler, mode, admission, emit, layers=layers
                ).run()
            with (folder / "requests.csv").open("w", newline="") as handle:
                # An empty cohort still produces a CSV with the normal schema.
                writer = csv.DictWriter(handle, fieldnames=REQUEST_COLUMNS)
                writer.writeheader()
                writer.writerows(result.rows)
            summaries[name] = summarize_replay(result, horizon, bursts, s, mode)
            (folder / "summary.json").write_text(json.dumps(summaries[name], indent=2) + "\n")
        if len(summaries) > 1:
            write_scheduler_comparison(staging / "scheduler-comparison.csv", summaries)
        (staging / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    return summaries


def write_scheduler_comparison(path: Path, summaries: dict) -> None:
    """A spreadsheet-ready replay comparison with one row per policy and burst episode."""
    fields = (
        "measurement_kind",
        "submitted",
        "completed",
        "on_time_completed",
        "deadline_attainment",
        "deadline_goodput_rps",
        "p95_ttft_s",
        "p95_tbt_s",
        "p95_queue_s",
        "p95_e2e_s",
        "token_throughput_s",
        "scheduler_p95_us",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "policy",
                *fields,
                "burst_start_s",
                "burst_end_s",
                "recovery_status",
                "recovery_s",
            ],
        )
        writer.writeheader()
        for policy, stats in summaries.items():
            common = {field: stats[field] for field in fields}
            for episode in stats["recovery"] or [{"status": "no_burst"}]:
                writer.writerow(
                    {
                        "policy": policy,
                        **common,
                        "burst_start_s": episode.get("burst_start_s"),
                        "burst_end_s": episode.get("burst_end_s"),
                        "recovery_status": episode["status"],
                        "recovery_s": episode.get("recovery_s"),
                    }
                )


REQUEST_COLUMNS = (
    "request_id",
    "arrival_s",
    "input_tokens",
    "output_tokens",
    "deadline_s",
    "phase",
    "status",
    "reason",
    "started_s",
    "finished_s",
    "generated_tokens",
    "low_tokens",
    "queue_s",
    "observed_wait_s",
    "ttft_s",
    "e2e_s",
    "deadline_met",
)
