"""Matched steady and burst experiments on one CUDA device."""

import csv
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class LivePreset:
    calibration: int
    requests: int
    repeats: int
    max_prompt_tokens: int
    max_new_tokens: int
    batch_size: int
    steady_gap_s: float


PRESETS = {
    "quick": LivePreset(4, 6, 1, 128, 32, 2, 0.25),
    "full": LivePreset(24, 12, 3, 512, 256, 4, 1.5),
}


def arrival_schedules(trace, steady_gap_s):
    steady = [{**row, "arrival_s": i * steady_gap_s} for i, row in enumerate(trace)]
    return (("steady", steady, []), ("burst", trace, [(0.0, trace[-1]["arrival_s"])]))


def run_live(repo, output, data_dir, model_dir, preset, repeats):
    from recovery_serving.live_model import QwenEngine
    from recovery_serving.scheduler.live import execute, parser, prepare, validate
    from recovery_serving.scheduler.live_data import arrival_trace
    from recovery_serving.scheduler.prediction_data import export_prediction_data

    from .live_report import write_live_csv, write_live_plots

    settings = PRESETS[preset]
    args = parser().parse_args(["--output", str(output)])
    vars(args).update(
        device="cuda:0",
        dtype="float16",
        source="jitserve",
        deadline_mode="jitserve-20s",
        calibration=settings.calibration,
        requests=settings.requests,
        repeats=settings.repeats if repeats is None else repeats,
        max_prompt_tokens=settings.max_prompt_tokens,
        max_new_tokens=settings.max_new_tokens,
        batch_size=settings.batch_size,
        data_dir=data_dir,
        model_dir=model_dir,
        arrival_trace=repo / "data" / "burstgpt-scheduler-sample.csv",
        arrival_scale=0.001,
    )
    validate(args)
    trace = arrival_trace(
        args.data_dir, args.requests, args.burst_start, args.arrival_scale, args.arrival_trace
    )
    engine = QwenEngine(args.model_dir, args.device, args.dtype, args.swap_layers)
    prepared = prepare(args, engine)
    rows = []
    for load, arrivals, bursts in arrival_schedules(trace, settings.steady_gap_s):
        print(f"Running the {load} CUDA workload", flush=True)
        target = output / load
        args.output = target
        with TemporaryDirectory(dir=output, prefix=".live-") as tmp:
            staging = Path(tmp) / load
            staging.mkdir()
            execute(
                args, staging, engine, prepared=prepared, trace=arrivals, bursts=bursts, load=load
            )
            export_prediction_data(staging)
            comparison = write_live_csv(staging)
            if bursts:
                write_live_plots(staging)
            with comparison.open(encoding="utf-8", newline="") as stream:
                rows.extend({"workload": load, **row} for row in csv.DictReader(stream))
            staging.rename(target)
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
