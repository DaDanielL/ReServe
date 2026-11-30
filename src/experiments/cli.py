"""Run the ReServe report suite on a local machine or in a Kaggle notebook."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata, util
from pathlib import Path
from tempfile import TemporaryDirectory

from .live_suite import PRESETS
from .simulator_suite import EVIDENCE_NAME, REPLICAS

KAGGLE_WORK = Path("/kaggle/working")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--platform", choices=("local", "kaggle"), default="local")
    modes = p.add_mutually_exclusive_group()
    for flag, backend, description in (
        ("--simulator", "simulator", "Run the T4-calibrated simulator (default)."),
        ("--no-simulator", "cuda", "Measure real CUDA inference."),
        ("--both", "both", "Run the simulator and then CUDA in separate output directories."),
    ):
        modes.add_argument(
            flag, dest="backend", action="store_const", const=backend, help=description
        )
    p.set_defaults(backend="simulator")
    p.add_argument("--suite", choices=("quick", "full"), default="full")
    p.add_argument("--repo", type=Path, help="ReServe checkout")
    p.add_argument("--out", type=Path, help="Fresh output directory, relative to the checkout")
    p.add_argument("--evidence", type=Path, help="Accepted calibration ZIP for the simulator")
    p.add_argument("--model-dir", type=Path, help="Pinned offline Qwen checkpoint for CUDA")
    p.add_argument("--data-dir", type=Path, help="Download cache for CUDA prompt inputs")
    p.add_argument("--repeats", type=int, help="Override CUDA repetitions per policy and load")
    p.add_argument("--install", action="store_true", help="Install the selected Python extras")
    p.add_argument(
        "--archive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also create a ZIP of the outputs (default on Kaggle)",
    )
    p.add_argument("--plan", action="store_true", help="Print settings and exit without running")
    return p


def path_from(repo, path):
    return (repo / Path(path).expanduser()).resolve()


def cuda_available(p):
    try:
        import torch
    except ImportError:
        p.error("Install CUDA-enabled PyTorch in this environment, then rerun the command.")
    if not torch.cuda.is_available():
        p.error(
            "CUDA is unavailable to this Python. Select a Kaggle GPU or activate your CUDA environment."
        )
    return torch.cuda.get_device_name(0)


def make_archive(output, archive):
    with TemporaryDirectory(dir=archive.parent, prefix=".reserve-archive-") as staging:
        packed = shutil.make_archive(
            str(Path(staging) / output.name), "zip", output.parent, output.name
        )
        Path(packed).rename(archive)


def describe_run(a, repo, output, backend, pack):
    if backend == "simulator":
        evidence = path_from(
            repo,
            a.evidence
            or os.environ.get("RESERVE_SIM_EVIDENCE")
            or Path("data/precision") / EVIDENCE_NAME,
        )
        settings = {"replicas": REPLICAS[a.suite], "evidence": str(evidence)}
    else:
        model_dir = path_from(repo, a.model_dir) if a.model_dir is not None else None
        data_dir = path_from(
            repo,
            a.data_dir
            or (KAGGLE_WORK / "reserve-data" if a.platform == "kaggle" else Path("data/live")),
        )
        settings = {
            **asdict(PRESETS[a.suite]),
            "device": "cuda:0",
            "dtype": "float16",
            "data_dir": str(data_dir),
            "model_dir": str(model_dir) if model_dir else None,
        }
        if a.repeats is not None:
            settings["repeats"] = a.repeats

    return {
        "platform": a.platform,
        "backend": backend,
        "preset": a.suite,
        "checkout": str(repo),
        "output": str(output),
        "archive": str(output.with_name(output.name + ".zip")) if pack else None,
        "settings": settings,
    }


def preflight(p, a, repo, plans):
    if "simulator" in plans:
        evidence = Path(plans["simulator"]["settings"]["evidence"])
        if not evidence.is_file():
            p.error(
                f"Calibration ZIP missing at {evidence}. Pass --evidence with the accepted ZIP."
            )
    if "cuda" in plans:
        settings = plans["cuda"]["settings"]
        model_dir = settings["model_dir"]
        if model_dir is not None and not Path(model_dir).is_dir():
            p.error(f"Qwen checkpoint directory missing at {model_dir}.")
        settings["gpu"] = cuda_available(p)
        if a.platform == "kaggle":
            os.environ.setdefault("HF_HOME", str(KAGGLE_WORK / "hf-cache"))
    if a.install:
        extra = ".[live,analysis]" if "cuda" in plans else ".[analysis]"
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", extra], cwd=repo, check=True)
    if util.find_spec("yaml") is None or util.find_spec("matplotlib") is None:
        p.error("Use --install to add the Python dependencies for running and plotting.")
    if "cuda" in plans:
        try:
            transformers = metadata.version("transformers")
        except metadata.PackageNotFoundError:
            transformers = None
        if transformers != "4.51.3" or util.find_spec("accelerate") is None:
            p.error("Use --install to add the pinned live dependencies.")


def run_experiment(repo, plan):
    from recovery_serving.run import environment

    from .report import write_report

    output = Path(plan["output"])
    backend = plan["backend"]
    preset = plan["preset"]
    settings = plan["settings"]
    simulated = backend == "simulator"
    print(f"Running {preset} {backend} suite in {output}", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    if simulated:
        from .simulator_suite import run_simulator

        run_simulator(repo, output, Path(settings["evidence"]), preset)
    else:
        from .live_suite import run_live

        model_dir = settings["model_dir"]
        run_live(
            repo,
            output,
            Path(settings["data_dir"]),
            Path(model_dir) if model_dir else None,
            preset,
            settings["repeats"],
        )
    write_report(output, simulated)
    manifest = {
        **plan,
        "schema_version": 1,
        "measurement_kind": "profile_backed_cpu_simulation"
        if simulated
        else "wall_clock_model_inference",
        "environment": environment(),
        "report": "report.md",
    }
    (output / "experiment-run.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Report: {output / 'report.md'}")
    if plan["archive"]:
        archive = Path(plan["archive"])
        make_archive(output, archive)
        print(f"Archive: {archive}")


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.backend == "simulator" and any(
        x is not None for x in (a.model_dir, a.data_dir, a.repeats)
    ):
        p.error("--model-dir, --data-dir and --repeats require --no-simulator or --both.")
    if a.backend == "cuda" and a.evidence is not None:
        p.error("--evidence requires --simulator or --both.")
    if a.repeats is not None and a.repeats < 1:
        p.error("--repeats must be positive.")

    checkout = a.repo or Path(__file__).resolve().parents[2]
    repo = checkout.expanduser().resolve()
    if not (repo / "data/burstgpt-scheduler-sample.csv").is_file():
        p.error("Pass --repo with the path to the complete ReServe checkout.")
    kaggle = a.platform == "kaggle"
    both = a.backend == "both"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"reserve-{a.backend}-{a.suite}-{stamp}"
    output = path_from(repo, a.out or (KAGGLE_WORK if kaggle else repo / "results") / name)
    pack = kaggle if a.archive is None else a.archive
    backends = ("simulator", "cuda") if both else (a.backend,)
    plans = {
        backend: describe_run(a, repo, output / backend if both else output, backend, pack)
        for backend in backends
    }
    if a.plan:
        preview = (
            {"backend": "both", "output": str(output), "runs": plans} if both else plans[a.backend]
        )
        print(json.dumps(preview, indent=2))
        return
    if output.exists() or any(
        run["archive"] and Path(run["archive"]).exists() for run in plans.values()
    ):
        p.error("Choose a fresh --out directory. Existing results are preserved.")
    preflight(p, a, repo, plans)
    if both:
        output.mkdir(parents=True, exist_ok=False)
    previous = Path.cwd()
    try:
        os.chdir(repo)
        # Run serially so replay and packaging cannot contend with the CUDA measurements.
        for run in plans.values():
            run_experiment(repo, run)
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    main()
