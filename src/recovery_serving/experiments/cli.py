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
    p.add_argument(
        "--simulator",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the T4-calibrated simulator. Use --no-simulator for real CUDA inference.",
    )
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


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.simulator and any(x is not None for x in (a.model_dir, a.data_dir, a.repeats)):
        p.error("--model-dir, --data-dir and --repeats apply to --no-simulator.")
    if not a.simulator and a.evidence is not None:
        p.error("--evidence applies to --simulator.")
    if a.repeats is not None and a.repeats < 1:
        p.error("--repeats must be positive.")

    checkout = a.repo or Path(__file__).resolve().parents[3]
    repo = checkout.expanduser().resolve()
    if not (repo / "data/burstgpt-scheduler-sample.csv").is_file():
        p.error("Pass --repo with the path to the complete ReServe checkout.")
    kaggle = a.platform == "kaggle"
    backend = "simulator" if a.simulator else "cuda"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"reserve-{backend}-{a.suite}-{stamp}"
    output = path_from(repo, a.out or (KAGGLE_WORK if kaggle else repo / "results") / name)
    pack = kaggle if a.archive is None else a.archive
    archive = output.with_name(output.name + ".zip") if pack else None

    evidence = None
    model_dir = None
    data_dir = None
    if a.simulator:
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
            repo, a.data_dir or (KAGGLE_WORK / "reserve-data" if kaggle else Path("data/live"))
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

    plan = {
        "platform": a.platform,
        "backend": backend,
        "preset": a.suite,
        "checkout": str(repo),
        "output": str(output),
        "archive": str(archive) if archive else None,
        "settings": settings,
    }
    if a.plan:
        print(json.dumps(plan, indent=2))
        return
    if output.exists() or (archive is not None and archive.exists()):
        p.error("Choose a fresh --out directory. Existing results are preserved.")
    if evidence is not None and not evidence.is_file():
        p.error(f"Calibration ZIP missing at {evidence}. Pass --evidence with the accepted ZIP.")
    if model_dir is not None and not model_dir.is_dir():
        p.error(f"Qwen checkpoint directory missing at {model_dir}.")
    if not a.simulator:
        settings["gpu"] = cuda_available(p)
        if kaggle:
            os.environ.setdefault("HF_HOME", str(KAGGLE_WORK / "hf-cache"))
    if a.install:
        extra = ".[analysis]" if a.simulator else ".[live,analysis]"
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", extra], cwd=repo, check=True)
    if util.find_spec("yaml") is None or util.find_spec("matplotlib") is None:
        p.error("Use --install to add the Python dependencies for running and plotting.")
    if not a.simulator:
        try:
            transformers = metadata.version("transformers")
        except metadata.PackageNotFoundError:
            transformers = None
        if transformers != "4.51.3" or util.find_spec("accelerate") is None:
            p.error("Use --install to add the pinned live dependencies.")

    from ..run import environment
    from .report import write_report

    print(f"Running {a.suite} {backend} suite in {output}", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    previous = Path.cwd()
    try:
        os.chdir(repo)
        if a.simulator:
            from .simulator_suite import run_simulator

            run_simulator(repo, output, evidence, a.suite)
        else:
            from .live_suite import run_live

            run_live(repo, output, data_dir, model_dir, a.suite, a.repeats)
        write_report(output, a.simulator)
        manifest = {
            **plan,
            "schema_version": 1,
            "measurement_kind": "profile_backed_cpu_simulation"
            if a.simulator
            else "wall_clock_model_inference",
            "environment": environment(),
            "report": "report.md",
        }
        (output / "experiment-run.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    finally:
        os.chdir(previous)
    print(f"Report: {output / 'report.md'}")
    if archive is not None:
        make_archive(output, archive)
        print(f"Archive: {archive}")


if __name__ == "__main__":
    main()
