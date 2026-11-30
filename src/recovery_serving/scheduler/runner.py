"""Run ReServe's scheduler experiments from a checkout of ReServe.

Use study --help for the one-line simulator and CUDA reports.
Use quick (also called quick-live) to measure Qwen on a CUDA GPU.
Use all for the full GPU suite. The replay and quick-replay stages run CPU simulations.
Use --plan to print the commands or --help for settings. Run stages sequentially.
A comparison lasts until all its policies/repetitions have finished. Completed
comparisons resume on rerun. The repository's live runner restarts an interrupted
comparison from its beginning. Using a different --out keeps old results intact.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ..experiments.live_report import live_runs, write_live_csv, write_live_plots

__all__ = ["launch", "live_runs", "main", "write_live_csv", "write_live_plots"]

LIVE = ["-m", "recovery_serving.live"]
REPLAY = ["-m", "recovery_serving.run"]
GPU_STAGES = ("pilot", "gpu", "extended")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def case_signature(repo):
    # Include tracked local modifications so a resume cannot silently mix code.
    patch = subprocess.check_output(["git", "-C", str(repo), "diff", "--binary", "HEAD"])
    return {
        "commit": git(repo, "rev-parse", "HEAD"),
        "patch_sha256": hashlib.sha256(patch).hexdigest(),
    }


def launch(opts):
    repo = opts.repo.resolve()
    if not (repo / "src/recovery_serving/live.py").is_file():
        raise SystemExit("Run from the ReServe checkout or pass --repo PATH.")
    sys.path.insert(0, str(repo / "src"))
    out = (repo / opts.out).resolve()
    data = (repo / "data/live").resolve()
    code = case_signature(repo)
    env = dict(
        os.environ, PYTHONPATH=str(repo / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    phases = GPU_STAGES if opts.stage == "all" else [opts.stage]
    gpu_info = None
    if not opts.plan and any(
        phase in phases for phase in ("quick", "quick-live", "gpu", "pilot", "extended")
    ):
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "This experiment requires a CUDA-enabled PyTorch installation."
            ) from exc

        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA is unavailable to this Python. Check nvidia-smi and the PyTorch build."
            )
        gpu_info = [torch.cuda.get_device_name(0), str(torch.__version__), str(torch.version.cuda)]
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
            "| PyTorch:",
            torch.__version__,
            "| CUDA:",
            torch.version.cuda,
        )
    print("Source commit:", code["commit"], "| Output:", out, flush=True)

    def run_case(name, args, *, live=False, figs=False):
        target = out / name
        cmd = [sys.executable, *map(str, args), "--output", str(target)]
        print(f"\n[{name}] {subprocess.list2cmdline(cmd)}", flush=True)
        if opts.plan:
            return target
        signature = {**code, "args": cmd[1:]}
        if live:
            signature["gpu"] = gpu_info
        # Verify the source budget file when replaying frozen deadlines across loads.
        if "--budgets" in cmd:
            budget = Path(cmd[cmd.index("--budgets") + 1])
            signature["budget_sha256"] = hashlib.sha256(budget.read_bytes()).hexdigest()
        marker = out / "_commands" / (name + ".json")
        marker.parent.mkdir(parents=True, exist_ok=True)
        if marker.exists():
            if json.loads(marker.read_text(encoding="utf-8")) != signature:
                raise SystemExit(
                    f"{name} has different settings or source. Use a fresh --out directory."
                )
        elif target.exists():
            raise SystemExit(
                f"{target} already exists without a matching command. Choose a fresh --out."
            )
        else:
            with marker.open("x", encoding="utf-8") as stream:
                json.dump(signature, stream, indent=2)
        if target.exists():
            if not all((target / f).is_file() for f in ("summary.json", "run.json")):
                raise SystemExit(f"Incomplete existing result at {target}. Choose a fresh --out.")
            print("Reusing completed comparison.", flush=True)
        elif live:
            subprocess.run(cmd, cwd=repo, env=env, check=True)
        else:
            with marker.with_suffix(".log").open("w", encoding="utf-8") as output_log:
                subprocess.run(cmd, cwd=repo, env=env, check=True, stdout=output_log)
        if live:
            write_live_csv(target)
            if not all(
                (target / f).is_file()
                for f in ("predictor-calibration.csv", "prediction-results.csv")
            ):
                from recovery_serving.prediction_data import export_prediction_data

                export_prediction_data(target)
            if figs:
                write_live_plots(target)
            summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
            for label, stats in sorted(summary.items()):
                if label.startswith("rep-01"):
                    print(
                        f"  {label}: {stats['natural_eos']}/{stats['requests']} natural completions, "
                        f"{stats['length_capped']} capped, {stats['low_switches']} high-to-low switches."
                    )
        return target

    high = opts.high_kv_tokens
    cap = opts.max_new_tokens or 256
    live = LIVE + [
        "--device",
        "cuda:0",
        "--dtype",
        "float16",
        "--data-dir",
        data,
        "--seed",
        opts.seed,
    ]
    if opts.model_dir:
        live += ["--model-dir", opts.model_dir.resolve()]
    jit = live + ["--source", "jitserve", "--max-new-tokens", cap, "--high-kv-tokens", high]
    full = ["--calibration", 24, "--requests", 24, "--repeats", opts.repeats]
    seed_tag = f"s{opts.seed}"
    if "quick-replay" in phases:
        target = run_case("quick-cpu", REPLAY + ["--config", "configs/scheduler-quick.yaml"])
        print("Scheduler results:", target / "scheduler-comparison.csv", flush=True)
    if "quick" in phases or "quick-live" in phases:
        from recovery_serving.scheduler.admission import SCHEDULER_POLICIES

        variants = (
            (*SCHEDULER_POLICIES, "pressure") if opts.include_pressure else SCHEDULER_POLICIES
        )
        target = run_case(
            "quick-live-" + seed_tag,
            live
            + [
                "--source",
                "jitserve",
                "--arrival-trace",
                repo / "data/burstgpt-scheduler-sample.csv",
                "--burst-start",
                126000,
                "--arrival-scale",
                opts.scale,
                "--calibration",
                4,
                "--requests",
                6,
                "--repeats",
                1,
                "--batch-size",
                2,
                "--max-prompt-tokens",
                128,
                "--max-new-tokens",
                opts.max_new_tokens or 32,
                "--high-kv-tokens",
                high,
                "--variants",
                *variants,
            ],
            live=True,
        )
        print("Scheduler results:", target / "live-comparison.csv", flush=True)
        print("Length predictor training data:", target / "predictor-calibration.csv", flush=True)
        print("Held-out predictions and outcomes:", target / "prediction-results.csv", flush=True)

    if "pilot" in phases:
        # Both pilot cohorts are prefixes of the eventual 24 calibration prompts.
        # The evaluation prompts and arrival window are held out from tuning.
        run_case(
            "gpu-wiring-" + seed_tag,
            live
            + [
                "--source",
                "jitserve",
                "--burst-start",
                28800,
                "--calibration",
                2,
                "--requests",
                3,
                "--max-new-tokens",
                4,
                "--down-queue",
                1,
                "--up-queue",
                0,
                "--variants",
                "fixed_high",
                "space-based",
            ],
            live=True,
        )
        run_case(
            "gpu-pilot-" + seed_tag,
            jit
            + [
                "--burst-start",
                28800,
                "--arrival-scale",
                opts.scale,
                "--calibration",
                6,
                "--requests",
                8,
                "--variants",
                "fixed_high",
                "time-based",
                "space-based",
            ],
            live=True,
            figs=True,
        )

    if "replay" in phases:
        # Software checks, synthetic stress tests, and one held-out public trace.
        base = REPLAY + ["--config", "configs/scheduler.yaml"]
        severe = []
        for case, flags in [
            ("steady", ["--steady-control"]),
            ("mild", ["--scenario", "mild"]),
            ("severe", []),
            ("long-tail", ["--scenario", "long-tail"]),
            ("underpredict", ["--prediction-scale", "0.5"]),
            ("overpredict", ["--prediction-scale", "1.5"]),
            ("zero-transfer", ["--restore-s", "0"]),
            ("tight-deadline", ["--deadline-budget-s", "0.4"]),
        ]:
            for seed in (41, 42, 43):
                path = run_case(f"replay-{case}-{seed}", base + ["--seed", seed, *flags])
                if case == "severe":
                    severe.append(path)
        trace = data / "BurstGPT_1.csv"
        if not opts.plan:
            from recovery_serving.live_data import source_file

            trace = source_file("burstgpt", data)
        run_case(
            "replay-burstgpt",
            REPLAY + ["--config", "configs/scheduler-burstgpt.yaml", "--burstgpt", trace],
        )
        plot = repo / "scripts/plot_replay.py"
        destination = out / "replay-severe-figures"
        if opts.plan:
            print(
                subprocess.list2cmdline(
                    [sys.executable, str(plot), *map(str, severe), "--output", str(destination)]
                )
            )
        elif not destination.exists():
            with tempfile.TemporaryDirectory(dir=out) as temp:
                stage = Path(temp) / "figures"
                subprocess.run(
                    [sys.executable, str(plot), *map(str, severe), "--output", str(stage)],
                    cwd=repo,
                    env=env,
                    check=True,
                )
                stage.rename(destination)

    if "gpu" in phases:
        nominal = run_case(
            "gpu-jit-nominal-" + seed_tag,
            jit + full + ["--arrival-scale", opts.scale],
            live=True,
            figs=True,
        )
        for name, scale in (("wider-gaps", opts.scale * 4), ("tighter-gaps", opts.scale / 4)):
            run_case(
                f"gpu-jit-{name}-{seed_tag}",
                jit
                + full
                + [
                    "--arrival-scale",
                    scale,
                    "--deadline-mode",
                    "provided",
                    "--budgets",
                    nominal / "budgets.csv",
                ],
                live=True,
                figs=True,
            )

    if "extended" in phases:
        for mode in ("artifact", "jitserve-20s"):
            run_case(
                f"gpu-jit-{mode}-{seed_tag}",
                jit + full + ["--arrival-scale", opts.scale, "--deadline-mode", mode],
                live=True,
                figs=True,
            )
        run_case(
            "gpu-qwen-math-" + seed_tag,
            live
            + full
            + [
                "--source",
                "qwen-math",
                "--arrival-scale",
                opts.scale,
                "--max-new-tokens",
                2048,
                "--high-kv-tokens",
                4096,
            ],
            live=True,
            figs=True,
        )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["study"]:
        from ..experiments.cli import main as study_main

        return study_main(argv[1:])
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "stage", choices=["quick", "quick-live", *GPU_STAGES, "all", "quick-replay", "replay"]
    )
    p.add_argument(
        "--repo",
        type=Path,
        default=Path.cwd(),
        help="ReServe checkout (default: current directory)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("results/device-suite"),
        help="Output root, relative to repo or absolute",
    )
    p.add_argument(
        "--seed", type=int, default=42, help="Live prompt-split seed; replay always uses 41, 42, 43"
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Full live measurements per policy on each frozen cohort",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=0.02,
        help="Nominal multiplier on real BurstGPT interarrival gaps",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        help="JITServe output cap (default 32 for quick and 256 for full runs; math uses 2048)",
    )
    p.add_argument(
        "--high-kv-tokens", type=int, default=1024, help="JITServe high-mode logical KV allowance"
    )
    p.add_argument(
        "--model-dir", type=Path, help="Optional pinned offline Qwen checkpoint directory"
    )
    p.add_argument(
        "--include-pressure",
        action="store_true",
        help="Include the pressure baseline in the quick CUDA comparison",
    )
    p.add_argument(
        "--plan",
        action="store_true",
        help="List commands without downloading inputs or running models",
    )
    opts = p.parse_args(argv)
    if opts.include_pressure and opts.stage not in ("quick", "quick-live"):
        p.error("--include-pressure is only supported by quick and quick-live.")
    if (
        opts.repeats < 1
        or not math.isfinite(opts.scale)
        or opts.scale <= 0
        or (opts.max_new_tokens is not None and opts.max_new_tokens < 2)
    ):
        p.error("Use positive repeats and arrival scale, and an output cap of at least two tokens.")
    launch(opts)


if __name__ == "__main__":
    main()
