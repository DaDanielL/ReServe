# ReServe experiment runner

Run the whole report suite from a ReServe checkout with Python 3.10 or newer.
The `study` command runs every stage for the selected backend and writes a
report, figures, comparison tables, and per-request logs. Add `--plan` to
inspect a run's settings before it starts.

## Local commands

Run the calibrated CPU suite from the repository root.

```bash
python scripts/run_reserve_experiments.py study --platform local --simulator --install
```

Activate your CUDA-enabled PyTorch environment, then run measured inference on
the first visible GPU.

```bash
python scripts/run_reserve_experiments.py study --platform local --no-simulator --install
```

`--install` installs the project's Python dependencies for the selected mode.
Keep it for a fresh environment and omit it when those packages are installed.
For CUDA, install a PyTorch build compatible with the GPU and its driver first.

## Kaggle commands

Open the [Kaggle experiment notebook](../notebooks/kaggle_live.ipynb).
Set `USE_SIMULATOR` in its execution cell and run the cell. For CUDA, select
a GPU accelerator. The default notebook setup uses Internet access to clone
the repository, install dependencies, and download the pinned inputs.

With the checkout at `/kaggle/working/ReServe`, the same commands can run from
a notebook shell cell. Set `--simulator` for the CPU suite.

```bash
python /kaggle/working/ReServe/scripts/run_reserve_experiments.py study --platform kaggle --no-simulator --install
```

The runner creates a run directory and a ZIP in `/kaggle/working` by default.
For an offline CUDA environment, preinstall the Python packages and pass
`--model-dir` and `--data-dir` with the verified model and prompt cache.

## Backend and workload settings

| Setting | What runs |
| --- | --- |
| `--simulator` | Accepted Tesla T4 FP16/AWQ calibration, two modeled memory layouts, steady and burst baselines across eight variants, and the matched recovery study. The full preset reproduces 32 baseline and 24 recovery replays. |
| `--no-simulator` | Wall-clock Qwen2.5-1.5B-Instruct inference using real dense CUDA cache tensors and packed-W4 MLP swaps. Both arrival schedules reuse one measured calibration and the same held-out prompt IDs and 20-second budgets. The full preset runs eight configurations, 12 requests per load, and three repetitions per configuration. |
| `--suite quick` | One copy of the trace in the simulator, or six measured requests per CUDA load with a 32-token cap and one repetition. The simulator records an empty probe table if this lighter workload yields no qualifying recovery points. |
| `--out PATH` | Set the exact output directory. A relative path is interpreted from the checkout. Each run gets a fresh directory by default. |
| `--archive` | Produce a ZIP alongside the output directory. Use `--no-archive` on Kaggle to keep just the directory. |

The CUDA run measures the live Qwen backend. The calibrated AWQ memory-layout
comparison and its frozen recovery probes use the simulator. Use the CUDA
tables for measured request and allocator metrics and the simulator tables for
modeled page remapping, restore deficit, and the matched probe analysis.

## Find the outputs

Start with `report.md` and `experiment-run.json` in the run directory.

| Run | Main evidence |
| --- | --- |
| Simulator | `baseline/comparison.csv`, `recovery/probe_plan.json`, `recovery/probe-comparison.csv`, and the simulator figures |
| CUDA | `comparison.csv`, the per-load `live-comparison.csv`, `predictor-calibration.csv` and `prediction-results.csv`, and the burst recovery figures |

The case folders retain the workload, per-request results, and event logs.
Inspect `report.md` after the command succeeds. Its tables link to the raw
evidence. `experiment-run.json` records the completed run's backend, settings,
and source revision.

## Code map

| Path | Responsibility |
| --- | --- |
| [Trial launcher](../src/recovery_serving/experiments/cli.py) | Select backend and platform, verify dependencies, and package results |
| [CUDA suite](../src/recovery_serving/experiments/live_suite.py) | Share measured calibration and prompt cohorts across live workloads |
| [Simulator suite](../src/recovery_serving/experiments/simulator_suite.py) | Join the baseline and recovery replays using the same evidence |
| [Experiment reports](../src/recovery_serving/experiments/) | Export result tables, figures and run summaries |
| [Request admission](../src/recovery_serving/scheduler/) | Policy and predictor logic, benchmark adapters, and recovery study |
| [Precision simulator](../src/reserve_sim/) | Model memory use, timing, and weight transitions |
