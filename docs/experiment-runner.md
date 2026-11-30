# ReServe experiment runner

Run the report suites from a ReServe checkout with Python 3.10 or newer.
The launcher at `src/run_experiments.py` writes reports, figures, comparison
tables, and per-request logs. Add `--plan` to inspect the settings and output
paths before a run starts.

## Local commands

From the repository root, activate your CUDA-enabled PyTorch environment and
run the calibrated and measured suites in one command.

```bash
python src/run_experiments.py --both --install
```

Run either suite on its own with the corresponding flag.

```bash
python src/run_experiments.py --simulator --install
python src/run_experiments.py --no-simulator --install
```

`--install` installs the project's Python dependencies for the selected mode.
Keep it for a fresh environment and omit it when those packages are installed.
For CUDA, install a PyTorch build compatible with the GPU and its driver first.

## Kaggle commands

Open the [Kaggle experiment notebook](../notebooks/kaggle_live.ipynb).
Select a GPU accelerator and run its execution cell to launch both suites.
Set `BACKEND` to `"simulator"` for replay only or `"cuda"` for measured inference
only. The notebook uses Internet access to clone the repository, install
dependencies, and download the pinned inputs.

With the checkout at `/kaggle/working/ReServe`, use this notebook shell command
for both suites.

```python
!python /kaggle/working/ReServe/src/run_experiments.py --platform kaggle --both --install
```

The runner creates a run directory under `/kaggle/working`. A combined run
writes one ZIP per backend by default.
For an offline CUDA environment, preinstall the Python packages and pass
`--model-dir` and `--data-dir` with the verified model and prompt cache.

## Backend and workload settings

| Setting | What runs |
| --- | --- |
| `--both` | Run the calibrated simulator, then measure CUDA on the first visible GPU. Check CUDA and the calibration archive before starting. |
| `--simulator` | Accepted Tesla T4 FP16/AWQ calibration, two modeled memory layouts, steady and burst baselines across eight variants, and the matched recovery study. The full preset reproduces 32 baseline and 24 recovery replays. |
| `--no-simulator` | Wall-clock Qwen2.5-1.5B-Instruct inference using real dense CUDA cache tensors and packed-W4 MLP swaps. Both arrival schedules reuse one measured calibration and the same held-out prompt IDs and 20-second budgets. The full preset runs eight configurations, 12 requests per load, and three repetitions per configuration. |
| `--suite quick` | One copy of the trace in the simulator, or six measured requests per CUDA load with a 32-token cap and one repetition. The simulator records an empty probe table if this lighter workload yields no qualifying recovery points. |
| `--out PATH` | Set the exact output directory. A relative path is interpreted from the checkout. Each run gets a fresh directory by default. |
| `--archive` | Produce a ZIP alongside each backend's output directory. Use `--no-archive` on Kaggle to keep just the directories. |

The CUDA run measures the live Qwen backend. The calibrated AWQ memory-layout
comparison and its frozen recovery probes use the simulator. Use the CUDA
tables for measured request and allocator metrics and the simulator tables for
modeled page remapping, restore deficit, and the matched probe analysis.

## Find the outputs

With `--both`, each report and manifest lives under its own backend directory.
When archives are enabled, the parent contains `simulator.zip` and `cuda.zip`.
Each archive is written when its backend finishes, so completed results remain
available if a later stage fails.

| Run | Open first | Main evidence inside that directory |
| --- | --- | --- |
| Simulator | `simulator/report.md` | `baseline/comparison.csv`, `recovery/probe_plan.json`, `recovery/probe-comparison.csv`, and the simulator figures |
| CUDA | `cuda/report.md` | `comparison.csv`, the per-load `live-comparison.csv`, `predictor-calibration.csv` and `prediction-results.csv`, and the burst recovery figures |

In a single-backend run, open `report.md` directly in the printed run directory.

The case folders retain the workload, per-request results, and event logs.
Inspect `report.md` after the command succeeds. Its tables link to the raw
evidence. `experiment-run.json` records the completed run's backend, settings,
and source revision.

## Code map

| Path | Responsibility |
| --- | --- |
| [Experiment launcher](../src/run_experiments.py) | Start the simulator, CUDA measurements, or both |
| [CUDA suite](../src/experiments/live_suite.py) | Share measured calibration and prompt cohorts across live workloads |
| [Simulator suite](../src/experiments/simulator_suite.py) | Join the baseline and recovery replays using the same evidence |
| [Experiment reports](../src/experiments/) | Export result tables, figures and run summaries |
| [Request admission](../src/recovery_serving/scheduler/) | Policy and predictor logic, benchmark adapters, and recovery study |
| [Precision simulator](../src/reserve_sim/) | Model memory use, timing, and weight transitions |
