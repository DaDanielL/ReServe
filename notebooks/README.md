# ReServe notebooks

| Start here | What it runs |
| --- | --- |
| [Joint experiment](ReServe_Joint_Experiment.ipynb) | Compare admission policies using the same FP16/AWQ controller and T4-calibrated simulator. It uses the accepted archive described in the [calibration setup](../data/precision/README.md). |
| [Scheduler](ReServe_Scheduler.ipynb) | Run the live Qwen scheduler on a CUDA device or run the quick CPU replay. |
| [Precision simulator](ReServe_Precision_Simulator.ipynb) | Inspect Daniel's controller, memory ledger, and layer transitions with the accepted calibration and correctness traces. |
| [Kaggle GPU launcher](kaggle_live.ipynb) | Run the live Qwen experiment on one Kaggle GPU. |
| [Kaggle setup check](kaggle_start.ipynb) | Verify the checkout and dependencies with the smoke harness. |

The [profiling notebooks](profiling/) collect or verify the inputs to the precision
simulator. They cover [AWQ timing](profiling/awq_profiling.ipynb),
[FP16/AWQ compatibility](profiling/fp16_awq_compatibility.ipynb),
[intermediate-layer profiling](profiling/lis_intermediate_profiling.ipynb), and
[memory profiling](profiling/mem_profiling.ipynb).

The checkout includes the [accepted T4 calibration archive](../data/precision/capacity_validation_20261128T034846_062427Z.zip)
at the simulator's default path. The [original profiling archives](../data/precision/profiling/)
are retained alongside it. Generated runs go in [results](../results/).

## Repository map

| Path | Responsibility |
| --- | --- |
| [src/recovery_serving](../src/recovery_serving/) | Request workload, scheduler policies, GPU benchmark, and the joint experiment adapter and runner. |
| [src/reserve_sim](../src/reserve_sim/) | T4 evidence loader, FP16/AWQ controller, memory ledger, and event execution. |
| [scripts](../scripts/) | Checkout commands for running experiments, plotting results, and checking the environment. |
| [configs](../configs/) | Experiment presets and smoke settings. |
| [data](../data/) and [results](../results/) | Input traces and calibration setup, and the location of generated results. |
| [tests/scheduler](../tests/scheduler/), [tests/integration](../tests/integration/), and [test_simulator.py](../tests/test_simulator.py) | Scheduler and live-run checks, joint checks, and precision-simulator checks. |

[Follow a request through recovery and see the space metrics](../docs/workflow-and-space-metrics.md).
