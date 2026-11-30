# ReServe final recovery study

Run this study with Daniel's accepted T4 calibration. These runs are CPU simulations
with measured operation and weight-switch costs. Independent request-level GPU
validation remains the separate procedure described in the
[T4 validation guide](precision-simulator/validation.md).

## Controlled workload comparisons

The baseline replays the same 72 requests under steady and concentrated arrivals in
both memory layouts. The 72 requests are six copies of 12 held-out BurstGPT source
requests. Each policy receives the same prompt shapes, replay lengths, 20-second
deadline budgets, observation horizon and precision controller within a comparison.
The policy uses the disjoint calibration window for length estimates. Only the
executor sees the realized lengths.

The recovery probes use a paired short and long request after the original burst
queue has drained. Each layout has its own no-probe time-based reference. For each
reduced precision level, choose its first reference observation after the last
base prefill where the next restore is physically feasible, the short prefill fits
under the soft restore threshold, and the long prefill would cross it. Both probe
shapes come from the same held-out trace. Freeze every qualifying arrival time
before evaluating any probe policy.

Replay each frozen case with time-based, drain, and space-based admission. Keep
the original burst end marker and track wait and deadline attainment for both
new requests. Each case starts from the same base trace. The probes are repeated
controlled interventions on that trace.

The comparison includes peak live KV, memory beyond FP16 capacity, temporary
staging, cumulative backing detached, and post-burst restore deficit. Read those
fields alongside stable FP16 readiness and request service. See the
[workflow and metric definitions](workflow-and-space-metrics.md).

## Run and inspect

From the repository root, install the project and run both stages.

```bash
python -m pip install -e .
python -m recovery_serving.scheduler.joint_experiment --output results/final-baseline
python -m recovery_serving.scheduler.recovery_study --baseline results/final-baseline --output results/final-probes
```

Both commands use the accepted archive in `data/precision/` by default. Pass
`--evidence PATH` in both stages to use the identical archive recovered from the
original commit. Use fresh output directories for a new run. The baseline
`comparison.csv` covers every policy and layout. The probe stage writes
`probe_plan.json`, a combined `probe-comparison.csv`, and the exact logs and
workload snapshots for each frozen probe.

[Open the joint experiment notebook](../notebooks/ReServe_Joint_Experiment.ipynb).
