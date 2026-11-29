# ReServe precision-switching simulator

This is a working CPU discrete-event simulator for the frozen Qwen2.5-1.5B
FP16 ↔ AWQ whole-layer path. It reads the accepted T4 measurements, simulates
request arrivals and generation, grows and releases FP16 KV blocks, and performs
incremental drops and reverse restoration with explicit nonzero transition costs.

Python 3.10 or newer is sufficient. The simulator uses only the standard library;
the repository's shared install also declares PyYAML for the scheduler. The simulator
performs no GPU calls, model downloads, real-time sleeps, or profiling reruns.

## Start here

From the ReServe repository root, install the project:

```bash
python -m pip install -e '.[analysis,dev]'
```

Copy the accepted `capacity_validation_20261128T034846_062427Z.zip` from the
original simulator bundle's `evidence/` directory into `data/precision/`.
Alternatively set `RESERVE_SIM_EVIDENCE` to its absolute path, or pass
`--evidence PATH` before the CLI subcommand. The accepted archive SHA-256 is
`b2d7cfdda75f0b3587238c19bb1d233f2296c0753aee2a8c2f6bb24f876d275a`.
See [input setup](../data/precision/README.md). Calibration archives are not committed
or downloaded automatically.

Run these commands with a new output directory for each run:

```bash
python -m reserve_sim audit
python -m unittest discover -s tests -v
reserve-sim fixture --output results/precision-simulator/hand-fixture
reserve-sim run --trace data/precision/traces/no_pressure.json --output results/precision-simulator/no-pressure
reserve-sim run --trace data/precision/traces/pressure_recovery.json --output results/precision-simulator/pressure-primary
reserve-sim run --trace data/precision/traces/pressure_recovery.json --scenario reference_coexistence --output results/precision-simulator/pressure-reference
```

`python -m reserve_sim` and `reserve-sim` use the same entry point. Existing output
directories are never overwritten. The accepted archive embeds the older evidence
chain, so separate profiling ZIPs and the original GPU measurement notebook are
unnecessary for these commands. To run only the simulator tests, use
`python -m unittest discover -s tests -p 'test_simulator.py' -v`.

Without calibration, the evidence-dependent tests explicitly skip. Independent
memory/controller/event/validation and package checks still run. An explicitly
configured missing archive or an archive that fails identity checks causes a
failure. A skipped test suite does not establish calibrated replay correctness.

For a notebook workflow, open
[`notebooks/ReServe_Precision_Simulator.ipynb`](../notebooks/ReServe_Precision_Simulator.ipynb)
from the checkout and run the cells in order after installing the project in that
kernel. The notebook uses the Python modules in `src/reserve_sim/`.
Its plotting cell is optional and requires Matplotlib; all simulation and tests
work with the standard library alone.

## What is implemented

- Complete identity/hash verification of the accepted archive and its 534
  manifest entries, model/backend identity, frozen LIS order, capacity specification,
  fitting roles, and shape coverage.
- Original frozen cost lookup: q interpolation and same-dispatch bilinear shape
  interpolation, with no extrapolation. Validation configurations remain held out.
- One shared committed q in 0…28, adjacent whole-layer transitions, original FP16
  restoration, and the frozen reverse order. Copy/preparation/commit costs are
  charged once using one coherent post-reader trial per layer/direction.
- Request-owned live blocks, empty attached backing, delayed reader fences,
  detachment, exclusive D reservations, safe commits, and a budget check on every
  logged allocation and transition state.
- Shared 85%/70% thresholds, three-observation persistence, 100-ms queue condition,
  10-ms idle ticks, hard safety actions, and pre-copy cancellation/atomic completion.
- A resident request pool larger than eight. Operations use equal-context batches
  of 1, 2, 4, or 8 with deterministic round robin and separate full prefill/decode.
- FCFS diagnostic admission, dynamic precision, fixed FP16, fixed AWQ, and fixed
  intermediate-q diagnostics. The final cost-aware/drain/recovery-aware admission
  comparison is a later step after independent GPU request-trace validation.
- Per-request TTFT/end-to-end/ITL, explicit unsupported and censored outcomes,
  SLO denominators, token exposure by q, transition timelines and recovery outcomes.

## Correctness results and reproduction

The original standalone bundle contains generated correctness runs and an optional
plot. Those generated outputs are not committed to this repository. The commands
above reproduce them under ignored `results/precision-simulator/` directories.
The [verification record](precision-simulator/verification.md) preserves the original
synthetic results and their interpretation.

The hand fixture reproduces commits at **37.1 ms and 87.1 ms**, with 35 and 30
empty units detached. Those units/times are illustrative and are not T4 measurements.

The request-pressure fixture admits up to **40 resident requests**, generates all
**2,600 tokens**, exceeds the declared FP16 KV capacity, and returns to q=0 in both
memory scenarios. These are synthetic correctness/feasibility results. They do not
establish GPU request latency accuracy, semantic quality, or scheduler gains.

## Frozen behavior and important assumptions

The primary scenario is `page_remapped`; `reference_coexistence` charges the full
destination while the source still exists. Their W/D arrays and B/R/H constants
come directly from the accepted `capacity_spec.json`. Neither run proves physical
elastic page mapping. Default detachment and primary mapping delays are declared
0.1-ms assumptions. Default extra reader delay is zero because this executor waits
for each serial forward before switching; the hand fixture explicitly uses 2 ms.

The elapsed-time default is synchronized host operation duration. GPU duration is
available with `--basis gpu` as a diagnostic; transition duration remains the
measured post-reader synchronous host interval. Compute and copy do not overlap.
Dequantization and dispatch overhead are already in operation costs.

All modes reserve lifetime blocks using known prompt/max-new limits. Dynamic
admission uses C[28]; static modes use their fixed capacity. Actual blocks grow
only as needed. A dynamic prefill must also leave a route to the next adjacent
drop, including its full D and the next decode growth. If it would consume that
staging room, it remains queued while the unchanged controller accumulates eligible
observations. This shared safety rule prevents admission from making an otherwise
necessary future transition impossible. No logical budget is reduced to obtain a result.
The controller's N_need uses the next selected decode batch and exposed prefill candidate.
The separate prefill staging guard conservatively protects one step of growth across
the admitted pool while deciding whether to admit more work.

Prefill produces generated token 1 and caches the prompt. Each subsequent decode
consumes the prior output token and produces the next. Thus a completed request
has `cached_tokens = prompt_tokens + generated_tokens - 1`. The final unused output
token does not require a further decode. Maximum-context requests never invoke the
conservative 2,048→2,049 cache probe from calibration.

Only the execution model holds `replay_new_tokens`. Request/controller observations
contain known limits and observed progress. Future arrivals and the optional offline
`analysis.burst_end_ms` are not provided to the controller.

Coverage is intentionally conservative: the first implementation requires a supported
singleton fallback at every reachable q. For example, some prompt lengths near the
AWQ dispatch boundary are reported as unsupported even if a particular larger batch
could run. There is no padding, truncation, heterogeneous batching, or zero-cost fallback.

## Trace format

```json
{
  "schema_version": 1,
  "horizon_ms": 5000,
  "analysis": {"burst_end_ms": 1000},
  "requests": [
    {
      "request_id": "r000",
      "arrival_ms": 0,
      "prompt_tokens": 256,
      "max_new_tokens": 32,
      "replay_new_tokens": 8,
      "deadline_ms": 5000
    }
  ]
}
```

Times are milliseconds; deadline is absolute from replay start. `ttft_slo_ms` is an
optional relative TTFT limit. Stable ties use `(arrival_ms, request_id)` with lexical
IDs. Every request remains in the output, including unsupported requests, requests
still waiting/active at the horizon, and requests that have not arrived yet.

SLO attainment uses all arrived requests with declared SLOs; unsupported/unfinished
requests fail that denominator. No declared SLO yields null goodput/attainment.
Latency quantiles label their observed/completed denominator and must be read with
unfinished counts. Throughput uses the common full observation horizon.

## Output files

| File | Contents |
| --- | --- |
| `manifest.json` | Source/configuration/trace hashes, calibration identity, units and provenance |
| `workload.json` | Exact frozen replay input, including executor-only outcomes |
| `events.jsonl` | Ordered arrivals, allocations, observations, transitions, tokens and completions |
| `operations.jsonl` | Whole-batch durations and exact request IDs/shape/q |
| `requests.csv` | Per-request outcomes, queue/TTFT/end-to-end/ITL and censoring |
| `summary.json` | Explicit denominators, exposure, budgets and recovery episodes |

`time_by_committed_q_ms` tracks the committed configuration even while a replacement
temporarily prevents execution. Token exposure records the actual q of completed
operations. They are different measures. Wait, detachment and copy intervals can
overlap in logs and should not be blindly summed.

## Next research step

Read the [GPU request-trace validation procedure](precision-simulator/validation.md). Freeze
fresh request windows, replay arrivals, batching, limits and targets before GPU
execution. Compare fixed FP16/AWQ first, then intermediate and switching cases.
The included latency comparator accepts measured results; no GPU validation result
is fabricated or bundled.

## Repository layout and scheduler connection

The original bundle was prepared against repository commit
`06b66fd26c3089eca81832d340e02560bb1df366`. Its statement that the scheduler was a
placeholder is historical. The repository now contains implemented admission
policies and both reference replay and live experiment runners.

| Path | Responsibility |
| --- | --- |
| `src/reserve_sim/` | Measured costs, logical clock, memory ledger, controller, transition executor, request replay, reporting, and latency comparator |
| `tests/test_simulator.py` | Imported correctness suite plus package/CLI checks |
| `data/precision/traces/` | Synthetic no-pressure and pressure/recovery fixtures |
| `data/precision/` | Default location for the ignored accepted calibration archive |
| `notebooks/ReServe_Precision_Simulator.ipynb` | Launcher and optional plotting for the same installed simulator |
| `src/recovery_serving/scheduler/` | Existing FCFS, length-based, time-based, drain, and space-based policies and their experiment runners |

This import makes the measured simulator installable and runnable. Its `Simulator`
still has FCFS diagnostic admission and does not call the repository's
`RecoveryAwareScheduler`. The existing scheduler CPU replay has its own reference
timing/controller model and defaults to artificial fixture data.

The next integration should reuse `RecoveryAwareScheduler.plan()` rather than
duplicate policies. At admission boundaries, an adapter must provide:

1. Observable waiting/running request views, public generation limits, and converted
   timestamps. The simulator uses milliseconds; the scheduler uses seconds.
2. `AdmissionState` budgets derived from the real `MemoryLedger`, including next-step
   growth, lifetime reservations, drop staging, and transfer freezes.
3. `RestoreStep` derived from the next adjacent restore's target capacity,
   destination/backing requirements, and blocks that cannot detach yet.
4. Service estimates from `OperationCosts` on supported shapes and the committed q,
   plus output-length predictions fitted on a separate calibration request split.

Preserve request-owned cache accounting: this simulator caches
`prompt_tokens + generated_tokens - 1` after an operation. Reconcile that with the
scheduler's conservative block forecasts. The measured engine performs separate
homogeneous prefill/decode operations in batches of 1, 2, 4, or 8; the reference
replay models mixed iterations. Do not reuse mixed-batch timing or impose its active
pool limit without changing and validating the measurement model. Keep hidden output
lengths and offline burst labels out of scheduler inputs. Compare policies with the
same measured costs, controller, layout, batching, safety guards, and workload.
