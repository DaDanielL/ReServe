# Independent GPU request-trace validation: next step

The CPU event simulator and its correctness fixtures are implemented. The accepted
bundle already validates operation costs, sampled intermediate q values and directional
switch costs. It does not validate request-level TTFT/end-to-end timelines.

No GPU reference replay was executed for this implementation. A GPU measurement
notebook is not included: the original Capacity and Validation notebook profiles
operations and must not be relabeled as request-trace validation.

## Freeze before measuring

1. Use the accepted Tesla T4 / pinned FP16 and AWQ revisions / SDPA / unfused
   AutoAWQ GEMM / native split-K 8 stack. Keep original FP16 tokenizer for both.
   Record the complete environment again. Never use split-K 1 performance timings.
2. Select fresh disjoint token windows, preferably from the untouched WikiText test
   split at the recorded dataset revision. Verify they were not in the LIS, fit,
   estimator or operation-validation sets. Save raw token IDs, source intervals,
   hashes, seeds and split roles before inference. Do not reuse the included
   synthetic trace as a final policy evaluation workload.
3. Freeze a mild open-loop trace that can finish in both fixed modes at the same
   horizon. Use supported prompts (256, 512 or 1024), short declared output replay
   lengths, and separate homogeneous prefill/decode batches. Preserve the CPU
   batcher's alternation, oldest-last-service order, batch cap, lifetime guard,
   stable ties and known max-new limits. The full admitted pool may exceed eight.
4. Freeze the simulator predictions and source/config/trace hashes. Also freeze the
   engineering targets: TTFT and end-to-end WAPE <=10%, relative P95 error <=15%.
   Use multiple independent repetitions and retain every failed/censored run.

## Measure a separate reference execution

Run a real GPU request replay with a monotonic wall clock and the frozen open-loop
arrivals. Keep already admitted requests and their own DynamicCache states across
iterations. A full prefill emits token 1; N new tokens require N-1 cached decodes.
Fixed output replay lengths avoid comparing different text-dependent EOS behavior.
For equal-context batches, explicitly preserve per-request cache ownership when
combining/splitting native cache tensors. Do not duplicate cached positions or
pretend padded heterogeneous batches have calibrated homogeneous costs.

Match the profiling interval: synchronized host forward duration includes the same
tensor lifetime boundaries. Record tokenization, sampling, Python batching/bookkeeping
and transport overhead separately if present; do not silently charge them as measured
forward time or omit them from a wall-clock claim. CPU control overhead can affect
request timings and must be visible in reference residuals.

Start with q=0 and q=28. Then validate fixed intermediate q on the frozen prefix,
and synchronous incremental switches with real original FP16 backups. Preserve
token counts, positions and cached prefixes. Do not validate the CPU event loop by
feeding its own predicted durations back as 'observations', or by summing independently
measured operation medians and calling that an independent request replay.

Save a separate observed `requests.csv` with the CPU output's ID/status/TTFT/end-to-end
columns, plus arrival/admission/token/completion events, exact batch memberships,
operation intervals, q path, native allocated/reserved/device memory observations,
and transition reader/copy/commit boundaries.

## Compare and decide

```bash
python -m reserve_sim.validation --predicted results/precision-simulator/frozen-prediction/requests.csv --observed gpu-reference/requests.csv --output results/precision-simulator/latency_validation.json
```

The comparator preserves request identity and marks incomplete data separately.
It checks latency targets only. Independently compare operation counts/order,
queue/KV timelines, and native memory peaks with the declared conservative bounds.
Investigate event-order or overhead discrepancies before fitting a new cost model.
If inputs or assumptions change, version the model and collect a new held-out set.

Native DynamicCache memory is not evidence of 64-KiB mapped-page detachment. Report
that scope separately. Mapping/reconstruction delays and compute/copy overlap remain
assumptions until a suitable backend validates them. Keep mapped-page results as
scenario results and run explicit delay/layout sensitivities.

The repository already supplies time-based, drain, and space-based admission policies.
After validation, connect them to the calibrated simulator as described in the
[integration guide](../precision-simulator.md#repository-layout-and-scheduler-connection),
keeping the system/controller/costs/layout/batching/guards identical. Include
static FP16/AWQ baselines and preserve unsupported, unfinished, no-drop and censored
episodes in the final accounting.
