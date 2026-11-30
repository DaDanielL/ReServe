# Request workflow and space metrics

The [joint experiment](../notebooks/ReServe_Joint_Experiment.ipynb) replays a request trace
on the CPU using Daniel's T4 measurements for operation and transition costs. The
experiment changes the admission policy while holding the controller, memory layout,
batcher, deadlines, and workload fixed within each comparison.
The [accepted archive](../data/precision/capacity_validation_20261128T034846_062427Z.zip)
is included at the simulator's default input path.

## From arrival to FP16 recovery

1. **Enqueue the request.** At its scheduled arrival, a supported request joins the
   waiting queue. The scheduler can see its prompt length, output cap, and deadline.
   The executor holds the recorded output length privately. The queue uses the same
   observable fields for every policy.
2. **Propose a prefill.** At a decision boundary, the scheduler proposes which
   waiting requests should begin. Time-based prioritizes requests with the least
   time left after estimated service time. Space-based also forecasts how much KV
   cache the proposed requests could still hold when the next layer can be restored.
   The shared batcher chooses a supported equal-length prefill batch. Existing
   requests' next decode allocations and the shared memory guards govern actual
   admission. The simulator also checks a logical lifetime allowance for output
   growth up to the known cap. The memory ledger charges KV backing as it is
   attached. [Scheduler adapter](../src/recovery_serving/scheduler/precision_adapter.py)
3. **Prefill and decode.** Prefill processes the prompt, allocates its KV cache
   (attention state saved for later tokens), and produces output token 1. Decode
   produces further tokens and grows request-owned KV by one cache position per
   step. The model serves with the current committed layer configuration.
4. **Open more cache space under pressure.** If demand crosses the controller's
   pressure threshold for the required observations, or reaches a hard pressure
   condition, the controller can replace FP16 layer weights with smaller AWQ weights.
   This leaves room for more KV while keeping live cache intact. A layer switch
   accounts for both its temporary destination storage and its final memory budget.
   In the serial simulator, newly arriving requests wait during the switch.
5. **Release KV, reclaim backing, and restore.** A completed request releases its
   cache blocks. Empty blocks can be reused for another request when their GPU
   readers finish. They become room for weights when the controller detaches the
   backing. The controller separately checks whether the next restore can fit and
   whether the queue and persistence rules permit it. It reserves destination
   space, loads the original layer, and commits it after the copy completes. Each
   layer is restored in reverse order. Full FP16 is ready when the final layer
   commits at `q = 0`. The joint experiment checks that FP16 then holds for one
   second. [Memory ledger and transition executor](../src/reserve_sim/)

The default drop rule responds to demand reaching 85% of the current KV capacity
or a memory-blocked wait exceeding 100 ms for three eligible observations.
Hard pressure can trigger a drop immediately. Restoration requires three
eligible observations with demand at or below 70% of the next configuration's
KV capacity and the oldest queued request waiting at most 100 ms. A transition
also has to pass the exact byte and reader-fence checks.
[Controller defaults](../src/reserve_sim/control.py)

## Space-first metrics

Use the simulator's 16-token KV block as the basic unit and convert bytes to MiB
using the block charge in `capacity_spec.json`. The current accepted spec charges
512 KiB per block. Live KV is request-owned. Attached KV includes live KV, empty
reusable blocks, and empty blocks still waiting for a reader fence. A reader fence
marks when outstanding use of the block has completed.

| Metric | Definition | How to obtain it |
| --- | --- | --- |
| **Peak live KV** | Maximum request-owned KV blocks or MiB. This is the largest cache demand actually served. | `live_blocks` in `events.jsonl`, or `peak_live_blocks` in the comparison CSV. |
| **Peak charged memory and minimum headroom** | Weights + attached KV + fixed runtime and safety reserves + in-flight weight destination reservation. Headroom is the declared GPU budget minus that total. | `charged_bytes`, `B_bytes`, and `in_flight_D_bytes` in the event log. Report separate modeled and native GPU quantities. |
| **Extra cache capacity and use** | At a committed setting, subtract FP16 KV capacity from the current KV capacity. Separately count the maximum live KV above the FP16 capacity. | Compute capacity from the accepted spec per layer setting and join to committed `q` and `live_blocks`. |
| **Next-layer restore deficit** | Additional KV blocks that must become available to fit the next FP16 layer, including its temporary destination backing. Report the peak deficit and block-seconds of deficit after the burst. | Derive from controller observations and the frozen capacity spec using the rule below. |
| **Cache released and backing reclaimed** | Report blocks released by completed requests and blocks detached for weight restoration. Track empty reusable and pending-reader blocks separately. | Sum `released_blocks` at completion. Attribute `empty_backing_detached` to the corresponding restore, and use the snapshot counts for the empty-block time series. |
| **Safety** | Budget violations and live KV evictions, and peak destination reservation in MiB. | Check all logged budgets and transition allocation events. |

### Compute the next-layer restore deficit

For a restore from the current setting `q` to `q - 1`, let `C_target` be the
target's steady-state KV capacity. Let `C_copy` be the number of KV blocks that
fit alongside the current weights and the next layer's temporary destination
reservation. The hard limit is the smaller of these two capacities.

```text
C_target = floor((budget - runtime_reserve - safety_headroom - target_weights) / block_bytes)
C_copy = floor((budget - runtime_reserve - safety_headroom - current_weights - staging) / block_bytes)
restore_limit = min(C_target, C_copy)
deficit_blocks = max(0, mandatory_next_step_blocks + pending_empty_blocks - restore_limit)
```

`mandatory_next_step_blocks` is the current live KV plus the next decode batch's
required growth. Pending empty blocks still occupy backing. Compute this deficit
at each controller observation before a transfer while at reduced precision.
For the block-seconds metric, hold each sampled value until the next observation
or switch boundary, then sum deficit × interval seconds after the burst. Mark
episodes with no observed downgrade separately. A zero space deficit records
enough storage at that observation. Reader fences and controller eligibility still
determine when copying can start.

If mandatory demand is 124 blocks, there are no pending empty blocks, and the
restore limit is 120, the deficit is four blocks or 2 MiB. The controller can
reevaluate restoration as soon as the required space is reclaimable.

## Read space together with service performance

- Plot attached KV, live KV, and the next-layer restore limit over time. Mark
  the burst end, first physical feasibility, first controller eligibility,
  copy start, and final FP16 commit. This separates pressure caused by KV
  occupancy from waiting for controller policy and copying weights.
- Report post-burst time to stable FP16 together with the fraction of generated
  tokens served at reduced precision. Use the same one-second stability check.
  Show runs that never switched and runs that ended before recovery explicitly.
- Report deadline goodput (on-time completions per observation second), P95 time
  to first token, and P95 admission wait for long requests with completion counts.
  A scheduler can reduce occupied space by leaving more requests in the queue.
  The service metrics show the cost of that choice.

The joint runner writes the headline space metrics alongside latency and
goodput in `comparison.csv`. Each case has a `space` section in `summary.json`.
The event log retains the time series for inspecting how blocks became reusable
and how backing was reclaimed. See the [accepted inputs](../data/precision/README.md) and
[independent GPU validation procedure](precision-simulator/validation.md).
