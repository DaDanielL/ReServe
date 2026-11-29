# Simulator implementation and verification — November 28, 2026

This record describes the original standalone bundle's November 28 correctness
checks. Generated outputs remain in that bundle and are not committed here. The
repository imports the same simulation implementation with packaging, input-path,
notebook, and test-discovery changes. Independent GPU request-trace validation is
still pending; see the [current guide](../precision-simulator.md) for execution.

- 42 CPU tests passed.
- All 112 frozen held-out cost predictions reproduced to the checked tolerance.
- All 534 manifest-listed evidence files passed identity/hash verification.
- The hand episode commits at 37.1 ms and 87.1 ms and detaches 35/30 illustrative units.
- Every included request replay completes, retains every request/token and passes all logged budgets.
- Notebook schema and all five code cells passed sequential execution in one shared Python namespace. Jupyter kernel execution itself could not start because this build environment denies local socket binding.

## Included run results

These are synthetic correctness fixtures. Static modes are diagnostics; this table is not a final scheduler comparison.

| Run | Completed | Tokens | Peak resident requests | Peak live blocks | Transitions | Final q | Simulated FP16 ready (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_remapped | 40 | 2600 | 40 | 2720 | 24 | 0 | 24289.035 |
| reference_coexistence | 40 | 2600 | 40 | 2720 | 26 | 0 | 24238.485 |
| static_fp16 | 40 | 2600 | 13 | 884 | 0 | 0 | — |
| static_awq | 40 | 2600 | 40 | 2720 | 0 | 28 | — |
| no_pressure | 4 | 32 | 4 | 68 | 0 | 0 | — |

## Remaining work

1. Freeze new independent GPU request traces and run fixed FP16/AWQ references on the accepted stack.
2. Compare request latency, operation ordering, queue/KV timelines and conservative native memory bounds. Use the included latency comparator and frozen 10% WAPE / 15% P95 targets.
3. Extend reference validation to intermediate configurations and synchronous switching. Physical page remapping and overlap remain separate validation requirements/scenarios.
4. Connect the repository's existing time-based, drain, and space-based policies to
   this calibrated engine; preserve the shared system and all safety guards.

The original package was prepared against `06b66fd26c3089eca81832d340e02560bb1df366`;
that earlier repository was not used as a timing source. The current repository
contains the simulator under `src/reserve_sim/` and implemented scheduler policies
under `src/recovery_serving/scheduler/`. Their admission connection is pending.
