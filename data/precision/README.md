# Precision simulator inputs

The simulator reads the accepted archive without executing code inside it.
Use the original bytes; recompressing it changes the required archive hash.

| Input | Identity and purpose |
| --- | --- |
| `capacity_validation_20261128T034846_062427Z.zip` | Accepted T4 FP16/AWQ operation costs, layer order, capacity specification, directional transition trials, and embedded provenance |
| SHA-256 | `b2d7cfdda75f0b3587238c19bb1d233f2296c0753aee2a8c2f6bb24f876d275a` |
| `traces/no_pressure.json` | Synthetic no-pressure correctness fixture |
| `traces/pressure_recovery.json` | Synthetic pressure/recovery fixture: 40 requests and 2,600 generated tokens |

Copy the accepted ZIP from `ReServe_Precision_Simulator_2026-11-28.zip` at
`ReServe_Precision_Simulator/evidence/` into this directory. The accepted ZIP can
also come directly from the original capacity-validation run. Earlier profiling
archives are not needed separately because its provenance chain is embedded.
The archive is ignored by Git and is not downloaded automatically.

From the repository root, either use the default location above, set
`RESERVE_SIM_EVIDENCE` to an absolute path, or supply it explicitly:

```bash
reserve-sim --evidence /absolute/path/capacity_validation_20261128T034846_062427Z.zip audit
```

The loader checks the exact archive hash and all 534 manifest entries. Keep the
same evidence for all matched policy comparisons. If an explicit environment path
is invalid or its bytes fail verification, the evidence-dependent tests fail rather
than silently skipping calibration. Without any supplied calibration, those tests
are explicitly skipped so the independent CPU tests can run in a clean checkout.

These traces are correctness fixtures, not final policy-evaluation workloads.
See the [simulator guide](../../docs/precision-simulator.md) and
[independent validation procedure](../../docs/precision-simulator/validation.md).
